import os
import re

import gradio as gr
import numpy as np
import torch
from PIL import Image

import modules.scripts as scripts
from modules import shared, images, devices
from modules.sd_samplers_common import images_tensor_to_samples
from modules.ui_components import InputAccordion

from backend.args import dynamic_args


DEFAULT_FACESWAP_PROMPT = (
    "head_swap: start with Picture 1 as the base image, keeping its lighting, "
    "environment, and background. remove the head from Picture 1 completely and "
    "replace it with the head from Picture 2, strictly preserving the hair, eye "
    "color, nose structure of Picture 2. copy the direction of the eye, head "
    "rotation, micro expressions from Picture 1, high quality, sharp details, 4k"
)

LORA_PATTERN = re.compile(r"<lora:[^>]+>", re.IGNORECASE)
FACE_KEYWORDS = ("bfs", "head", "face", "swap")


def _list_loras():
    try:
        import networks
        networks.list_available_networks()
        return sorted(networks.available_networks.keys())
    except Exception:
        return []


def _filter_face_loras(all_loras):
    return [n for n in all_loras if any(kw in n.lower() for kw in FACE_KEYWORDS)]


def _preprocess_source(pil_img, max_dim=1024):
    w, h = pil_img.size
    if max(w, h) > max_dim:
        ratio = max_dim / max(w, h)
        w, h = int(w * ratio), int(h * ratio)
    w = max(64, round(w / 64) * 64)
    h = max(64, round(h / 64) * 64)
    if pil_img.size != (w, h):
        pil_img = images.resize_image(1, pil_img, w, h)
    return pil_img


class KleinFaceReference(scripts.Script):
    sorting_priority = 100

    def __init__(self):
        self._saved_klein_no_ref = None
        self._active = False
        self._source_pil = None
        self._lora_name = None
        self._lora_strength = 1.0
        self._max_dim = 1024
        self._auto_prompt = True

    def title(self):
        return "Klein Face Reference"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if is_img2img else False

    def ui(self, is_img2img):
        all_loras = _list_loras()
        face_loras = _filter_face_loras(all_loras)
        default_choices = face_loras if face_loras else all_loras
        default_value = default_choices[0] if default_choices else "None"

        with InputAccordion(False, label="Klein Face Reference") as enable:
            gr.HTML(
                "<sup><b>Klein Face Reference</b></sup><br>"
                "<sup>Requirements:</sup><br>"
                "<sup>• Model: <b>Flux.2 Klein</b> (4B or 9B)</sup><br>"
                "<sup>• LoRA: <b>bfs_head_v1_flux-klein_9b_step3500_rank128</b> (or compatible Faceswap LoRA)</sup><br>"
                "<sup>• Target image: upload in <b>img2img</b> (the photo to swap the face onto)</sup><br>"
                "<sup>• Reference face: upload here (the face to copy)</sup><br>"
                "<sup>Set <b>Denoise = 1.0</b> for best results.</sup>"
            )

            source_image = gr.Image(
                label="Reference Face",
                type="pil",
                height=256,
                sources="upload",
                show_download_button=False,
                show_share_button=False,
            )

            with gr.Row():
                show_all_loras = gr.Checkbox(
                    label="Show all LoRAs",
                    value=False,
                    info="Show all LoRAs instead of face-swap ones only",
                )

            lora_dropdown = gr.Dropdown(
                label="Faceswap LoRA",
                choices=["None"] + default_choices,
                value=default_value,
                info="Select a face-swap LoRA (e.g. bfs_head_v1)",
            )

            lora_strength = gr.Slider(
                label="LoRA Strength",
                minimum=-2.0,
                maximum=2.0,
                value=1.0,
                step=0.05,
            )

            with gr.Accordion("Advanced", open=False):
                max_dim = gr.Slider(
                    label="Reference max side (px)",
                    minimum=256,
                    maximum=2048,
                    value=1024,
                    step=64,
                    info="Resize reference image to reduce VRAM; 0 = no limit",
                )
                auto_prompt = gr.Checkbox(
                    label="Auto-fill face-swap prompt (img2img only)",
                    value=True,
                    info="If prompt is empty, use a default head-swap prompt",
                )

            def _refresh_loras(show_all):
                all_l = _list_loras()
                if show_all:
                    choices = all_l
                else:
                    choices = _filter_face_loras(all_l)
                return gr.update(choices=["None"] + choices)

            show_all_loras.change(
                fn=_refresh_loras,
                inputs=[show_all_loras],
                outputs=[lora_dropdown],
                queue=False,
                show_progress=False,
            )

            def _refresh_btn():
                all_l = _list_loras()
                face_l = _filter_face_loras(all_l)
                choices = face_l if face_l else all_l
                return gr.update(choices=["None"] + choices)

            gr.Button("↻ Refresh LoRAs", size="sm", variant="secondary").click(
                fn=_refresh_btn,
                outputs=[lora_dropdown],
                queue=False,
                show_progress=False,
            )

        return [enable, source_image, lora_dropdown, lora_strength, max_dim, auto_prompt]

    def _cleanup(self):
        if self._active or self._saved_klein_no_ref is not None:
            try:
                shared.sd_model.clear_references()
            except Exception:
                pass
            if self._saved_klein_no_ref is not None:
                shared.opts.klein_no_reference = self._saved_klein_no_ref
                self._saved_klein_no_ref = None
            self._active = False
            self._source_pil = None
            print("[KleinFaceRef] State cleaned (references cleared, klein_no_reference restored)")

    def process(self, p, enable, source_image, lora_name, lora_strength, max_dim, auto_prompt):
        if not enable or source_image is None or not dynamic_args.klein or lora_name == "None" or not lora_name:
            self._cleanup()
            if enable and source_image is None:
                print("[KleinFaceRef] Enabled but no reference face uploaded — skipping")
            elif enable and not dynamic_args.klein:
                print("[KleinFaceRef] Current model is not Flux.2 Klein — skipping")
            elif enable and (lora_name == "None" or not lora_name):
                print("[KleinFaceRef] No LoRA selected — skipping")
            return

        self._saved_klein_no_ref = shared.opts.klein_no_reference
        shared.opts.klein_no_reference = False
        print(f"[KleinFaceRef] klein_no_reference set to False (was {self._saved_klein_no_ref})")

        pil_img = source_image
        if pil_img.mode == "RGBA":
            pil_img = Image.alpha_composite(
                Image.new("RGBA", pil_img.size, (255, 255, 255, 255)),
                pil_img,
            ).convert("RGB")
        elif pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        self._source_pil = pil_img
        self._lora_name = lora_name
        self._lora_strength = float(lora_strength)
        self._max_dim = int(max_dim) if max_dim and max_dim > 0 else 1024
        self._auto_prompt = bool(auto_prompt)

        lora_tag = f"<lora:{lora_name}:{self._lora_strength:.2f}>"

        if hasattr(p, "all_prompts") and p.all_prompts:
            p.all_prompts = [self._append_lora(prompt, lora_tag) for prompt in p.all_prompts]
            print(f"[KleinFaceRef] Injected LoRA tag into {len(p.all_prompts)} prompt(s): {lora_tag}")
            print(f"[KleinFaceRef] Sample prompt: {p.all_prompts[0][:200]}")
        else:
            print("[KleinFaceRef] p.all_prompts not available or empty — LoRA tag not injected")

        is_img2img = hasattr(p, "init_images") and p.init_images is not None

        if is_img2img and self._auto_prompt:
            if hasattr(p, "all_prompts") and p.all_prompts:
                p.all_prompts = [
                    prompt if prompt.strip() else DEFAULT_FACESWAP_PROMPT
                    for prompt in p.all_prompts
                ]

        p.extra_generation_params["Klein Face Reference"] = f"{lora_name} ({self._lora_strength:.2f})"

        self._active = True

    def process_batch(self, p, enable, source_image, lora_name, lora_strength, max_dim, auto_prompt, **kwargs):
        if not self._active or self._source_pil is None:
            return

        try:
            sd_model = shared.sd_model
            sd_model.clear_references()
            print("[KleinFaceRef] Cleared previous references")

            pil_img = _preprocess_source(self._source_pil, self._max_dim)

            img_np = np.array(pil_img, dtype=np.float32) / 255.0
            img_np = np.moveaxis(img_np, 2, 0)
            img_tensor = torch.from_numpy(img_np).to(device=devices.device).unsqueeze(0)

            print(f"[KleinFaceRef] Encoding reference face ({pil_img.size[0]}x{pil_img.size[1]})...")
            dynamic_args.is_referencing = True
            images_tensor_to_samples(img_tensor, 0, sd_model)
            dynamic_args.is_referencing = False

            n_refs = len(sd_model.ref_latents)
            print(f"[KleinFaceRef] Reference face encoded — ref_latents count: {n_refs}")

            try:
                import networks as _networks
                loaded = [n.name for n in _networks.loaded_networks] if hasattr(_networks, "loaded_networks") else []
                print(f"[KleinFaceRef] Currently loaded LoRAs: {loaded}")
            except Exception:
                pass

        except Exception as e:
            dynamic_args.is_referencing = False
            print(f"[KleinFaceRef] Failed to encode reference face: {e}")
            import traceback
            traceback.print_exc()

    @staticmethod
    def _append_lora(prompt, lora_tag):
        if not isinstance(prompt, str):
            print(f"[KleinFaceRef] Prompt is not a string: {type(prompt)}")
            return prompt
        if lora_tag in prompt:
            return prompt
        return f"{prompt.strip()} {lora_tag}"

    def postprocess(self, p, processed, enable, source_image, lora_name, lora_strength, max_dim, auto_prompt):
        self._cleanup()
