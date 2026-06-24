# Klein Head Swap

A Forge-Neo extension for head/face swapping using **Flux.2 Klein** and a Faceswap LoRA.

![Klein Head Swap](assets/klein-head-swap.png)

## What it does

Swaps an entire head (face + hair) from a reference photo onto a target image during generation. Unlike InsightFace-based swappers (Reactor, InstaSwap) that produce plastic-looking faces, this extension uses Flux.2 Klein's native `reference_latents` mechanism — the head is **generated** by the model with correct lighting, skin tone, and micro-details matching the scene.

## Two modes

The extension works in two ways depending on the prompt:

- **Empty prompt + LoRA BFS** → **Head swap**: the LoRA takes over and swaps the head from the reference face onto the target image. Best for face/head replacement.
- **Descriptive prompt + LoRA BFS** → **Creative edit**: the prompt guides the generation, the reference image is used as visual context. Klein generates both elements together with coherent lighting and composition. Useful for compositing, style transfer, adding objects, changing backgrounds, etc.

The prompt prevails over the LoRA. If you describe a scene, Klein follows the prompt. If you leave it empty, the LoRA does the head swap.

## Requirements

- **Forge-Neo** (Stable Diffusion WebUI Forge - Neo)
- **Flux.2 Klein model** (4B or 9B) loaded as the active checkpoint
- **Faceswap LoRA**: `bfs_head_v1_flux-klein_9b_step3500_rank128.safetensors` (or compatible Faceswap LoRA for Flux.2 Klein) placed in `models/loras/`

## Installation

1. Clone this repo into your Forge-Neo `extensions/` folder:

```
git clone https://github.com/Adeliox/klein-head-swap.git
```

2. Restart Forge-Neo.

3. The extension appears in **img2img** under the prompt area as an accordion labeled **"Klein Face Reference"**.

## Usage

1. Go to **img2img**
2. Upload your **target image** (the photo you want to swap the head onto) in the standard img2img input
3. Open the **Klein Face Reference** accordion
4. Check **Enable**
5. Upload the **reference face** (the person whose head you want to copy)
6. Select the **Faceswap LoRA** from the dropdown (auto-filtered to show face-swap LoRAs)
7. Set **LoRA Strength** (default 1.0)
8. Set **Denoise = 1.0** in the img2img settings (critical for head swap)
9. **Generate**

If the prompt field is empty, the extension automatically fills it with a default head-swap prompt.

## How it works

Behind the scenes, the extension:

1. Disables `klein_no_reference` (enables edit/reference mode in Flux.2 Klein)
2. Encodes the reference face through the VAE and appends it to `ref_latents`
3. Injects the Faceswap LoRA tag (`<lora:name:strength>`) into the prompt
4. After generation, cleans up `ref_latents` and restores the original settings

The extension is **autonomous** — it does not depend on ImageStitch Integrated, InstaSwap, Reactor, or any other extension.

## Settings

| Setting | Default | Description |
|---|---|---|
| Enable | Off | Activate the extension |
| Reference Face | — | Upload the face to copy |
| Faceswap LoRA | auto-detected | Select from `models/loras/` (filtered by name) |
| LoRA Strength | 1.0 | Weight of the LoRA |
| Reference max side (px) | 1024 | Resize reference image before VAE encoding (higher = more detail, more VRAM) |
| Auto-fill prompt | On | Use default head-swap prompt if prompt is empty |

## Notes

- Works **only in img2img** — head swap requires both a target image and a reference face
- **Denoise must be 1.0** for proper head swap results
- The extension only activates when a **Flux.2 Klein** model is loaded
- State is automatically cleaned after each generation (no leftover references)

## Credits

Created by **Adeliox**.

Faceswap LoRA by [Alissonerdx](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap).
