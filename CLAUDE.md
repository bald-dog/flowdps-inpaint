# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

FlowDPS is an ICCV 2025 research project that solves linear inverse problems (super-resolution, deblurring, inpainting) by extending diffusion inverse solvers into the flow matching framework. It uses Stable Diffusion 3 as the pretrained flow prior.

## Commands

**Run square-image inverse problem solving:**
```bash
python solve.py --img_size 768 --img_path <path> --prompt "<prompt>" --task <task> --deg_scale <scale> --efficient_memory
```

**Run arbitrary-size (rectangular) inverse problem solving:**
```bash
python solve_arbitrary.py --imgH 768 --imgW 1152 --img_path <path> --prompt "<prompt>" --task <task> --deg_scale <scale> --efficient_memory
```

**Evaluate reconstruction quality:**
```bash
python eval.py --path1 <input_dir> --path2 <recon_dir> --metric psnr ssim fid lpips
```

Key arguments:
- `--task`: `sr_avgpool` | `sr_bicubic` | `deblur_gauss` | `deblur_motion`
- `--method`: `flowdps` (ours) | `flowchef` | `psld` (baselines)
- `--NFE` (default 28): number of function evaluations (ODE steps)
- `--cfg_scale` (default 2.0): classifier-free guidance scale
- `--step_size` (default 15.0): data consistency gradient step size
- `--deg_scale`: downscaling factor for SR, kernel size for deblurring
- `--efficient_memory`: precomputes text embeddings and offloads text encoders to fit within 24GB VRAM

## Architecture

### Entry points

- **`solve.py`** — Main script for square images. Loads a solver and degradation operator, applies measurement noise, runs sampling, saves input/recon/label images to `workdir/`.
- **`solve_arbitrary.py`** — Same pipeline but for rectangular images with separate `imgH`/`imgW` arguments.
- **`eval.py`** — Computes PSNR, SSIM, FID, LPIPS metrics between directories of images. Uses a tagged-method factory pattern.

### Core solver: `sd3_sampler.py`

The central module. Hierarchy:

```
StableDiffusion3Base          — loads SD3 model via diffusers (VAE, transformer, 3 text encoders, scheduler)
  └── SD3Euler                — standard Euler ODE sampler + DDIM inversion
        ├── SD3FlowDPS        — the proposed method ("flowdps")
        ├── SD3FlowChef       — baseline ("flowchef")
        └── SD3PSLD           — baseline ("psld")
```

**Factory pattern**: Solvers are registered via `@register_solver("name")` and retrieved via `get_solver("name")`. New methods should follow this pattern.

**SD3 text encoding**: Uses 3 encoders — CLIP-1 (`text_enc_1`), CLIP-2 (`text_enc_2`), and T5 (`text_enc_3`). Their embeddings are concatenated into `prompt_emb` and `pooled_prompt_emb`.

**FlowDPS sampling algorithm** (`SD3FlowDPS.sample`):
1. At each timestep, predict vector field `v_pred` via the SD3 transformer
2. Denoise to get `z0t = z - sigma * v_pred` and `z1t = z + (1-sigma) * v_pred`
3. Apply data consistency: decode `z0t` through VAE → compute measurement loss → backprop gradient to latent → gradient step (`data_consistency()` uses 3 inner iterations)
4. Blend: `z0y = (1-sigma) * z0t + sigma * z0y`
5. Renoising step to advance to next timestep

**SR vs. deblur loss**: For SR tasks, loss uses `A_pinv` (pseudo-inverse) for better conditioning. For deblur tasks, loss uses `At` directly.

### Degradation operators: `functions/degradation.py` + `functions/measurements.py` + `functions/svd_operators.py`

Two parallel operator systems exist, both using a factory/registry pattern:

1. **`degradation.py`** — Top-level registry (`@register_degradation`). Returns operator objects with `A()`/`At()`/`A_pinv()` interface. Tasks include SR (avgpool, bicubic), deblurring (Gaussian, motion, uniform, anisotropic), inpainting, denoising, colorization, JPEG, compressed sensing.

2. **`measurements.py`** — Alternative operator implementations (used by `deblur_motion`, `deblur_gauss` with arbitrary sizes). Also a registry (`@register_operator`). Includes `MotionBlurOperator` (wraps external `motionblur` library), `GaussialBlurOperator`, and others.

3. **`svd_operators.py`** — SVD-decomposed linear operators. Base class `A_functions` provides `A()`, `At()`, `A_pinv()`, `V()`, `Vt()`, `U()`, `Ut()`, `singulars()`. Concrete classes: `SuperResolution`, `Deblurring`, `Inpainting`, `Colorization`, `Denoising`, `CS`, `SRConv`, etc. The `_gen` variants (e.g., `SuperResolutionGeneral`) support arbitrary image sizes.

**Which operator system a task uses**: `deblur_motion` and nonuniform blur use `measurements.py` operators. Tasks like `sr_avgpool`, `sr_bicubic`, `deblur_gauss`, `inpainting` use `svd_operators.py`.

### `util.py`

Shared utilities: `set_seed()` (deterministic training), `process_text()` (prompt parsing, with DAPE-style formatting), `get_img_list()` (disk image enumeration supporting `.png`/`.jpg`/`.jpeg`).

### `utils/` directory

- `blur_util.py` — `Blurkernel` class supporting 'gaussian' and 'motion' blur types
- `motionblur.py` — Wraps the external `motionblur` library (`git clone https://github.com/LeviBorodenko/motionblur.git`)
- `resizer.py` — Downsampling utility for SR operators
- `inpaint_util.py` — `MaskGenerator` for inpainting masks
- `img_util.py` — FFT and image processing helpers
- `utils_sisr.py` — SISR pre-computation utilities for nonuniform deblurring

### `functions/svd_ddnm.py`

Legacy DDNM (diffusion-based) sampling code. Uses time-travel schedule from RePaint. Separate from the flow-based solvers in `sd3_sampler.py`.

## Key dependencies

- **`diffusers`** (0.30.1) — Loads `StableDiffusion3Pipeline` for the SD3 model
- **`torch`** (2.4.1) with CUDA 11.8
- **`munch`** — Config object (Munch) used for degradation parameters
- **`motionblur`** — External git dependency for motion blur kernels
- **`lpips`**, **`pytorch-fid`**, **`pytorch-msssim`** — Evaluation metrics (in `eval.py`)

## Notes

- The model downloads automatically from HuggingFace (`stabilityai/stable-diffusion-3-medium-diffusers`) on first run
- Images are processed in `[-1, 1]` range throughout the pipeline
- Measurement noise is fixed at `sigma=0.03` in both `solve.py` and `solve_arbitrary.py`
- Default scheduler shift is `4.0` for flow-based solvers (FlowDPS, FlowChef, PSLD); the standard Euler sampler uses no shift
