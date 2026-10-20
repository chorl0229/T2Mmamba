---
language: en
license: mit
tags:
  - text-to-motion
  - mamba
  - diffusion
---
# T2Mmamba model card

Associated paper: [T2M Mamba (ICRA 2026)](https://arxiv.org/abs/2602.01352).
Current maintenance checks: [validation](docs/MAINTENANCE_VALIDATION.md).

## Model and intended use

A text-conditioned diffusion model for research on 3D human motion synthesis and animation. Inputs are English text prompts and requested lengths. Outputs use HumanML3D (263 features, 22 joints, 20 FPS) or KIT-ML (251 features, 21 joints, 12.5 FPS) representations. The release generation interface accepts 1–196 frames.

## Available pretrained weights

| Dataset | Selected state | Stored iteration | Entries | Export size |
| --- | --- | --- | --- | --- |
| HumanML3D | EMA | 300272 | 535 | 512,521,341 bytes |
| KIT-ML | EMA | 140012 | 535 | 512,472,125 bytes |

Exact source/export hashes are in `weights/manifest.json`. The export preserves tensor values, keeps the frozen CLIP weights, and removes optimizer/non-selected model states. It is an inference artifact, not an exact-resume training checkpoint. Download [the inference-weight archive](https://github.com/chorl0229/T2Mmamba/releases/tag/weights-v1) and extract it to restore the files under `checkpoints/`.

## Evaluation status

Both selected states strictly load into the release architecture. CPU tests exercise saliency, periodicity, differential alignment, and gradients. The manuscript reports HumanML3D FID 0.068. No dataset benchmark or CUDA end-to-end run was performed in this preparation, and no archived log has been established as the measurement for these exact export hashes.

## Limitations

Outputs are synthesized motion features, not validated physical robot trajectories. Quality depends on language, dataset coverage, length, and sampler settings. The saved implementation differs from some paper descriptions (center selection, saliency normalization, and signal construction); see `docs/ARCHITECTURE.md`. No new accuracy, physical-validity, or real-time guarantee is made.

## License and hosting

Author-owned weights use MIT, as requested by the author. Frozen CLIP and other upstream components retain their terms. Datasets and evaluator assets are separate. The HumanML3D and KIT-ML inference exports are hosted in [GitHub Releases](https://github.com/chorl0229/T2Mmamba/releases/tag/weights-v1).
