# Source and checkpoint audit

## Evidence used

- Manuscript: `paper/2026ICRA_T2M_Mamba/2026ICRA_T2M_Mamba.md` in the author workspace.
- Primary source: `2026ICRA_T2M_Mamba`, imported in Git commit `eb754bb` on 2026-09-26.
- Most core files retain modification timestamps from 2025-07-27. These are archive/copy metadata, not verified training or publication dates.
- KIT checkpoint: source mtime 2025-07-28, stored iteration 140012, input width 251.
- HumanML3D checkpoint: source mtime 2025-07-27, stored iteration 300272, input width 263.
- Both have 535 model-state entries including PDCAM, phase projection, and saliency-backbone parameters. Strict state loading passed for the selected EMA weights.

`source_manifest.json` records original paths, timestamps, source hashes, and final hashes. `weights/manifest.json` records source and exported checkpoint checksums. Raw experiment directories were left intact.

## Selected and excluded content

Kept: active denoiser, saliency/periodicity algorithms, PDCAM, modified scan backend, trainer, dataset/evaluator stack, and portable generation/evaluation entry points.

Excluded: alternate `unet_1.py` / `unet_2.py`, incomplete SNR-analysis methods, unrelated diffusion control demonstrations, unused language-model attention examples, Vision Mamba image detection/segmentation projects, UnderPressure training, mesh fitting, and third-party build products. Optional foot-skate cleanup is not included in the core release.

## Curation changes

- Replaced absolute imports and dataset paths with repository imports and a configurable data root.
- Restored dataset-driven input dimensions instead of forcing KIT width 251.
- Preserved module/parameter names and six-block backbone topology.
- Preserved inactive text-Transformer parameters so existing checkpoints load exactly.
- Kept saliency on the input device, handled constant-motion cutoff distances and singleton periodicity segments, and padded short/non-divisible lengths for detection.
- Aligned conditioning dtypes for half-precision calls and removed a batch-timing division by zero.
- Fixed resumed training to respect saved settings while retaining explicit CLI overrides, and load raw EMA states into their wrapper correctly.
- Added strict loading, offline CLIP reconstruction from checkpoint tensors, deterministic checksums, and EMA-only inference exports.
- Replaced Chinese comments/docstrings with English documentation and formatted the source with Ruff.

Numerical edge-case fixes can affect degenerate inputs. No new benchmark claim is attached to this refactor. See ARCHITECTURE.md for differences already present between manuscript equations and checkpoint-linked code.

## Backend compatibility repair

The archived causal-conv1d 1.0.0 exposes four/six-argument CUDA calls, while both selected Mamba scan modules pass five/seven arguments including `seq_idx`. The release vendors official causal-conv1d v1.1.1 at commit `97711965f6ea028d9fd4fe94e4e490b7c1011e11` to match that interface. Author experiment files remain untouched. GPU compilation/execution still requires validation.
