# Paper-to-code map

1. `T2MUnet` projects 263-dimensional HumanML3D or 251-dimensional KIT motion into a 512-dimensional latent sequence and prepends the timestep token. Frozen CLIP ViT-B/32 supplies the text representation.
2. `detect_keyframes_tsdpc` partitions motion features into four temporal segments in the active backbone. It computes pairwise distances, local density, separation, and density-peak scores. Selected scores become saliency weights.
3. `build_phase_matrix_acf` processes intervals between keyframes using FFT autocorrelation and peak/prominence/entropy criteria. It emits sine/cosine phase features and phase angles. The active backbone supplies a projected scalar signal through `sig_conv`.
4. `VisionMamba` adds projected phase features before six Mamba blocks. `Key_weight` multiplies the selective scan input projection B in both scan directions, with reversed weights for the reverse scan.
5. `MultiHeadCrossDiffAttn` rotates motion queries by phase, applies saliency gain, and subtracts two factorized attention branches with learned differential coefficients. Only selected conditional examples receive this text-alignment branch.
6. `DDPMTrainer` trains clean-motion prediction. `DiffusePipeline` supports DDPM, DDIM, DPM-Solver, DEIS, and PNDM through the saved diffusion configuration.

## Tensor contracts

| Tensor | Shape |
| --- | --- |
| Motion | `(batch, frames, 263 or 251)` |
| Motion latents | `(batch, frames, 512)` |
| Sequence with timestep token | `(batch, frames + 1, 512)` |
| Keyframe weights | `(batch, 1, frames + 1)` |
| Phase embedding before projection | `(batch, frames, 2)` |
| CLIP global text representation | `(batch, 512)` |

The allocated text Transformer remains in the state dictionary for compatibility, but the saved forward path uses the projected global CLIP representation directly. The method does not expose per-word CLIP token attention in this snapshot.

## Retained implementation differences

The manuscript describes elbow-based center selection and normalized selected-frame weights. The checkpoint-linked code uses a mean-plus-standard-deviation threshold and `1 + normalized_gamma`, with unit weights elsewhere. It also supplies the `sig_conv` signal rather than always taking a feature mean. These choices are preserved and documented rather than silently replaced.

Both saliency and periodicity estimation are detached (`no_grad`). Consequently `sig_conv` has no gradient through the phase-estimation path. The `phase_conv` projection remains trainable. The presence of a parameter in a checkpoint does not prove it received training gradients.

Density-peak detection constructs pairwise distances within segments; fixed-count segmentation does not make this preprocessing strictly linear in sequence length.
