# T2Mmamba local release preparation report

> Historical preparation record retained from the supplied repository. Current
> maintenance checks are recorded in [MAINTENANCE_VALIDATION.md](MAINTENANCE_VALIDATION.md).

## Deliverables and layout

This method has an independent Git repository with English documentation and comments, source provenance, a model card, citation metadata, MIT notices with upstream exceptions, portable entry points, CPU tests, GPU smoke tools, and a GitHub Actions workflow.

All method-specific files are inside this directory:

- `.git/`: the local repository on `main`, with curated source staged and no commit or remote.
- `docs/`: paper-to-code mapping, source audit, validation results, and preparation evidence.
- `tools/prepare_archives.py`: the independent local packaging script.
- `checkpoints/`: ignored HumanML3D and KIT-ML EMA inference exports and normalization files.
- `data/`: ignored local evaluator dependencies; raw datasets are not included.
- `release_bundles/`: source ZIP, weight TAR archive, checksums, and archive validation records; ignored by Git.

The parent GitHub directory contains only the two method directories, T2Mmamba and HiSTFmamba. This repository's packaging script has no dependency on the sibling repository.

## Source selection

The release retains the saliency/periodicity algorithm, PDCAM, six-block denoiser, and custom selective-scan backend linked to the available checkpoints. Source timestamps and saved training options were used as evidence, with tensor names and shapes taking precedence over filenames and newest-file timestamps. Per-file original and final SHA-256 values are recorded in `source_manifest.json`.

The original causal-conv1d 1.0.0 bundle did not match the selected scan API. This source release vendors official causal-conv1d v1.1.1 at commit `97711965f6ea028d9fd4fe94e4e490b7c1011e11`. Original research code and weights were preserved.

## Weight selection

The HumanML3D and KIT-ML exports select `model_ema`, remove optimizer and duplicate non-EMA states, retain the frozen CLIP state, and preserve all selected tensor values and dtypes. Export sizes are 512,521,341 bytes and 512,472,125 bytes respectively. Each has 535 state entries. Both strictly match the release model.

An additional legacy StableMoFusion tar archive contains an older T2M checkpoint and evaluator assets. Its relevant members are recorded in [legacy archive search](legacy_archive_search.json); it was not substituted for the selected EMA exports. Evaluator networks remain distinct from method weights.

## Validation and limitations

- All five CPU numerical/loading tests pass.
- Ruff critical checks and formatting, English/path/syntax checks, and strict checkpoint loading pass.
- Both exports match their source EMA tensor values and dtypes exactly.
- The source ZIP was extracted into an independent temporary directory and passed CPU tests, source checks, and Ruff checks without working-tree runtime assets.
- Every packaged source file matches its recorded SHA-256, the dataset loader is present, and source archive membership matches the staged Git files.
- Each checkpoint, option file, and normalization array in the weight archive matches the weight manifest checksum.

Local archive validation records are under `release_bundles/` at the repository root. CUDA execution and benchmark reproduction were not possible because the NVIDIA driver was unavailable. Paper metrics are not claimed as reproduced.

## Packaging and publication

Source packages exclude raw datasets, evaluator binaries, checkpoints, logs, build artifacts, caches, and release bundles. Weights and normalization files are packaged separately. Author-owned code and weights use MIT; upstream licenses and attribution remain intact.

The user requested local preparation only. No GitHub or model-hub upload was performed. See [release procedure](RELEASE.md) for rebuilding packages and researched tool references.
