<!-- BEGIN GENERATED PAPER HEADER -->
# T2M Mamba — ICRA 2026

**T2M Mamba: Motion Periodicity-Saliency Coupling Approach for Stable Text-Driven Motion Generation**

Xingzu Zhan, Chen Xie, Honghang Chen, Yixun Lin, Xiaochun Mai

**Published at ICRA 2026.**
[Paper](https://arxiv.org/abs/2602.01352) · [Publisher DOI](https://doi.org/10.1109/ICRA57385.2026.11696326) · [Code](https://github.com/chorl0229/T2Mmamba) · [Citation](#citation) · [Setup](docs/SETUP.md) · [Training and evaluation](docs/USAGE.md)
<!-- END GENERATED PAPER HEADER -->

T2M Mamba couples motion periodicity with keyframe saliency in a diffusion denoiser. Its Periodic Differential Cross-modal Alignment Module (PDCAM) conditions motion on text.

![Overview of the T2M Mamba architecture](assets/architecture.jpeg)

## Getting started

1. Follow [installation and data preparation](docs/SETUP.md) to create a dedicated CUDA environment.
2. Check [artifact availability](weights/README.md) and prepare the inputs for your task.
3. Run the example below, or follow the dataset-specific commands in the [usage guide](docs/USAGE.md).

**Pretrained models:** download the HumanML3D and KIT-ML EMA checkpoints from [GitHub Releases](https://github.com/chorl0229/T2Mmamba/releases/tag/weights-v1) and follow the [download, checksum, and extraction instructions](weights/README.md). Both exports have recorded strict-loading and checksum checks. CUDA generation and benchmark scores have not been revalidated for this release.

```bash
python tools/verify_weights.py
python -m scripts.generate \
  --opt_path checkpoints/t2m/t2m_condunet1d/opt.txt \
  --text_prompt "A person walks forward and waves." \
  --frames 196 --seed 0 --output_dir outputs/walk
```

The output contains normalized motion features and 3D joint arrays. HumanML3D uses
263 features, 22 joints, and 20 FPS; KIT-ML uses 251 features, 21 joints, and 12.5 FPS.

## Results and reproducibility

The paper reports HumanML3D **FID 0.068**. This is a paper-reported result, not a new measurement from this release.

See the [model card](MODEL_CARD.md), [validation record](docs/MAINTENANCE_VALIDATION.md),
and [paper-to-code map](docs/ARCHITECTURE.md) for supported inputs, tested components,
and implementation details. [Source provenance](docs/SOURCE_AUDIT.md) records known
differences between the archived code and paper.

## Repository guide

```text
models/         Denoiser, saliency, periodicity, and PDCAM
scripts/        Training, evaluation, and generation entry points
config/         Diffusion and evaluator settings
datasets/       Dataset loading
third_party/    Custom Mamba and causal-conv1d backends
tools/          Validation, citation synchronization, and release packaging
tests/          CPU regressions and maintenance-tool tests
docs/           Setup, usage, architecture, and provenance
weights/        Artifact manifest and weight-release notes
```

Legacy Python module names and checkpoint keys are retained for compatibility.
Each repository needs its own environment because the vendored Mamba implementations differ.

## Development

```bash
python -m pip install -r requirements-dev.txt
python tools/maintain.py
```

The full check also requires PyTorch and NumPy. Use `--static` for documentation
and source checks without the model dependencies. See [contributing](CONTRIBUTING.md)
and [release preparation](docs/RELEASE.md) for the maintenance workflow.
CPU checks do not validate CUDA kernels or benchmark scores.

## Citation

If you use this work, please cite the conference paper.
[CITATION.cff](CITATION.cff) supports GitHub's citation UI; [CITATION.bib](CITATION.bib)
provides a downloadable BibTeX entry.

<!-- BEGIN GENERATED CITATION -->
```bibtex
@inproceedings{zhan2026t2mmamba,
  title = {T2M Mamba: Motion Periodicity-Saliency Coupling Approach for Stable Text-Driven Motion Generation},
  author = {Zhan, Xingzu and Xie, Chen and Chen, Honghang and Lin, Yixun and Mai, Xiaochun},
  booktitle = {2026 IEEE International Conference on Robotics and Automation (ICRA)},
  year = {2026},
  url = {https://arxiv.org/abs/2602.01352},
  doi = {10.1109/ICRA57385.2026.11696326}
}
```
<!-- END GENERATED CITATION -->

## Acknowledgments and license

The implementation builds on [StableMoFusion](https://github.com/Linketic/StableMoFusion), [Vision Mamba](https://github.com/hustvl/Vim),
[Mamba](https://github.com/state-spaces/mamba), and the
[HumanML3D](https://github.com/EricGuo5513/HumanML3D) / text-to-motion ecosystem.

Author-owned contributions use the [MIT license](LICENSE). Upstream components retain
their licenses; see [third-party notices](THIRD_PARTY_NOTICES.md). Datasets and evaluator
assets have separate terms.
