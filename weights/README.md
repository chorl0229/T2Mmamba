# Pretrained weights

The HumanML3D and KIT-ML EMA inference checkpoints are available in
[the weights-v1 release](https://github.com/chorl0229/T2Mmamba/releases/tag/weights-v1). Both datasets are included in
[T2Mmamba-weights.tar.gz](https://github.com/chorl0229/T2Mmamba/releases/download/weights-v1/T2Mmamba-weights.tar.gz) (approximately 906 MiB).
The source ZIP and Git clone do not contain the binary weights.

## Download and install

Run from the repository root after [installing the CUDA environment](../docs/SETUP.md):

```bash
mkdir -p release_bundles/downloads
curl -fL --retry 3 -o release_bundles/downloads/T2Mmamba-weights.tar.gz \
  https://github.com/chorl0229/T2Mmamba/releases/download/weights-v1/T2Mmamba-weights.tar.gz
curl -fL --retry 3 -o release_bundles/downloads/T2Mmamba-weights.tar.gz.sha256 \
  https://github.com/chorl0229/T2Mmamba/releases/download/weights-v1/T2Mmamba-weights.tar.gz.sha256
(cd release_bundles/downloads && sha256sum --check T2Mmamba-weights.tar.gz.sha256)
tar -xzf release_bundles/downloads/T2Mmamba-weights.tar.gz
python tools/verify_weights.py
```

On macOS, replace `sha256sum --check` with `shasum -a 256 --check`.
The checksum check must succeed before extracting. The archive restores the two
release experiment directories under `checkpoints/` and includes the model card,
weight manifest, and license notices. Back up changes to those files if you have
modified a previous release locally.

## Contents and validation

- HumanML3D: `checkpoints/t2m/t2m_condunet1d/model/latest.tar`.
- KIT-ML: `checkpoints/kit/kit_condunet1d/model/latest.tar`.
- Each experiment includes its saved `opt.txt`, `meta/mean.npy`, and `meta/std.npy`.
- Both checkpoints retain the selected EMA model and frozen CLIP state, without optimizer state.

The [manifest](manifest.json) records per-file SHA-256 hashes. Each artifact's
`download_url` points to the combined archive; `archive_member` identifies its checkpoint
inside that archive. The `.sha256` release asset verifies the downloaded archive itself.

Earlier strict state loading passed for both exported checkpoints. CUDA generation
and dataset-level benchmark reproduction have not been validated for this release.
See the [model card](../MODEL_CARD.md) and [generation guide](../docs/USAGE.md).
Raw datasets and evaluator weights are only needed for training/evaluation, and are
not included in the inference-weight archive.
