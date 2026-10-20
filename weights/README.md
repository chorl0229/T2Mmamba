# Pretrained weights

HumanML3D and KIT-ML EMA inference exports have been prepared locally. Public download
URLs are pending. The source ZIP does not include these weights.

If the separate `T2Mmamba-weights.tar.gz` archive has been provided to you, extract it
at the repository root and run:

```bash
python tools/verify_weights.py
```

The [manifest](manifest.json) lists SHA-256 hashes for each checkpoint, saved option
file, and normalization array. These exports retain the selected EMA model and frozen
CLIP state, but do not contain optimizer state for exact training resumption.
See the [model card](../MODEL_CARD.md) and [generation guide](../docs/USAGE.md).
