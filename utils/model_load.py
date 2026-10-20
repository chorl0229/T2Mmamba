"""Strict checkpoint loading, including the frozen CLIP state shipped in checkpoints."""

import torch


def checkpoint_state(checkpoint, use_ema=True):
    key = "model_ema" if use_ema and "model_ema" in checkpoint else "encoder"
    state = checkpoint[key]
    return {k.removeprefix("module."): v for k, v in state.items() if k != "n_averaged"}


def load_model_weights(model, ckpt_path, use_ema=True, device="cpu"):
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint_state(checkpoint, use_ema), strict=True)
    return checkpoint.get("total_it", 0)


def load_pretrained_model(opt, ckpt_path, use_ema=True):
    """Build the model without a CLIP download and require exact parameter matches."""
    import clip
    from models import build_models

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = checkpoint_state(checkpoint, use_ema)
    clip_state = {
        k[len("clip_model.") :]: v for k, v in state.items() if k.startswith("clip_model.")
    }
    clip_model = clip.model.build_model(clip_state)
    model = build_models(opt, clip_model=clip_model)
    model.load_state_dict(state, strict=True)
    return model, checkpoint.get("total_it", 0)
