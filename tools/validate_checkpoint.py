"""Require exact compatibility between a checkpoint and the release model."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from options.get_opt import get_opt
from utils.model_load import load_pretrained_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt_path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--no_ema", action="store_true")
    opt = parser.parse_args()
    get_opt(opt, opt.opt_path)
    model, iteration = load_pretrained_model(opt, opt.checkpoint, not opt.no_ema)
    print(
        json.dumps(
            {
                "strict_load": "passed",
                "input_dim": model.input_feats,
                "state_tensors": len(model.state_dict()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "training_iteration": iteration,
                "cuda_forward_tested": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
