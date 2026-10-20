"""Run a real CUDA forward/backward pass through the released denoiser."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from options.get_opt import get_opt
from utils.model_load import load_pretrained_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--opt_path", required=True)
parser.add_argument("--checkpoint", required=True)
args = parser.parse_args()
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; no GPU test was run.")
get_opt(args, args.opt_path)
model, _ = load_pretrained_model(args, args.checkpoint)
model = model.float().cuda().train()
motion = torch.randn(1, 196, args.dim_pose, device="cuda")
text = torch.randn(1, 512, device="cuda")
output = model(motion, torch.tensor([500], device="cuda"), enc_text=text)
assert output.shape == motion.shape and torch.isfinite(output).all()
output.square().mean().backward()
assert model.input_process.poseEmbedding.weight.grad is not None
assert torch.isfinite(model.input_process.poseEmbedding.weight.grad).all()
model.eval()
with torch.no_grad():
    guided = model.forward_with_cfg(motion, torch.tensor([500], device="cuda"), enc_text=text)
assert guided.shape == motion.shape and torch.isfinite(guided).all()
print("CUDA forward, backward, and classifier-free guidance passed.")
