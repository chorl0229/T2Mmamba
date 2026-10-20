"""Generate normalized features and joint coordinates from a text prompt."""

import argparse
from pathlib import Path

import numpy as np
import torch
from accelerate.utils import set_seed

from models.gaussian_diffusion import DiffusePipeline
from options.get_opt import get_opt
from utils.model_load import load_pretrained_model
from utils.motion_process import recover_from_ric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt_path", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--text_prompt", required=True)
    parser.add_argument("--frames", type=int, default=196)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--diffuser_name", default="dpmsolver")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--output_dir", default="outputs/generated")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_ema", action="store_true")
    opt = parser.parse_args()
    if not 1 <= opt.frames <= 196 or opt.num_samples < 1:
        parser.error("Use 1 to 196 frames and at least one sample.")
    if not torch.cuda.is_available():
        parser.error("The custom selective-scan backend requires a CUDA GPU.")
    get_opt(opt, opt.opt_path)
    set_seed(opt.seed)
    checkpoint = opt.checkpoint or str(Path(opt.model_dir) / "latest.tar")
    model, iteration = load_pretrained_model(opt, checkpoint, use_ema=not opt.no_ema)
    pipeline = DiffusePipeline(
        opt,
        model,
        opt.diffuser_name,
        opt.num_inference_steps,
        torch.device(f"cuda:{opt.gpu_id}"),
        torch_dtype=torch.float32,
    )
    prompts = [opt.text_prompt] * opt.num_samples
    motions, _ = pipeline.generate(
        prompts, torch.full((opt.num_samples,), opt.frames, dtype=torch.long)
    )
    mean = np.load(Path(opt.meta_dir) / "mean.npy")
    std = np.load(Path(opt.meta_dir) / "std.npy")
    output = Path(opt.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for index, motion in enumerate(motions):
        features = motion.float().cpu().numpy()
        joints = recover_from_ric(
            torch.from_numpy(features * std + mean).float(), opt.joints_num
        ).numpy()
        np.save(output / f"{index:03d}_features.npy", features)
        np.save(output / f"{index:03d}_joints.npy", joints)
    (output / "prompts.txt").write_text("\n".join(prompts) + "\n")
    print(f"Saved {len(motions)} motions from iteration {iteration} to {output}.")


if __name__ == "__main__":
    main()
