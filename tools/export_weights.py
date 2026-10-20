"""Export an inference checkpoint without optimizer state and record its checksum."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=["t2m", "kit"], required=True)
    parser.add_argument("--selection", choices=["model_ema", "encoder"], default="model_ema")
    args = parser.parse_args()
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.output.exists():
        parser.error("The output already exists; choose a new path.")
    if args.selection not in source:
        parser.error(f"Checkpoint has no {args.selection!r} state.")
    state = {
        k.removeprefix("module."): v for k, v in source[args.selection].items() if k != "n_averaged"
    }
    expected_dim = 263 if args.dataset == "t2m" else 251
    if state["input_process.poseEmbedding.weight"].shape[1] != expected_dim:
        parser.error("Checkpoint input dimension does not match the selected dataset.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder": state,
            "total_it": source.get("total_it", 0),
            "weights_selection": args.selection,
            "dataset": args.dataset,
        },
        args.output,
    )
    manifest = {
        "file": args.output.name,
        "bytes": args.output.stat().st_size,
        "sha256": sha256(args.output),
        "source_sha256": sha256(args.checkpoint),
        "dataset": args.dataset,
        "selection": args.selection,
        "total_it": source.get("total_it", 0),
        "input_dim": expected_dim,
        "state_tensors": len(state),
        "optimizer_included": False,
        "license": "MIT",
        "benchmark_reproduced": False,
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
