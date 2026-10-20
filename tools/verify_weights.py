"""Verify checkpoint, option, and normalization files against the release manifest."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["t2m", "kit"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "weights/manifest.json").read_text())
    count = 0
    for artifact in manifest["artifacts"]:
        if args.dataset and artifact["dataset"] != args.dataset:
            continue
        for entry in [artifact, *artifact.get("support_files", [])]:
            path = root / entry["file"]
            if not path.is_file():
                raise SystemExit(f"Missing file: {entry['file']}")
            if sha256(path) != entry["sha256"]:
                raise SystemExit(f"Checksum mismatch: {entry['file']}")
            count += 1
    print(f"Verified {count} release files.")


if __name__ == "__main__":
    main()
