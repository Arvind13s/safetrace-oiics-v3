#!/usr/bin/env python3
"""Safely extract an Adaption checkpoint archive."""
from __future__ import annotations

import argparse
import tarfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.exists():
        parser.error(f"Archive does not exist: {args.archive}")

    args.output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive, "r:gz") as tar:
        # Python 3.12+ supports the data filter. It prevents path traversal in archives.
        if hasattr(tarfile, "data_filter"):
            tar.extractall(args.output, filter="data")
        else:
            root = args.output.resolve()
            for member in tar.getmembers():
                target = (args.output / member.name).resolve()
                if root not in target.parents and target != root:
                    raise RuntimeError(f"Unsafe archive member path: {member.name}")
            tar.extractall(args.output)

    print(f"Extracted checkpoint to: {args.output}")
    print("Find adapter_config.json and adapter_model.safetensors under the extracted directory; pass that directory to --adapter.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
