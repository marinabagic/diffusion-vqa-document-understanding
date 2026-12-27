#!/usr/bin/env python3
"""Print the schema and one redacted structural example before training."""

import argparse
import json
from pathlib import Path

from datasets import load_from_disk


def simplify(value):
    if isinstance(value, dict):
        return {key: simplify(item) for key, item in value.items()}
    if isinstance(value, list):
        return [simplify(item) for item in value[:3]]
    if hasattr(value, "size"):
        return {"image_size": value.size, "image_mode": value.mode}
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_from_disk(str(args.dataset_dir))
    for split, values in dataset.items():
        print(f"\n[{split}] n={len(values)}")
        print(values.features)
        print(json.dumps(simplify(values[0]), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
