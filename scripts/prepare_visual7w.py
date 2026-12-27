#!/usr/bin/env python3
"""Prepare the Visual7W telling task with original split and MC candidate sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = json.loads(args.annotations.read_text(encoding="utf-8"))
    splits = {"train": [], "val": [], "test": []}
    missing = 0
    for image in source["images"]:
        image_path = args.image_dir / image["filename"]
        if not image_path.exists():
            missing += 1
            continue
        split = image["split"]
        if split == "validation":
            split = "val"
        for qa in image["qa_pairs"]:
            candidates = [qa["answer"], *qa.get("multiple_choices", [])]
            splits[split].append(
                {
                    "id": str(qa["qa_id"]),
                    "image": str(image_path),
                    "question": qa["question"],
                    "answers": [qa["answer"]],
                    "candidates": candidates,
                    "question_type": qa.get("type", "unknown"),
                }
            )

    if missing or sum(map(len, splits.values())) != 139868:
        raise ValueError(f'Incomplete Visual7W Telling: missing {missing} images, split sizes {list(map(len, splits.values()))}')
    features = Features(
        {
            "id": Value("string"),
            "image": Image(),
            "question": Value("string"),
            "answers": Sequence(Value("string")),
            "candidates": Sequence(Value("string")),
            "question_type": Value("string"),
        }
    )
    dataset = DatasetDict({split: Dataset.from_list(rows, features=features) for split, rows in splits.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(args.output))
    print({split: len(rows) for split, rows in splits.items()})
    print(f"Skipped {missing} images with no local file.")


if __name__ == "__main__":
    main()
