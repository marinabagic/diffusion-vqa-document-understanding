#!/usr/bin/env python3
"""Download a public document-VQA dataset into a reproducible local cache."""

import argparse
from pathlib import Path

from datasets import load_dataset


SOURCES = {
    "docvqa": "pixparse/docvqa-single-page-questions",
    "docvqa-smoke": "nielsr/docvqa_1200_examples",
    "chartqa": "HuggingFaceM4/ChartQA",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(SOURCES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token", default=None, help="Optional Hugging Face access token.")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(SOURCES[args.dataset], token=args.token)
    dataset.save_to_disk(str(args.output))
    print(f"Saved {args.dataset} to {args.output}")
    for split, values in dataset.items():
        print(f"{split}: {len(values)} records; columns={values.column_names}")


if __name__ == "__main__":
    main()
