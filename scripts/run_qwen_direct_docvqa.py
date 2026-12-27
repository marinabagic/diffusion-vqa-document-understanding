#!/usr/bin/env python3
"""Resumable zero-shot DocVQA inference with Qwen2.5-VL and Transformers."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from tqdm.auto import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
BACKEND = "transformers-direct"


def load_completed(path: Path, seed: int, max_pixels: int) -> set[str]:
    completed: set[str] = set()
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}; repair the last line before resuming") from error
            if (row.get("model"), row.get("backend"), row.get("seed"), row.get("max_pixels")) != (
                MODEL, BACKEND, seed, max_pixels
            ):
                raise ValueError(f"Existing predictions in {path} use different inference settings")
            completed.add(str(row["id"]))
    return completed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/docvqa"))
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this run requires physical GPU 1")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=1 so only physical GPU 1 is visible")
    if not args.dataset_dir.is_dir():
        raise FileNotFoundError(args.dataset_dir)

    dataset = load_from_disk(str(args.dataset_dir))[args.split]
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(args.output, args.seed, args.max_pixels)
    print(f"DocVQA {args.split}: {len(dataset)} examples, {len(completed)} already saved", flush=True)
    if all(str(record.get("question_id", record.get("id"))) in completed for record in dataset):
        print("All selected predictions already exist", flush=True)
        return

    torch.manual_seed(args.seed)
    print(f"Loading {MODEL} on physical GPU 1; max_pixels={args.max_pixels}", flush=True)
    processor = AutoProcessor.from_pretrained(
        MODEL, min_pixels=256 * 28 * 28, max_pixels=args.max_pixels
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    ).eval()
    print(f"Model ready; GPU memory allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

    with args.output.open("a", encoding="utf-8") as stream:
        for record in tqdm(dataset, desc="Qwen direct DocVQA", mininterval=30):
            question_id = str(record.get("question_id", record.get("id")))
            if question_id in completed:
                continue
            question = str(record["question"])
            answers = record.get("answers", [])
            if not isinstance(answers, list):
                answers = [answers]
            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Answer the question using only the document. Return only the shortest answer.\nQuestion: " + question},
            ]}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            started = time.perf_counter()
            image = record["image"].convert("RGB")
            inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            response_ids = output_ids[:, inputs.input_ids.shape[1]:]
            prediction = processor.batch_decode(
                response_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()
            torch.cuda.synchronize()
            row = {
                "id": question_id,
                "prediction": prediction,
                "answers": answers,
                "seed": args.seed,
                "model": MODEL,
                "backend": BACKEND,
                "max_pixels": args.max_pixels,
                "latency_ms": (time.perf_counter() - started) * 1000,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            completed.add(question_id)
    print(f"Complete: {len(completed)} predictions saved in {args.output}", flush=True)


if __name__ == "__main__":
    main()
