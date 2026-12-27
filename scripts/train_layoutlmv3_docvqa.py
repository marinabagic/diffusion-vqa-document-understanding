#!/usr/bin/env python3
"""Fine-tune an OCR-and-layout extractive baseline on DocVQA.

The script deliberately uses page images, OCR words, and normalized bounding boxes.
It does not silently fall back to an image-only pipeline when OCR fields are absent.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from datasets import load_from_disk
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import LayoutLMv3ForQuestionAnswering, LayoutLMv3Processor, get_linear_schedule_with_warmup

from metrics import anls, normalize_answer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_split(dataset, requested: str):
    aliases = {"validation": ("validation", "val", "test"), "train": ("train",)}
    for candidate in aliases[requested]:
        if candidate in dataset:
            return dataset[candidate]
    raise KeyError(f"No {requested} split. Available: {list(dataset)}")


def ocr_fields(record: dict) -> tuple[list[str], list[list[int]]]:
    if "words" in record and "bounding_boxes" in record:
        return record["words"], record["bounding_boxes"]
    ocr = record.get("ocr_results")
    if isinstance(ocr, dict) and "lines" in ocr:
        words, boxes = [], []
        for line in ocr["lines"] or []:
            for word in line["words"]:
                points = word["bounding_box"]
                xs, ys = points[::2], points[1::2]
                box = [min(xs)/ocr["width"], min(ys)/ocr["height"], max(xs)/ocr["width"], max(ys)/ocr["height"]]
                boxes.append([min(1000, max(0, round(v*1000))) for v in box])
                words.append(word["text"])
        return words, boxes
    if isinstance(ocr, dict):
        words = ocr.get("words", ocr.get("tokens"))
        boxes = ocr.get("bounding_boxes", ocr.get("boxes"))
        if words is not None and boxes is not None:
            return words, boxes
    raise ValueError("Dataset lacks OCR words and boxes. Run inspect_dataset.py and adapt ocr_fields() for this schema.")


def get_question(record: dict) -> str:
    return record.get("question", record.get("query"))


def get_answers(record: dict) -> list[str]:
    answers = record.get("answers", record.get("answer", []))
    return answers if isinstance(answers, list) else [answers]


def find_answer_span(words: list[str], answers: list[str]) -> tuple[int, int] | None:
    normalized_words = [normalize_answer(word) for word in words]
    for answer in answers:
        target = normalize_answer(answer).split()
        if not target:
            continue
        for start in range(0, len(normalized_words) - len(target) + 1):
            if normalized_words[start:start + len(target)] == target:
                return start, start + len(target) - 1
    return None


class DocVQADataset(Dataset):
    def __init__(self, records, processor, max_length: int, training: bool):
        self.records = records
        self.processor = processor
        self.max_length = max_length
        self.training = training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        words, boxes = ocr_fields(record)
        if len(words) != len(boxes):
            raise ValueError(f"DocVQA question {record.get('question_id', index)} has {len(words)} OCR words but {len(boxes)} boxes")
        empty_ocr = len(words) == 0
        if empty_ocr:
            # The LayoutLMv3 tokenizer cannot encode an empty text_pair.
            # Keep the page in the benchmark and mark the missing OCR explicitly.
            words, boxes = [self.processor.tokenizer.unk_token], [[0, 0, 0, 0]]
        answers = get_answers(record)
        try:
            encoded = self.processor(
                record["image"].convert("RGB"),
                get_question(record),
                words,
                boxes=boxes,
                truncation="only_second",
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )
        except Exception as exc:
            raise ValueError(f"Failed to encode DocVQA question {record.get('question_id', index)} (row {index}, OCR words {len(words)})") from exc
        word_ids = [w if s == 1 else None for w, s in zip(encoded.word_ids(), encoded.sequence_ids())]
        start_position = end_position = 0
        if self.training:
            span = find_answer_span(words, answers)
            if span is not None:
                token_positions = [pos for pos, word_id in enumerate(word_ids) if word_id is not None and span[0] <= word_id <= span[1]]
                if token_positions:
                    start_position, end_position = token_positions[0], token_positions[-1]
        model_inputs = {key: value.squeeze(0) for key, value in encoded.items()}
        model_inputs.update(
            {
                "start_positions": torch.tensor(start_position),
                "end_positions": torch.tensor(end_position),
                "meta": {"id": str(record.get("question_id", record.get("id", index))), "answers": answers, "words": words, "word_ids": word_ids, "empty_ocr": empty_ocr},
            }
        )
        return model_inputs


def collate(batch):
    meta = [item.pop("meta") for item in batch]
    output = {key: torch.stack([item[key] for item in batch]) for key in batch[0]}
    output["meta"] = meta
    return output


def decode_span(start_logits, end_logits, meta):
    if meta.get("empty_ocr"):
        return ""
    start = int(start_logits.argmax().item())
    end = int(end_logits.argmax().item())
    if end < start:
        end = start
    ids = [word_id for word_id in meta["word_ids"][start:end + 1] if word_id is not None]
    if not ids:
        return ""
    return " ".join(meta["words"][min(ids):max(ids) + 1])


@torch.no_grad()
def evaluate(model, loader, accelerator, output_file: Path | None, seed: int):
    model.eval()
    values, records = [], []
    for batch in tqdm(loader, disable=not accelerator.is_local_main_process,
                      desc="DocVQA validation", mininterval=30):
        meta = batch.pop("meta")
        outputs = model(**batch)
        for start_logits, end_logits, item in zip(outputs.start_logits, outputs.end_logits, meta):
            prediction = decode_span(start_logits, end_logits, item)
            values.append(anls(prediction, item["answers"]))
            records.append(
                {
                    "id": item["id"],
                    "prediction": prediction,
                    "answers": item["answers"],
                    "seed": seed,
                    "model": "microsoft/layoutlmv3-base",
                    "latency_ms": None,
                }
            )
    gathered_values = accelerator.gather_for_metrics(torch.tensor(values, device=accelerator.device)).cpu().tolist()
    if accelerator.is_main_process and output_file:
        with output_file.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return float(np.mean(gathered_values)) if gathered_values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--model", default="microsoft/layoutlmv3-base")
    args = parser.parse_args()

    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation, mixed_precision="bf16")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = load_from_disk(str(args.dataset_dir))
    processor = LayoutLMv3Processor.from_pretrained(args.model, apply_ocr=False)
    train_data = DocVQADataset(resolve_split(raw, "train"), processor, args.max_length, training=True)
    validation_data = DocVQADataset(resolve_split(raw, "validation"), processor, args.max_length, training=False)
    train_loader = DataLoader(train_data, batch_size=args.train_batch_size, shuffle=True, collate_fn=collate, num_workers=4, pin_memory=True)
    validation_loader = DataLoader(validation_data, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate, num_workers=4, pin_memory=True)
    model = LayoutLMv3ForQuestionAnswering.from_pretrained(args.model)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = args.epochs * max(1, len(train_loader) // args.gradient_accumulation)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.06), total_steps)
    model, optimizer, train_loader, validation_loader, scheduler = accelerator.prepare(model, optimizer, train_loader, validation_loader, scheduler)

    last = args.output_dir / "last_training.pt"
    first_epoch, best_anls, history = 0, -1.0, []
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        accelerator.unwrap_model(model).load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first_epoch, best_anls, history = state["epoch"], state["best_anls"], state["history"]
        accelerator.print(f"Resuming DocVQA LayoutLMv3 at epoch {first_epoch+1}/{args.epochs}")
    for epoch in range(first_epoch + 1, args.epochs + 1):
        model.train()
        running_loss = []
        for batch in tqdm(train_loader, disable=not accelerator.is_local_main_process,
                          desc=f"DocVQA LayoutLMv3 epoch {epoch}/{args.epochs}", mininterval=30):
            batch.pop("meta")
            with accelerator.accumulate(model):
                outputs = model(**batch)
                accelerator.backward(outputs.loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            running_loss.append(float(outputs.loss.detach()))
        validation_anls = evaluate(model, validation_loader, accelerator, None, args.seed)
        epoch_result = {"epoch": epoch, "train_loss": float(np.mean(running_loss)), "validation_anls": validation_anls}
        history.append(epoch_result)
        accelerator.print(epoch_result)
        if validation_anls > best_anls:
            best_anls = validation_anls
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                unwrapped.save_pretrained(args.output_dir / "best_model")
                processor.save_pretrained(args.output_dir / "best_model")
        if accelerator.is_main_process:
            torch.save(dict(model=accelerator.unwrap_model(model).state_dict(),
                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            epoch=epoch, best_anls=best_anls, history=history),
                       last.with_suffix(".tmp"))
            last.with_suffix(".tmp").replace(last)
            (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        best_model = LayoutLMv3ForQuestionAnswering.from_pretrained(args.output_dir / "best_model")
        accelerator.unwrap_model(model).load_state_dict(best_model.state_dict())
    accelerator.wait_for_everyone()
    evaluate(model, validation_loader, accelerator, args.output_dir / "validation_predictions.jsonl", args.seed)
    if accelerator.is_main_process:
        (args.output_dir / "run_config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
