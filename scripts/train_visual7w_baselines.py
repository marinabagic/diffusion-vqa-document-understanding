#!/usr/bin/env python3
"""Matched Visual7W CLIP-conditioned classifier and autoregressive baselines.

Both baselines use the same frozen CLIP ViT-B/32 image and question embeddings.
The classifier reports top-K answer classification and multiple-choice accuracy;
the decoder reports open-ended answer generation. They are intentionally separate
from the document-VQA experiments.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, CLIPModel, CLIPProcessor

from metrics import normalize_answer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_split(dataset, processor, model, device, batch_size=128):
    def collate(items):
        return {key: [item[key] for item in items] for key in items[0]}

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    image_features, question_features, answers, candidates, ids = [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Encoding CLIP"):
            inputs = processor(images=batch["image"], text=batch["question"], return_tensors="pt", padding=True).to(device)
            outputs = model(**inputs)
            image_features.append(F.normalize(outputs.image_embeds, dim=-1).cpu())
            question_features.append(F.normalize(outputs.text_embeds, dim=-1).cpu())
            answers.extend([item[0] for item in batch["answers"]])
            candidates.extend(batch["candidates"])
            ids.extend(batch["id"])
    return {"image": torch.cat(image_features), "question": torch.cat(question_features), "answers": answers, "candidates": candidates, "ids": ids}


def load_or_encode(dataset_dir, processor, model, device, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = {}
    data = load_from_disk(str(dataset_dir))
    for split in ("train", "val", "test"):
        path = cache_dir / f"{split}.pt"
        if path.exists():
            cached[split] = torch.load(path, map_location="cpu", weights_only=False)
        else:
            cached[split] = encode_split(data[split], processor, model, device)
            torch.save(cached[split], path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
    return cached


def save_predictions(path, predictions, split, seed, model_name, latency_ms):
    with path.open("w", encoding="utf-8") as stream:
        for index, prediction in enumerate(predictions):
            stream.write(json.dumps({"id": split["ids"][index], "prediction": prediction, "answers": [split["answers"][index]], "seed": seed, "model": model_name, "latency_ms": latency_ms}) + "\n")


def run_classifier(data, output_dir, seed, epochs, batch_size, top_k=3000):
    counts = Counter(normalize_answer(answer) for answer in data["train"]["answers"])
    vocabulary = [answer for answer, _ in counts.most_common(top_k)]
    answer_to_id = {answer: index for index, answer in enumerate(vocabulary)}
    condition = torch.cat([data["train"]["image"], data["train"]["question"]], dim=-1)
    labels = torch.tensor([answer_to_id.get(normalize_answer(answer), -100) for answer in data["train"]["answers"]])
    loader = DataLoader(TensorDataset(condition, labels), batch_size=batch_size, shuffle=True)
    model = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, len(vocabulary))).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    last = output_dir / "last.pt"
    first_epoch = 0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch = state["epoch"]
    model.train()
    for epoch in range(first_epoch, epochs):
        for features, target in tqdm(loader, desc=f"classifier seed {seed} epoch {epoch+1}/{epochs}", mininterval=30):
            features, target = features.cuda(), target.cuda()
            loss = F.cross_entropy(model(features), target, ignore_index=-100)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch+1), last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        print(f"classifier seed {seed}: completed epoch {epoch+1}/{epochs}", flush=True)
    test_condition = torch.cat([data["test"]["image"], data["test"]["question"]], dim=-1).cuda()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        scores = model(test_condition).cpu()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000 / len(test_condition)
    predictions = [vocabulary[int(row.argmax())] for row in scores]
    multiple_choice = []
    for row, choices, answer in zip(scores, data["test"]["candidates"], data["test"]["answers"]):
        choice_scores = [float(row[answer_to_id[normalize_answer(choice)]]) if normalize_answer(choice) in answer_to_id else float("-inf") for choice in choices]
        tied = [i for i, score in enumerate(choice_scores) if score == max(choice_scores)]
        multiple_choice.append(sum(normalize_answer(choices[i]) == normalize_answer(answer) for i in tied) / len(tied))
    save_predictions(output_dir / "test_predictions.jsonl", predictions, data["test"], seed, "CLIP-topK-classifier", elapsed)
    (output_dir / "classifier_metrics.json").write_text(json.dumps({"top_k": top_k, "mc_accuracy": float(np.mean(multiple_choice)), "latency_ms_per_example": elapsed}, indent=2), encoding="utf-8")


class AutoregressiveDecoder(nn.Module):
    def __init__(self, vocab_size, hidden=512, layers=4, heads=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden)
        self.position = nn.Embedding(48, hidden)
        self.condition = nn.Linear(512, hidden)
        layer = nn.TransformerDecoderLayer(hidden, heads, hidden * 4, batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.output = nn.Linear(hidden, vocab_size, bias=False)
        self.output.weight = self.embedding.weight

    def forward(self, image, question, tokens):
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        target = self.embedding(tokens) + self.position(positions)
        memory = torch.stack([self.condition(image), self.condition(question)], dim=1)
        mask = torch.triu(torch.ones(tokens.size(1), tokens.size(1), device=tokens.device, dtype=torch.bool), diagonal=1)
        return self.output(self.decoder(target, memory, tgt_mask=mask))


def run_autoregressive(data, output_dir, seed, epochs, batch_size):
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    train_answers = data["train"]["answers"]
    train_tokens = tokenizer(train_answers, max_length=48, padding="max_length", truncation=True, return_tensors="pt")["input_ids"]
    dataset = TensorDataset(data["train"]["image"], data["train"]["question"], train_tokens)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = AutoregressiveDecoder(tokenizer.vocab_size).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    last = output_dir / "last.pt"
    first_epoch = 0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch = state["epoch"]
    for epoch in range(first_epoch, epochs):
        model.train()
        for image, question, target in tqdm(loader, desc=f"AR seed {seed} epoch {epoch+1}/{epochs}", mininterval=30):
            image, question, target = image.cuda(), question.cuda(), target.cuda()
            logits = model(image, question, target[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target[:, 1:].reshape(-1), ignore_index=tokenizer.pad_token_id)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch+1), last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        print(f"autoregressive seed {seed}: completed epoch {epoch+1}/{epochs}", flush=True)
    image, question = data["test"]["image"].cuda(), data["test"]["question"].cuda()
    tokens = torch.full((len(image), 1), tokenizer.cls_token_id, device="cuda", dtype=torch.long)
    torch.cuda.synchronize()
    started = time.perf_counter()
    model.eval()
    with torch.no_grad():
        predictions = []
        for i in tqdm(range(0, len(image), batch_size), desc="AR Visual7W test decoding", mininterval=30):
            sl = slice(i, i + batch_size)
            seq = tokens[sl]
            for _ in range(31):
                nxt = model(image[sl], question[sl], seq)[:, -1].argmax(-1, keepdim=True)
                seq = torch.cat([seq, nxt], dim=1)
                if (seq == tokenizer.sep_token_id).any(1).all():
                    break
            for row in seq.tolist():
                predictions.append(tokenizer.decode(row[:row.index(tokenizer.sep_token_id)] if tokenizer.sep_token_id in row else row, skip_special_tokens=True))
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000 / len(image)
    save_predictions(output_dir / "test_predictions.jsonl", predictions, data["test"], seed, "CLIP-autoregressive-decoder", elapsed)
    (output_dir / "autoregressive_metrics.json").write_text(json.dumps({"latency_ms_per_example": elapsed, "max_answer_tokens": 32}, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", choices=["classifier", "autoregressive"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=96)
    args = parser.parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").cuda().eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    data = load_or_encode(args.dataset_dir, processor, clip, torch.device("cuda"), args.dataset_dir / "clip_cache")
    if args.baseline == "classifier":
        run_classifier(data, args.output_dir, args.seed, args.epochs, args.batch_size)
    else:
        run_autoregressive(data, args.output_dir, args.seed, args.epochs, args.batch_size)
    (args.output_dir / "run_config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
