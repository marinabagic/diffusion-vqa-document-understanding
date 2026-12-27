#!/usr/bin/env python3
"""Create matched Visual7W subsets and score generated answers against four choices."""
import json
from pathlib import Path

import torch
from datasets import load_from_disk
from torch.nn.functional import normalize
from tqdm.auto import tqdm
from transformers import CLIPModel, CLIPProcessor

from metrics import normalize_answer


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    root = Path("runs/targeted")
    diffusion = Path("runs/diffusion_visual7w_reviewer_focused/test_seed13_steps2000_n1024_predictions.jsonl")
    sources = {
        "diffusion": diffusion,
        "classifier": root / "visual7w_classifier_seed13/test_predictions.jsonl",
        "autoregressive": root / "visual7w_autoregressive_seed13/test_predictions.jsonl",
    }
    selected = read(diffusion)
    ids = [str(row["id"]) for row in selected]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate Visual7W test IDs in diffusion subset")
    id_set = set(ids)
    dataset = load_from_disk("data/visual7w")["test"].remove_columns("image")
    reference = {str(row["id"]): row for row in dataset if str(row["id"]) in id_set}
    if len(reference) != len(ids):
        raise ValueError("Some diffusion IDs are missing in Visual7W test")

    encoder_name = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(encoder_name)
    model = CLIPModel.from_pretrained(encoder_name).cuda().eval()
    for name, source in sources.items():
        predictions = {str(row["id"]): row for row in read(source) if str(row["id"]) in id_set}
        if len(predictions) != len(ids):
            raise ValueError(f"{name} lacks matched predictions")
        rows = [predictions[key] for key in ids]
        subset_file = root / f"visual7w_{name}_matched1024_predictions.jsonl"
        with subset_file.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        correct = []
        with torch.inference_mode():
            for offset in tqdm(range(0, len(rows), 32), desc=f"Visual7W {name} candidate ranking", mininterval=30):
                batch = rows[offset:offset+32]
                texts = []
                for row in batch:
                    candidates = reference[str(row["id"])]["candidates"]
                    if len(candidates) != 4:
                        raise ValueError(f"Expected four choices for Visual7W ID {row['id']}, got {len(candidates)}")
                    texts.extend([normalize_answer(row["prediction"])] +
                                 [normalize_answer(c) for c in candidates])
                inputs = processor(text=texts, padding=True, truncation=True, return_tensors="pt").to("cuda")
                features = model.get_text_features(**inputs)
                features = getattr(features, "pooler_output", features)
                if not isinstance(features, torch.Tensor) or features.ndim != 2 or features.shape[0] != len(texts):
                    raise TypeError(f"Unexpected CLIP text feature shape: {type(features)}")
                vectors = normalize(features, dim=-1).reshape(len(batch), 5, -1)
                choices = (vectors[:, 0:1] * vectors[:, 1:]).sum(-1).argmax(-1).cpu().tolist()
                for row, choice in zip(batch, choices):
                    sample = reference[str(row["id"])]
                    correct.append(float(normalize_answer(sample["candidates"][choice]) ==
                                         normalize_answer(sample["answers"][0])))
        summary = {"n_examples": len(rows), "accuracy": sum(correct) / len(correct),
                   "method": "generated-answer CLIP text cosine to four Visual7W candidates",
                   "encoder": encoder_name, "subset": "fixed seed 2026, 1024 test examples",
                   "source": str(source)}
        output = root / f"visual7w_{name}_matched1024_mc.json"
        output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"{name}: {summary['accuracy']:.4f} MC on {len(rows)} matched examples", flush=True)


if __name__ == "__main__":
    main()
