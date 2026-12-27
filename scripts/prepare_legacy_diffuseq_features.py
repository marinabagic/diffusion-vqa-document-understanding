#!/usr/bin/env python3
"""Create the original DiffuSeq-compatible CLIP feature files from full Visual7W."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import torch
from datasets import load_from_disk
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import CLIPModel, CLIPProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/legacy_visual7w"))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    dataset = load_from_disk(str(args.dataset_dir))

    def collate(items):
        return {key: [item[key] for item in items] for key in items[0]}

    for split in ("train", "val", "test"):
        records = []
        loader = DataLoader(dataset[split], batch_size=args.batch_size, collate_fn=collate)
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Encoding {split}"):
                inputs = processor(images=batch["image"], text=batch["question"], return_tensors="pt", padding=True).to(device)
                outputs = model(**inputs)
                image = F.normalize(outputs.image_embeds, dim=-1)
                question = F.normalize(outputs.text_embeds, dim=-1)
                answer_text = [answers[0] for answers in batch["answers"]]
                answer_inputs = processor.tokenizer(answer_text, return_tensors="pt", padding=True, truncation=True).to(device)
                answer = F.normalize(model.get_text_features(**answer_inputs), dim=-1)
                for index in range(len(batch["id"])):
                    records.append(
                        {
                            "filename": str(batch["id"][index]),
                            "question": batch["question"][index],
                            "answer": batch["answers"][index][0],
                            "features_answer": answer[index].cpu(),
                            "features_quest_img": torch.cat([image[index], question[index]]).cpu(),
                        }
                    )
        with (args.output_dir / f"data_features_CLIP_{split}_all_features.pkl").open("wb") as stream:
            pickle.dump(records, stream, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"{split}: {len(records)} records")


if __name__ == "__main__":
    main()
