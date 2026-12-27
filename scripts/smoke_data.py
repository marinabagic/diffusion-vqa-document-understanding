"""Prepare disjoint two-example GPU fixtures and validate model output records."""
import json
import sys
from pathlib import Path
from datasets import DatasetDict, load_from_disk


def verify(path, expected):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 2 or {str(r["id"]) for r in rows} != set(expected):
        raise ValueError(f"{path}: incomplete or mismatched predictions")
    if not all(isinstance(r["prediction"], str) and r["answers"] for r in rows):
        raise ValueError(f"{path}: invalid prediction schema")


if sys.argv[1] == "--verify":
    root = Path(sys.argv[2])
    for name, split, field in [("docvqa","validation","question_id"),("visual7w","test","id")]:
        ids = list(map(str, load_from_disk("data/"+name)[split][field]))
        verify(root/f"diffusion_{name}"/f"{split}_seed13_steps3_predictions.jsonl", ids)
        for model in (["layout"] if name=="docvqa" else ["classifier","autoregressive"]):
            verify(root/model/f"{split}_predictions.jsonl", ids)
elif sys.argv[1] == "--verify-qwen":
    path = Path(sys.argv[2])
    ids = load_from_disk(str(path.parent/"gpu0/data/docvqa"))["validation"]["question_id"]
    verify(path, list(map(str,ids)))
    if any(not json.loads(line)["prediction"].strip() for line in path.read_text().splitlines()):
        raise ValueError("Empty Qwen response")
else:
    for name in ("visual7w","docvqa"):
        dataset = load_from_disk("data/"+name)
        for gpu in range(2):
            sample = DatasetDict({k:v.select(range(2*gpu,2*gpu+2)) for k,v in dataset.items()})
            sample.save_to_disk(str(Path(sys.argv[1])/f"gpu{gpu}"/"data"/name))
