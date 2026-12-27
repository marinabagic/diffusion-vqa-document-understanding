#!/usr/bin/env python3
"""Convert archived DiffuSeq JSON lines to the common evaluation schema."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def metadata_from_name(path: Path) -> dict[str, int | str]:
    match = re.search(r"seed(\d+)_clampstep\d+_step(\d+)_modelsteps([^.]*)", path.name)
    if not match:
        return {"seed": -1, "sampling_steps": -1, "checkpoint": "unknown"}
    return {"seed": int(match.group(1)), "sampling_steps": int(match.group(2)), "checkpoint": match.group(3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.input_dir.rglob("*.json"))
    if not files:
        raise FileNotFoundError(f"No archived sample JSON files below {args.input_dir}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.output.open("w", encoding="utf-8") as destination:
        for path in files:
            metadata = metadata_from_name(path)
            with path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source):
                    record = json.loads(line)
                    question = str(record.get("question", "")).strip()
                    identifier = hashlib.sha1(f"{path.name}:{line_number}:{question}".encode()).hexdigest()
                    normalized = {
                        "id": identifier,
                        "prediction": record["predicted_answer"],
                        "answers": [record["actual_answer"]],
                        "source": question,
                        "model": "archived_diffuseq_clip_conditioned",
                        **metadata,
                    }
                    destination.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                    written += 1
    print(f"Wrote {written} predictions to {args.output}")


if __name__ == "__main__":
    main()
