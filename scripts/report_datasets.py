#!/usr/bin/env python3
"""Record split sizes and answer distributions without decoding page images."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_from_disk


def summarize(dataset, name):
    report = {}
    for split, rows in dataset.items():
        if "image" in rows.column_names:
            rows = rows.remove_columns("image")
        lengths, question_types, choices = [], Counter(), Counter()
        for row in rows:
            answers = row.get("answers") or []
            if answers:
                lengths.append(len(str(answers[0]).split()))
            if name == "visual7w":
                question_types[row.get("question_type", "unknown")] += 1
                choices[len(row.get("candidates") or [])] += 1
        report[split] = {
            "n_questions": len(rows),
            "n_with_reference_answer": len(lengths),
            "answer_words_median": float(np.median(lengths)) if lengths else None,
            "answer_words_p95": float(np.quantile(lengths, .95)) if lengths else None,
            "answer_words_bins": {
                "1": sum(v == 1 for v in lengths),
                "2": sum(v == 2 for v in lengths),
                "3": sum(v == 3 for v in lengths),
                "4-5": sum(4 <= v <= 5 for v in lengths),
                "6-10": sum(6 <= v <= 10 for v in lengths),
                "11+": sum(v >= 11 for v in lengths),
            },
        }
        if name == "visual7w":
            report[split]["question_types"] = dict(question_types)
            report[split]["candidate_count_distribution"] = dict(choices)
    return report


def main():
    output = Path("runs/targeted/dataset_report.json")
    report = {name: summarize(load_from_disk(f"data/{name}"), name)
              for name in ("docvqa", "visual7w")}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
