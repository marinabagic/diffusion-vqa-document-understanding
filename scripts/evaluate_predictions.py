#!/usr/bin/env python3
"""Evaluate JSONL predictions with normalization, ANLS, EM, text metrics, and CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bert_score import score as bert_score
from rouge_score import rouge_scorer

from metrics import anls, bootstrap_mean, normalized_exact_match, normalize_answer


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bertscore-model", default="roberta-large")
    parser.add_argument("--rescale-with-baseline", action="store_true")
    parser.add_argument("--bootstrap-seed", type=int, default=13)
    args = parser.parse_args()

    records = load_records(args.predictions)
    if not records:
        raise ValueError("Prediction file is empty.")
    predictions = [normalize_answer(record["prediction"]) for record in records]
    references = [[normalize_answer(answer) for answer in record["answers"]] for record in records]
    primary_references = [answers[0] if answers else "" for answers in references]

    exact = [normalized_exact_match(prediction, answers) for prediction, answers in zip(predictions, references)]
    anls_values = [anls(r["prediction"], r["answers"]) for r in records]
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_values = [rouge.score(reference, prediction)["rougeL"].fmeasure for prediction, reference in zip(predictions, primary_references)]
    from sacrebleu import corpus_bleu
    from nltk.translate.meteor_score import meteor_score
    bleu_value = corpus_bleu(predictions, [primary_references]).score
    meteor_value = sum(meteor_score([r.split() for r in refs], pred.split()) for pred, refs in zip(predictions, references)) / len(records)
    # bert-score 0.3.13 calls a tokenizer method removed in Transformers 5
    # when an input is empty. Such examples have a defined score here instead:
    # zero if only one side is empty, one if both sides are empty.
    valid = [i for i, (pred, ref) in enumerate(zip(predictions, primary_references)) if pred and ref]
    bert_values = [float(bool(pred == ref)) if not (pred and ref) else 0.0
                   for pred, ref in zip(predictions, primary_references)]
    layer = 17 if args.bertscore_model == "roberta-large" else None
    if valid:
        options = {"num_layers": layer} if layer is not None else {}
        _, _, bert_f1 = bert_score(
            [predictions[i] for i in valid],
            [primary_references[i] for i in valid],
            model_type=args.bertscore_model,
            lang="en",
            rescale_with_baseline=args.rescale_with_baseline,
            verbose=True,
            **options,
        )
        for i, value in zip(valid, bert_f1.tolist()):
            bert_values[i] = float(value)
    latencies = [float(record["latency_ms"]) for record in records if record.get("latency_ms") is not None]

    output = {
        "n_examples": len(records),
        "normalization": "lowercase; strip [CLS]/[SEP]/[PAD]/[MASK]/[UNK]; remove ASCII punctuation; collapse whitespace",
        "exact_match": bootstrap_mean(exact, args.bootstrap_seed),
        "anls": bootstrap_mean(anls_values, args.bootstrap_seed),
        "rougeL": bootstrap_mean(rouge_values, args.bootstrap_seed),
        "bertscore_f1": bootstrap_mean(bert_values, args.bootstrap_seed),
        "bertscore_model": args.bertscore_model,
        "bertscore_layer": layer,
        "bertscore_empty_policy": "one for both empty; zero for exactly one empty",
        "bertscore_nonempty_pairs": len(valid),
        "bertscore_empty_pairs": len(records) - len(valid),
        "bertscore_rescaled": args.rescale_with_baseline,
        "sacrebleu": float(bleu_value),
        "meteor": float(meteor_value),
        "latency_ms": bootstrap_mean(latencies, args.bootstrap_seed) if latencies else None,
        "seeds": sorted({record.get("seed") for record in records if record.get("seed") is not None}),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
