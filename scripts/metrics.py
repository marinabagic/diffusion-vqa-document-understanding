"""Normalization, document-VQA metrics, and confidence intervals."""

from __future__ import annotations

import re
import string
from collections.abc import Iterable

import numpy as np

SPECIAL_TOKENS = re.compile(r"\[(?:CLS|SEP|PAD|MASK|UNK)\]", flags=re.IGNORECASE)
WHITESPACE = re.compile(r"\s+")
PUNCTUATION = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    text = SPECIAL_TOKENS.sub(" ", str(text))
    text = text.lower().translate(PUNCTUATION)
    return WHITESPACE.sub(" ", text).strip()


def normalized_exact_match(prediction: str, answers: Iterable[str]) -> float:
    prediction = normalize_answer(prediction)
    return float(any(prediction == normalize_answer(answer) for answer in answers))


def levenshtein_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insert_cost = current[-1] + 1
            delete_cost = previous[j] + 1
            substitute_cost = previous[j - 1] + (left_char != right_char)
            current.append(min(insert_cost, delete_cost, substitute_cost))
        previous = current
    return previous[-1]


def anls(prediction: str, answers: Iterable[str], threshold: float = 0.5) -> float:
    prediction = SPECIAL_TOKENS.sub('', prediction).lower().strip()
    scores = []
    for answer in answers:
        answer = SPECIAL_TOKENS.sub('', answer).lower().strip()
        denominator = max(len(prediction), len(answer), 1)
        similarity = 1.0 - levenshtein_distance(prediction, answer) / denominator
        scores.append(similarity if similarity > threshold else 0.0)
    return max(scores, default=0.0)


def bootstrap_mean(values: list[float], seed: int = 13, repeats: int = 2000) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan")}
    rng = np.random.default_rng(seed)
    samples = [rng.choice(array, size=len(array), replace=True).mean() for _ in range(repeats)]
    return {
        "mean": float(array.mean()),
        "lower": float(np.quantile(samples, 0.025)),
        "upper": float(np.quantile(samples, 0.975)),
    }
