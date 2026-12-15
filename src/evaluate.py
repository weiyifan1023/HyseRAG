"""Macro retrieval and QA metrics for the four benchmark subsets."""

from collections import Counter
from statistics import mean
import re
import string

from unidecode import unidecode


def normalize(text, transliterate=False):
    if transliterate:
        text = unidecode(text)
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    if transliterate:
        return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())
    return " ".join(token for token in text.split() if token not in {"a", "an", "the"})


def answer_metrics(answer, gold):
    values = gold if isinstance(gold, list) else [gold]
    values = [str(v) for v in values if v is not None and str(v).strip()]
    expected = {normalize(v) for v in values} - {""}
    prediction = normalize(answer)
    tokens = prediction.split()
    f1 = 0.0
    for alias in expected:
        target = alias.split()
        common = sum((Counter(tokens) & Counter(target)).values())
        f1 = max(f1, 2 * common / (len(tokens) + len(target)))
    contain = bool(answer.strip()) and any(normalize(v, True) in normalize(answer, True) for v in values)
    return dict(contain_accuracy=float(contain), answer_f1=f1, exact_match=float(prediction in expected))


def retrieval_metrics(chunk_ids, groups, k=3):
    if not groups or not all(groups):
        raise ValueError("Missing gold evidence group")
    ranked = chunk_ids[:k]
    hits = sum(bool(set(ranked).intersection(group)) for group in groups)
    gold = set().union(*groups)
    first = next((i for i, cid in enumerate(ranked, 1) if cid in gold), None)
    return dict(recall_at_3=hits / len(groups), anygold_at_3=float(hits > 0),
                first_gold_mrr_at_3=1 / first if first else 0.0)


def evaluate(rows, evidence):
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty predictions with unique question IDs")
    fields = ["recall_at_3", "anygold_at_3", "first_gold_mrr_at_3"]
    if "pred_answer" in rows[0]:
        fields.extend(["contain_accuracy", "answer_f1", "exact_match"])
    if "llm_accuracy" in rows[0]:
        fields.append("llm_accuracy")
    for row in rows:
        groups = evidence["groups"][str(row["id"])]
        row.update(retrieval_metrics(row["chunk_ids"], groups))
        if "pred_answer" in row:
            row.update(answer_metrics(row["pred_answer"], row["gold_answer"]))
    return dict(questions=len(rows), gold_unit_type=evidence["unit"],
                **{name: mean(row[name] for row in rows) for name in fields})
