"""Validate the four packaged subsets without installing any dependencies."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PRESETS
from src.utils import attach_queries, load_data, read_json


def check(dataset):
    directory = ROOT / "dataset" / dataset
    questions, passages = load_data(directory)
    attach_queries(questions, read_json(directory / "self_queries.json"))
    evidence = read_json(directory / "gold_groups.json")
    groups = evidence["groups"]
    if len(questions) != 1000 or set(groups) != {str(q["id"]) for q in questions}:
        raise ValueError(f"{dataset}: unexpected question count or evidence IDs")
    for q in questions:
        key = str(q["id"])
        if not q["answer"] or not groups[key]:
            raise ValueError(f"{dataset}: missing answer or evidence for {key}")
        for group in groups[key]:
            if not group or any(type(i) is not int or not 0 <= i < len(passages) for i in group):
                raise ValueError(f"{dataset}: invalid chunk IDs for {key}")
    print(f"{dataset}: {len(questions)} questions, {len(passages)} chunks, {evidence['unit']}")


if __name__ == "__main__":
    for dataset in PRESETS:
        check(dataset)
