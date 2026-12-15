"""I/O and reproducibility helpers."""

import json
import os
import random
import tempfile
from pathlib import Path


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, path)


def seed_everything(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data(directory):
    questions = read_json(directory / "questions.json")
    chunks = read_json(directory / "chunks.json")
    if not questions or len({str(q["id"]) for q in questions}) != len(questions):
        raise ValueError("Expected nonempty questions with unique IDs")
    if not all(isinstance(c, str) and c.strip() for c in chunks):
        raise ValueError("Invalid chunks")
    # Reproduce the exact input text, including the outer numeric ID wrapper.
    return questions, [f"{i}:{chunk}" for i, chunk in enumerate(chunks)]


def attach_queries(questions, queries):
    if len(questions) != len(queries):
        raise ValueError("Self-query count differs from question count")
    for question, query in zip(questions, queries):
        if (query["id"] != question["id"] or query["question"] != question["question"]
                or not query["pseudo_content"].strip()):
            raise ValueError(f"Self-query misalignment for question {question['id']}")
        question["pseudo_content"] = query["pseudo_content"]
