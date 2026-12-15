"""Recompute metrics from a completed run without contacting a model."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import evaluate
from src.utils import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "dataset")
    args = parser.parse_args()
    dataset = read_json(args.predictions.parent / "run_config.json")["dataset_name"]
    evidence = read_json(args.data_dir / dataset / "gold_groups.json")
    print(json.dumps(evaluate(read_json(args.predictions), evidence), indent=2))


if __name__ == "__main__":
    main()
