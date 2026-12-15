#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for dataset in popqa hotpotqa 2wikimultihop musique; do
    python run.py --dataset_name "$dataset" "$@"
done
