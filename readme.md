# HyseRAG

HyseRAG builds a soft hierarchical index over text passages using hyperbolic
graph convolutions and differentiable structural entropy. At retrieval time,
the query is inserted into the passage graph. The system combines a community
prior, MPNet cosine similarity, Lorentz distance and entity matches to select
three passages for a reader.

## Installation

Use Python 3.11 on Linux. CUDA is recommended for training. The implementation
also runs on CPU and uses native PyTorch scatter operations.

```bash
git clone https://github.com/weiyifan1023/HyseRAG.git
cd HyseRAG
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_trf
python scripts/check_data.py
```

The default encoder is `sentence-transformers/all-mpnet-base-v2` (768
dimensions). The first run downloads the model. To run with local assets,
pass a SentenceTransformers directory to `--embedding_model` and an installed
pipeline name or directory to `--spacy_model`. The reference NER pipeline is
`en_core_web_trf` 3.8.0.

## Quick start

Run an end-to-end retrieval check without an API key:

```bash
python run.py --dataset_name 2wikimultihop --stage retrieve --epochs 2 --limit 5
```

This trains for only two epochs and evaluates five questions. The entire
corpus is indexed even with `--limit`. The first run can take longer because
it extracts entities and embeds the corpus and entity vocabulary.

To run the main experiment, omit `--epochs` and `--limit`:

```bash
# Index only
python run.py --dataset_name hotpotqa --stage index

# Index and evaluate retrieval, without a reader or judge
python run.py --dataset_name musique --stage retrieve
bash scripts/run_all.sh --stage retrieve
```

For the full QA experiment, set `OPENAI_API_KEY` in your shell or secret
manager. Set `OPENAI_BASE_URL` only if using a compatible endpoint. The
default reader and judge are both `gpt-4o-mini`. The full stage sends
questions and retrieved passages to the reader and predicted and reference
answers to the judge. API charges may apply. Never commit credentials.

```bash
python run.py --dataset_name popqa --stage full
bash scripts/run_all.sh --stage full
```

Run `python run.py --help` for all options. `--device auto` chooses CUDA
when available, otherwise CPU. Use `--device cuda:0` or `--device cpu` to
override it. Reduce `--batch_size` for corpus and entity encoding if needed.
`--max_workers` sets API concurrency; `--llm_model` selects the reader and
judge. Changing the reader does not regenerate the bundled self-queries.

## Main settings

All runs use a fixed Top-3 passage budget. Widths are ordered from the
leaves toward the root and are upper bounds on the number of communities.
Height counts the edges from root to chunk. The presets are in
[src/config.py](src/config.py).

| Dataset argument | Questions | Chunks | Widths | Height | Recall unit |
| --- | ---: | ---: | --- | ---: | --- |
| `popqa` | 1,000 | 1,186 | [40] | 2 | Supporting document |
| `hotpotqa` | 1,000 | 1,311 | [40, 8] | 3 | Supporting document |
| `2wikimultihop` | 1,000 | 658 | [40, 8] | 3 | Gold chunk |
| `musique` | 1,000 | 1,354 | [40, 8] | 3 | Gold chunk |

**Indexing.** Build a symmetrized 10-nearest-neighbor graph using MPNet
cosine similarities. Two Lorentz graph convolutions encode chunks with 256
spatial coordinates and one time coordinate. During training, fuse a learned
8-neighbor graph with coefficient 0.01. The model optimizes differentiable
structural entropy using AdamW for 2,000 epochs (learning rate 0.005, weight
decay 0.0001, convolution dropout 0.5, seed 42).

**Hierarchy.** For each child-to-parent assignment matrix `S`, normalize
`S.T @ X` in the Lorentz model and form the parent graph `S.T @ A @ S`.
The effective Gumbel-Softmax temperature is 0.1 in both training and
extraction. Extraction uses the original semantic graph. The root is shared
by all top-level communities.

**Retrieval.** Form Euclidean prototypes by normalizing the
membership-weighted sums of MPNet embeddings immediately above the leaves.
A chunk is eligible in every community where its membership exceeds 0.1.
The prior is the maximum nonnegative cosine over these communities, without
multiplying the cosine by membership again. All active communities are scored.

For each expanded query, connect up to 10 nearest chunks with edge weights
`exp(-(1 - cosine) / 0.3)` of at least 0.1. Row-normalize the augmented graph
and apply the trained leaf encoder to query and chunks together. The fine
score combines min-max normalized cosine and reciprocal Lorentz distance
`1 / (1 + distance)` with weights 0.8 and 0.2, then adds an entity-match
bonus. The final score is `0.4 * prior + 0.6 * fine`.

## Data and metrics

Each `dataset/<dataset_name>/` directory contains a processed subset, not
the full upstream benchmark:

- `chunks.json`: passages in index order. The loader retains the numeric
  prefix convention used for the original MPNet inputs.
- `questions.json`: question IDs, text, reference answers and annotations.
- `self_queries.json`: cached query expansions aligned by ID and text.
  If missing, retrieval needs an API key to generate expansions; generated
  files go to the run directory.
- `gold_groups.json`: evaluation-only mapping from question ID to lists of
  equivalent zero-based chunk IDs, one list per evidence unit.

Recall@3 averages the fraction of gold units covered per question. A unit
counts once when any of its chunk IDs is retrieved. Hit@3 measures whether
any gold unit is covered. First-Gold MRR@3 uses the reciprocal rank of
the first gold hit, or zero for a miss. Full runs also report normalized
gold-in-prediction containment, judge accuracy, token F1 and exact match.
Scores are fractions. Stochastic assignments, hardware and API responses
can affect reproducibility.

## Files and outputs

```text
dataset/                 Four benchmark subsets
scripts/
  check_data.py          Validate the packaged inputs
  run_all.sh             Run all four datasets sequentially
  score.py               Recompute metrics using saved predictions
src/
  HyseRAG.py             Indexing, query insertion and ranking
  dsi.py                 Hierarchy encoder and training objective
  lorentz.py             Lorentz layers, attention and pooling
  config.py              Dataset presets and model parameters
  embedding_store.py     MPNet embedding cache
  ner.py                 Named entity extraction
  qa.py, prompts.json    Query expansion, reader and judge
  evaluate.py, utils.py  Metrics and data utilities
requirements.txt
run.py
```

Each invocation trains a new index. Corpus embeddings and entity data are
cached in `.cache/<dataset_name>/`; clear that cache if local model weights
are replaced in place. Outputs are written under
`results/<dataset_name>/<timestamp>_HyseRAG/`. Change locations with
`--data_dir`, `--cache_dir` and `--output_dir`.

All runs save `log.txt`, `run_config.json` and `index.pt` (model weights,
assignments and prototypes). Retrieval saves `retrieval_predictions.json`,
`predictions.json` and `evaluation_results.json`. Full runs also save
`answers.json` before judging. Recompute metrics without API calls using:

```bash
python scripts/score.py path/to/run/predictions.json
```

## Acknowledgments

The hierarchy builds on LSENet and uses Geoopt for Lorentz geometry.
The data come from PopQA, HotpotQA, 2WikiMultiHopQA and MuSiQue. Their
respective terms and attribution requirements apply to the processed data.
