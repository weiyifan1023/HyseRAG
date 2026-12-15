"""Run the HyseRAG main experiment on one benchmark."""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
import logging
import os
from pathlib import Path

from src.config import HyseRAGConfig, PRESETS
from src.utils import attach_queries, load_data, read_json, seed_everything, write_json

ROOT = Path(__file__).resolve().parent


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_name", choices=PRESETS, default="hotpotqa")
    parser.add_argument("--embedding_model", default=HyseRAGConfig.embedding_model)
    parser.add_argument("--spacy_model", default=HyseRAGConfig.spacy_model)
    parser.add_argument("--llm_model", default=HyseRAGConfig.llm_model)
    parser.add_argument("--max_workers", type=positive, default=HyseRAGConfig.max_workers)
    parser.add_argument("--batch_size", type=positive, default=HyseRAGConfig.batch_size)
    parser.add_argument("--epochs", "--asil_epochs", type=positive, default=HyseRAGConfig.epochs)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--stage", choices=("index", "retrieve", "full"), default="full")
    parser.add_argument("--limit", type=positive, help="Evaluate the first N questions on the full corpus")
    parser.add_argument("--data_dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--cache_dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "results")
    return parser.parse_args()


def main():
    args = arguments()
    cfg = HyseRAGConfig(dataset_name=args.dataset_name, embedding_model=args.embedding_model,
                       spacy_model=args.spacy_model, llm_model=args.llm_model,
                       max_workers=args.max_workers, batch_size=args.batch_size, epochs=args.epochs)
    data_dir = args.data_dir / cfg.dataset_name
    questions, passages = load_data(data_dir)
    queries_path = data_dir / "self_queries.json"
    needs_queries = args.stage != "index" and not queries_path.is_file()
    if (args.stage == "full" or needs_queries) and not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY for QA or self-query generation. With bundled data, "
                         "--stage retrieve requires no API key.")
    if args.stage != "index" and not needs_queries:
        attach_queries(questions, read_json(queries_path))
    questions = questions[:args.limit]

    import torch
    from sentence_transformers import SentenceTransformer
    from src.HyseRAG import HyseRAG
    from src.evaluate import evaluate
    from src.ner import SpacyNER
    from src.qa import LanguageModel

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    run_dir = args.output_dir / cfg.dataset_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f_HyseRAG")
    run_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "log.txt")],
                        force=True)
    logging.info("Output: %s", run_dir)
    seed_everything(cfg.seed)
    write_json(run_dir / "run_config.json", dict(**asdict(cfg), **asdict(cfg.preset),
               device=str(device), stage=args.stage, chunks=len(passages), questions=len(questions)))
    encoder = SentenceTransformer(cfg.embedding_model, device=str(device))
    ner = SpacyNER(cfg.spacy_model, device)
    rag = HyseRAG(cfg, encoder, ner, device, args.cache_dir / cfg.dataset_name)
    rag.index(passages)
    torch.save({"model": rag.model.state_dict(), "assignments": rag.assignments,
                "prototypes": torch.from_numpy(rag.prototypes)}, run_dir / "index.pt")
    if args.stage == "index":
        return

    llm = LanguageModel(cfg.llm_model, cfg.max_workers) if needs_queries or args.stage == "full" else None
    if needs_queries:
        queries = llm.parallel(llm.self_query, questions, "Self-query")
        write_json(run_dir / "self_queries.json", queries)
        attach_queries(questions, queries)
    rows = rag.retrieve(questions)
    write_json(run_dir / "retrieval_predictions.json", rows)
    if args.stage == "full":
        rows = llm.parallel(llm.answer, rows, "Reading")
        write_json(run_dir / "answers.json", rows)
        for row, label in zip(rows, llm.parallel(llm.judge, rows, "Evaluation"), strict=True):
            row["llm_accuracy"] = label
    metrics = evaluate(rows, read_json(data_dir / "gold_groups.json"))
    write_json(run_dir / "predictions.json", rows)
    write_json(run_dir / "evaluation_results.json", metrics)
    logging.info("Results: %s", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
