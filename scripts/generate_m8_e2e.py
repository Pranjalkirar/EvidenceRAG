#!/usr/bin/env python
"""Fill in end-to-end generation for an already-completed retrieval-mode
M8 run, WITHOUT re-running retrieval or reranking.

Mirrors `scripts/generate_answers_m7.py`'s established pattern exactly,
adapted to M8's `comparison.*` schema (two implementations instead of
one `system` dimension, plus per-stage latency).

Deliberately does NOT construct: QwenEmbedder, CrossEncoderReranker,
CustomPipeline, LangChainPipeline, DenseRetriever, BM25Retriever. The
ONLY model this script ever loads onto GPU is HFGenerator -- so it can
never collide with the embedder for GPU memory, regardless of corpus
size. `top5_chunk_ids` / `candidate20_chunk_ids` / `retrieval_latency_s`
/ `rerank_latency_s` / recall / evidence_f1 are all read straight from
the source run's `results.jsonl` and carried over unchanged (retrieval
is deterministic and unaffected by this script), so the Custom-vs-
LangChain comparison stays exactly as valid as the source run was --
only `answer`, `answer_f1`, `answer_type`, and `generation_latency_s`
are freshly produced here.

Usage:
    python scripts/generate_m8_e2e.py \
        --split validation \
        --source-run-id <your-completed-retrieval-mode-run-id> \
        --run-id validation-e2e-full-m8-final \
        --max-new-tokens 64
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from evidencerag.chunking.evidence_map import EvidenceChunkMapping
from evidencerag.chunking.serialize import load_chunks, load_evidence_mappings
from evidencerag.comparison.io import append_record, load_completed_keys, load_results, save_metadata, save_summary
from evidencerag.comparison.runner import summarize_comparison_records
from evidencerag.comparison.schema import ComparisonRecord, ComparisonRunMetadata
from evidencerag.config import PATHS
from evidencerag.evaluation import answer_metrics
from evidencerag.evaluation.gold import build_gold
from evidencerag.generation.generate import generate_answer
from evidencerag.ingestion.serialize import load_papers
from evidencerag.retrieval.schema import RetrievalResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument(
        "--source-run-id",
        required=True,
        help="Already-completed retrieval-mode M8 run (under experiments/m8/<id>/results.jsonl) to reuse.",
    )
    parser.add_argument("--run-id", required=True, help="Output run-id. Reuse to resume after an interruption.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    papers_path = PATHS.processed_data_dir / f"{args.split}.jsonl"
    chunks_path = PATHS.processed_data_dir / "chunks" / f"{args.split}.jsonl"
    mapping_path = PATHS.processed_data_dir / "chunks" / f"{args.split}_evidence_map.jsonl"
    source_dir = PATHS.experiments_dir / "m8" / args.source_run_id
    source_results_path = source_dir / "results.jsonl"

    if not source_results_path.exists():
        print(f"{source_results_path} not found -- run evaluate_m8.py --mode retrieval first.")
        return 1

    # Retrieval config didn't change (we're not re-running retrieval) --
    # read it from the source run's own metadata.json rather than
    # fabricating placeholder values, per the project's "no invented
    # stats" convention (see generate_answers_m7.py).
    source_metadata = json.loads((source_dir / "metadata.json").read_text(encoding="utf-8"))

    papers = list(load_papers(papers_path))
    chunks = list(load_chunks(chunks_path))
    chunk_text_by_id = {chunk.chunk_id: chunk.text for chunk in chunks}
    paper_by_id = {paper.paper_id: paper for paper in papers}

    mappings = list(load_evidence_mappings(mapping_path))
    mappings_by_paper: dict[str, list[EvidenceChunkMapping]] = {}
    for mapping in mappings:
        mappings_by_paper.setdefault(mapping.paper_id, []).append(mapping)
    gold_by_paper = {
        paper.paper_id: build_gold(paper, mappings_by_paper.get(paper.paper_id, ())) for paper in papers
    }

    # One retrieval-mode record per (paper_id, question_index, implementation)
    # -- exactly the top5/candidate20 chunk IDs + retrieval/rerank latency
    # generation needs. No re-retrieval, no re-reranking.
    source_records = {
        (r.paper_id, r.question_index, r.implementation): r
        for r in load_results(source_results_path)
        if r.paper_id in paper_by_id
    }
    print(f"Loaded {len(source_records)} retrieval-mode records for {len(papers)} papers.")

    output_dir = (args.output_dir or (PATHS.experiments_dir / "m8")) / args.run_id
    results_path = output_dir / "results.jsonl"
    skip_keys = load_completed_keys(results_path)
    if skip_keys:
        print(f"Resuming: {len(skip_keys)} record(s) already done, skipping them.")

    pending = [key for key in source_records if key not in skip_keys]
    print(f"{len(pending)} record(s) to generate.")
    if not pending:
        return 0

    # Only import/load the generator once we know there's real work to
    # do -- and this is the ONLY model this script ever puts on GPU.
    from evidencerag.generation.generator import HFGenerator

    generator = HFGenerator()

    save_metadata(
        output_dir,
        ComparisonRunMetadata(
            run_id=args.run_id,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            git_commit=None,
            split=args.split,
            mode="end_to_end",
            implementations=tuple(sorted({key[2] for key in pending})),
            retrieval_top_k=source_metadata["retrieval_top_k"],
            retrieval_candidate_depth=source_metadata["retrieval_candidate_depth"],
            rrf_k=source_metadata["rrf_k"],
            bm25_k1=source_metadata["bm25_k1"],
            bm25_b=source_metadata["bm25_b"],
            embedding_model=source_metadata["embedding_model"],
            reranker_model=source_metadata["reranker_model"],
            generator_model=generator.model_name,
            random_seed=source_metadata["random_seed"],
            max_questions=None,
            max_new_tokens=args.max_new_tokens,
            langchain_available=source_metadata["langchain_available"],
        ),
    )

    t_start = time.time()
    n_done = 0

    for key in pending:
        paper_id, q_idx, implementation = key
        record = source_records[key]
        gold = gold_by_paper[paper_id][q_idx]

        top5_results = [
            RetrievalResult(chunk_id=chunk_id, score=0.0, rank=rank, retriever=implementation)
            for rank, chunk_id in enumerate(record.retrieved_chunk_ids, start=1)
        ]

        generation_start = time.perf_counter()
        result = generate_answer(
            gold.question_text, top5_results, chunk_text_by_id, generator, max_new_tokens=args.max_new_tokens
        )
        generation_latency = time.perf_counter() - generation_start

        answer_f1, answer_type = answer_metrics.answer_f1_and_type(result.answer, gold.answer_references)

        new_record = ComparisonRecord(
            question_id=record.question_id,
            question_index=record.question_index,
            paper_id=record.paper_id,
            split=record.split,
            implementation=record.implementation,
            question_text=record.question_text,
            retrieved_chunk_ids=record.retrieved_chunk_ids,
            candidate_chunk_ids_at_20=record.candidate_chunk_ids_at_20,
            gold_chunk_references=record.gold_chunk_references,
            recall_at_5=record.recall_at_5,
            recall_at_20=record.recall_at_20,
            reciprocal_rank_at_5=record.reciprocal_rank_at_5,
            evidence_f1=record.evidence_f1,
            answer=result.answer,
            answer_f1=answer_f1,
            answer_type=answer_type,
            retrieval_latency_s=record.retrieval_latency_s,
            rerank_latency_s=record.rerank_latency_s,
            generation_latency_s=generation_latency,
            total_latency_s=record.retrieval_latency_s + record.rerank_latency_s + generation_latency,
        )
        append_record(output_dir, new_record)
        n_done += 1

        elapsed = time.time() - t_start
        rate = elapsed / n_done if n_done else 0
        eta_min = rate * (len(pending) - n_done) / 60
        print(
            f"[{n_done}/{len(pending)}] elapsed={elapsed/60:.1f}m rate={rate:.1f}s/record eta={eta_min:.1f}m",
            file=sys.stderr,
        )

    all_records = list(load_results(results_path))
    summary = summarize_comparison_records(all_records, "end_to_end")
    save_summary(output_dir, summary)

    print(f"\nDone. {len(all_records)} total records in {output_dir}")
    for impl_summary in summary.implementations:
        print(
            f"  {impl_summary.implementation:10s} n={impl_summary.n_questions:4d} "
            f"recall@5={impl_summary.recall_at_5:.3f} answer_f1={impl_summary.answer_f1:.3f} "
            f"generation={impl_summary.mean_generation_latency_s*1000:.1f}ms "
            f"total={impl_summary.mean_total_latency_s*1000:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
