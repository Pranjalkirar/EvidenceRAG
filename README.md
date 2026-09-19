# EvidenceRAG

An evaluation-driven Retrieval-Augmented Generation (RAG) system over ML/AI
research papers, built to rigorously compare retrieval strategies — and,
in its final milestone, to compare a hand-built implementation against an
equivalent framework (LangChain) implementation — rather than to ship a
chatbot.

## Overview

EvidenceRAG evaluates and compares multiple retrieval approaches on the
same dataset, questions, models, and metrics, so the comparisons are fair:

1. **BM25** sparse retrieval
2. **Dense retrieval** using neural embeddings + FAISS
3. **Hybrid retrieval** — BM25 + dense retrieval combined with Reciprocal
   Rank Fusion (RRF)
4. **Hybrid + cross-encoder reranking**
5. A **custom implementation** compared against an equivalent
   **LangChain-based** implementation

All eight planned milestones are now complete, end to end, on the full
QASPER validation split (281 papers, 1005 questions).

## Motivation

Most public RAG projects are demos: a single retrieval method wired to a
single LLM, with no systematic comparison of *why* one retrieval strategy
outperforms another. EvidenceRAG is built as a portfolio-quality
DS/ML project that instead treats retrieval as the object of study —
sparse vs. dense vs. hybrid vs. reranked, and a hand-written implementation
vs. a framework (LangChain) implementation — under identical experimental
conditions.

The retrieval mechanisms are kept understandable and inspectable by
design. LangChain is used later purely as a comparison point, not to
hide how the custom retrieval methods work.

## Architecture

```
Raw QASPER papers
      │
      ▼
  Ingestion  ──►  Chunking
                       │
                       ▼
        ┌──────────────┴──────────────┐
        ▼                             ▼
   BM25 retrieval              Dense retrieval (FAISS)
        └──────────────┬──────────────┘
                        ▼
              Hybrid retrieval (RRF)
                        │
                        ▼
            Cross-encoder reranking
                        │
                        ▼
                  Answer generation
                        │
                        ▼
                    Evaluation
                        │
                        ▼
     Custom implementation  vs  LangChain implementation
```

Each stage corresponds to a subpackage under `src/evidencerag/`
(`ingestion`, `chunking`, `retrieval`, `reranking`, `generation`,
`evaluation`), plus `comparison` and `langchain_impl` for the M8 custom-vs-
LangChain benchmark.

## Experiments

- BM25 vs. dense vs. hybrid vs. hybrid+rerank, on identical questions,
  identical chunks, identical models (**M7**)
- Custom implementation vs. LangChain implementation, same retrieval/
  reranking/generation settings, same underlying models (**M8**)

**Dataset:** [QASPER](https://allenai.org/data/qasper) — chosen because it
provides research papers, questions, answers, and supporting evidence,
which suits evaluating retrieval against known evidence spans.

**Models:**
- `Qwen/Qwen3-Embedding-0.6B` — embeddings for dense retrieval
- `cross-encoder/ms-marco-MiniLM-L-6-v2` — cross-encoder reranking
- `Qwen/Qwen3-4B-Instruct-2507` — answer generation

## Technology Stack

Python · PyTorch · Hugging Face Transformers · Sentence Transformers ·
rank-bm25 · FAISS · LangChain (optional) · Docker · Git/GitHub

## Hardware / Compute Setup

- **Local development:** Windows 11, AMD Ryzen 5 5600H, 8 GB RAM, no
  local NVIDIA/CUDA GPU. Local development is kept lightweight — most
  code, tests, and unit-level validation run here against fake/mock
  models so no model download or GPU-bound work is required.
- **GPU-heavy experiments** (corpus embedding, reranking at scale, and
  all Qwen3-4B generation runs) run on Kaggle, 2 × Tesla T4.

## Project Status

All eight milestones are complete.

| Milestone | Status |
|---|---|
| M1 — Project foundation | ✅ |
| M2 — QASPER ingestion & normalization | ✅ |
| M3 — Deterministic chunking | ✅ |
| M4 — BM25 + dense + hybrid (RRF) retrieval | ✅ |
| M5 — Cross-encoder reranking | ✅ |
| M6 — Answer generation (Qwen3-4B) | ✅ |
| M7 — Evaluation harness, full validation benchmark | ✅ |
| M8 — Custom vs. LangChain comparison, full validation benchmark | ✅ |

---

## M1 — Project Foundation

Established a clean, modular `src/`-layout Python package before any RAG
functionality existed, so later milestones had a stable place to land:

- `src/evidencerag/` package with placeholder subpackages only (no
  pretending future components already existed)
- `pyproject.toml` packaging, centralized path/settings config
  (`evidencerag.config`) using a `ProjectPaths` dataclass with
  project-root-relative paths and environment-variable overrides —
  importing the config never touches the filesystem; directory creation
  is explicit via `ensure_data_dirs()`
- Kept intentionally lightweight: no `torch`/`transformers`/`faiss`/
  `langchain` yet, only `python-dotenv` + `pytest`
- Basic CPU-only Dockerfile (GPU/CUDA deliberately deferred to Kaggle)
- Initial README and test setup (3 passed)

## M2 — QASPER Ingestion & Normalization

Converts raw QASPER into a clean internal representation later milestones
depend on.

- Loads `allenai/qasper` via Hugging Face `datasets` for all 3 splits,
  cached under `data/raw/`
- Typed internal model: `Paper → Question → Answer → EvidenceSpan`, so
  downstream code never touches QASPER's raw nested JSON
- **Evidence provenance is the key design decision here:** every evidence
  string is individually resolved back to `(section_index,
  paragraph_index)` via normalized text matching. If it can't be
  confidently resolved, it's marked `resolved = False` rather than
  guessing — later milestones need to know *exactly* which chunk holds
  the gold evidence for evaluation to be meaningful.
- `evidence[i]` is never assumed to correspond to `highlighted_evidence[i]`
  positionally — both are preserved separately, since QASPER doesn't
  guarantee that correspondence
- Structural validation (required fields, parallel-array lengths,
  duplicate IDs, split integrity) and lossless JSONL round-trip
  serialization, one paper per line
- Dataset statistics (papers, questions, answers, evidence
  resolved/unresolved, etc.) computed from real loaded data
- 31 tests passed against synthetic fixtures; validated against real
  QASPER (15 papers / 63 questions / 313 evidence annotations across all
  3 splits, ~96.8% evidence resolution, no validation issues)

```bash
python scripts/ingest_qasper.py                            # all splits
python scripts/ingest_qasper.py --splits train              # one split
python scripts/ingest_qasper.py --max-papers-per-split 5    # smoke test
```

## M3 — Deterministic Chunking

Converts M2 papers into retrieval-ready chunks while preserving
section/paragraph provenance, so retrieval results can always be traced
back to the original paper.

- **Policy:** target ~300 tokens per chunk (flexible, not a ceiling),
  64-token overlap, no hard maximum, complete paragraphs preferred over
  arbitrary cuts, chunks never cross section boundaries
- Paragraphs over 600 tokens (`OVERSIZED_PARAGRAPH_TOKENS`, a documented
  interpretation of the brief's "substantially larger") are split on
  sentence boundaries instead of being kept whole
- The abstract is chunked too — treated as one paragraph-equivalent unit
  under the same target/overlap policy, using `section_index=None`,
  `section_title="Abstract"`, `paragraph_indices=()` rather than
  inventing a fake section index
- Chunk IDs are deterministic (`{split}:{paper_id}:s{section:03d}:c{idx:04d}`,
  or `...:abs:c{idx:04d}` for abstract chunks) — same input always
  produces the same IDs, which matters for reproducible experiments
- `evidence_map.py` maps resolved QASPER evidence to the chunk(s)
  containing it, never guessing: unresolved or invalid evidence maps to
  nothing, and abstract chunks (`paragraph_indices=()`) can never receive
  a paragraph-based evidence mapping by construction
- 46/46 M3 tests passed; full suite 77/77 (68 existing M1/M2 tests
  unmodified + 9 new)

```bash
python scripts/chunk_qasper.py --splits validation
```

## M4 — Retrieval (BM25 + Dense + Hybrid/RRF)

Implements BM25, dense, and hybrid retrieval over the M3 chunk corpus —
all sharing one canonical, fingerprinted corpus so BM25 and dense results
can never silently come from different underlying chunk sets.

- **Canonical corpus** (`retrieval/corpus.py`): M3 chunks sorted
  deterministically by `chunk_id`, with a corpus fingerprint. Building a
  `HybridRetriever` from a BM25 index and a dense index whose fingerprints
  don't match raises `ValueError` — this caught real bugs during
  development.
- **BM25** (`rank-bm25`'s `BM25Okapi`, not hand-rolled): lowercase +
  alphanumeric tokenization, no stemming, `k1=1.5`, `b=0.75`
- **Dense**: `Qwen/Qwen3-Embedding-0.6B` via `sentence-transformers`,
  behind an `Embedder` protocol (so tests use a deterministic
  `FakeEmbedder` instead of loading a real model). Query vs. document
  text use Qwen3's asymmetric encoding (separate query prompt).
  Embeddings are L2-normalized and indexed in FAISS `IndexFlatIP` (exact
  brute-force inner product), so inner product ≡ cosine similarity —
  chosen deliberately over an approximate index for a transparent
  baseline. FAISS integer positions are mapped back to real `chunk_id`s
  before any result leaves the retriever.
- **Hybrid**: BM25 and dense each contribute `candidate_depth=20`
  candidates, fused by Reciprocal Rank Fusion (`rrf_k=60`) rather than
  summing incompatible score scales:
  `RRF(d) = Σ 1 / (rrf_k + rank_i(d))` over each retriever `i` that
  returned `d`
- Both indexes are built once from the corpus and persisted (not rebuilt
  per question); persistence also stores embedding model / dimension /
  corpus fingerprint so a loaded index can be validated against the
  current corpus
- Retrieval never uses the question's paper ID or gold evidence to narrow
  the search — it always searches the full canonical corpus, to keep the
  retrieval problem realistic and prevent evaluation leakage
- 143 passed / 0 failed locally against real Qwen3 (unit tests use
  `FakeEmbedder`; a separate integration test validates the real model)

```bash
python scripts/retrieve_smoke_test.py
```

## M5 — Cross-Encoder Reranking

Adds a second-stage reranker on top of M4's `candidate_depth=20` hybrid
candidates, to improve precision on top of RRF's recall-oriented fusion.

- **Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`, chosen over an
  earlier Qwen3-Reranker placeholder for being lightweight, established,
  and easy to integrate via `sentence-transformers`
- Unlike embedding retrieval (query and document encoded separately, then
  compared), a cross-encoder scores `[question, chunk]` jointly — richer
  interaction, higher cost, which is exactly why it only ever runs on
  M4's already-narrowed 20 candidates, never the full corpus
- `Reranker` protocol → `CrossEncoderReranker`, mirroring M4's `Embedder`
  abstraction; lazy-loaded so importing the module doesn't pull in the
  model
- `RerankingRetriever` composes on top of `HybridRetriever` without
  modifying M4 at all — `chunk_id` identity is preserved exactly through
  reranking; only ordering and score change
- Gold QASPER evidence is never used at retrieval or reranking time —
  reserved entirely for M7 evaluation, to avoid contaminating the
  experiment
- 172 passed / 0 failed locally against the real cross-encoder (fake
  rerankers used for ordinary unit tests)

## M6 — Generation

Adds the answer-generation stage on top of M5's reranked evidence.

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` via Hugging Face Transformers
  — instruction-tuned, practical on a single Kaggle GPU, and keeps the
  project's model family consistent rather than mixing in another
  provider
- `Generator` protocol → `HFGenerator`, following the same
  abstraction pattern as `Embedder`/`Reranker` (a `FakeGenerator` is used
  for ordinary tests; a separate integration test exercises the real
  model)
- `HFGenerator` lazily imports `transformers`, so importing the
  generation module doesn't load PyTorch or the model
- `prompt.py::build_prompt()` is a pure function separated from model
  inference and pipeline logic; the prompt is explicitly grounded —
  question **+** retrieved evidence chunks (labeled by `chunk_id`) in,
  answer out, never question-only
- `GenerationResult` carries `evidence_chunk_ids` alongside the answer, so
  the chunk-ID identity established in M3 survives all the way through
  generation — critical for M7's evidence-grounded evaluation
- 217 passed / 2 skipped (expected real-model integration skips) locally,
  full M1–M6 suite together

## M7 — Evaluation

Turns the pipeline into an evaluation-driven experiment: does hybrid
retrieval actually improve recall, does reranking actually improve
ordering, does better retrieval actually produce better answers — measured,
not assumed. M7 evaluates M1–M6 without changing them.

### Methodology

- **Gold labels** (`gold.py`) are built entirely by reusing M2's
  `Paper`/`Question`/`Answer` and M3's `EvidenceChunkMapping` — no new
  evidence-resolution logic. A question's gold chunk set is the union of
  mapped chunk IDs across its evidence. A question with no resolved
  evidence gets `recall/MRR = None` and is **excluded** from the average,
  rather than silently scored as an artificial 0.0.
- **Recall@5 / Recall@20** — of the gold evidence chunks, how many appear
  in the top 5 (what generation actually sees) / top 20 (the larger
  candidate pool before reranking)
- **MRR@5** — how early the first relevant chunk appears in the final
  top-5 ranking
- **Evidence F1** — retrieved chunks are mapped back to their original
  `(section_index, paragraph_indices)` via M3 provenance and compared
  against QASPER's annotated evidence paragraphs (precision/recall/F1;
  max F1 across multiple valid references; empty-prediction +
  empty-gold → F1 = 1.0)
- **Answer F1** — QASPER/SQuAD-style normalization (lowercase, strip
  punctuation, drop articles, normalize whitespace) then token-level F1
  against reference answers, max F1 across multiple references. Answer
  type (extractive / abstractive / boolean / unanswerable) is retained
  per record.
- **Four systems**, all under identical `top_k=5`, `candidate_depth=20`,
  `rrf_k=60`, `bm25_k1=1.5`, `bm25_b=0.75`: **BM25**, **Dense**,
  **Hybrid** (BM25+Dense+RRF), **Hybrid+Reranker**
- **Construction detail worth knowing cold:** Hybrid Recall@20 ≡
  Hybrid+Reranker Recall@20, always — reranking only reorders the
  existing 20 candidates, it never discovers new ones. Reranking's real
  effect shows up in Recall@5, MRR@5, and Evidence F1 instead.
- One `EvalRecord` per `(question, system)`, written to
  `experiments/m7/<run_id>/{results.jsonl,metadata.json,summary.json}`;
  generation reuses the already-computed top-5 retrieval results rather
  than re-retrieving
- 279 passed / 2 skipped / 0 failed after M7 (62 new M7 tests)

```bash
python scripts/evaluate_m7.py --split validation --mode retrieval
python scripts/evaluate_m7.py --split test --mode end-to-end
```

### Results — full validation split (1005 questions, 888 with resolvable gold evidence)

| System | Recall@5 | Recall@20 | MRR@5 | Evidence F1 | Answer F1 |
|---|---|---|---|---|---|
| BM25 | 0.1732 | 0.2989 | 0.1253 | 0.2268 | 0.1063 |
| Dense | 0.1756 | 0.3205 | 0.1465 | 0.2350 | 0.1086 |
| Hybrid (RRF) | 0.1952 | 0.3539 | 0.1555 | 0.2257 | 0.1120 |
| Hybrid + Reranker | 0.2278 | 0.3539 | 0.1843 | 0.2418 | 0.1181 |

*(`experiments/m7/validation-e2e-full/` → mirrored at
`reference_results/m7_validation/`, run-id `validation-e2e-full`,
4020 records = 1005 questions × 4 systems, `mode="end_to_end_generation_reuse"`
— generation reused the already-completed retrieval pass rather than
re-driving retrieval, exactly as M8 later does for the same reason:
avoiding GPU contention between the embedder and the 4B generator.)*

**Interpretation:** each stage earns its place. Dense edges out BM25
slightly on every metric; Hybrid's fusion pushes Recall@20 and MRR@5
further; the cross-encoder reranker then delivers the largest single jump
— Recall@5 goes from 0.1952 (Hybrid alone) to 0.2278, exactly as expected
since reranking only reorders the same 20 candidates rather than
discovering new evidence (which is why Recall@20 is identical between the
two). Answer F1 rises in step with retrieval quality at every stage,
0.1063 → 0.1086 → 0.1120 → 0.1181 — evidence that better retrieval here
does translate into better generated answers, not just better-looking
retrieval metrics in isolation.

## M8 — Custom EvidenceRAG vs. LangChain Comparison

By M7 the custom pipeline worked and was measured. M8 asks a different,
engineering-facing question: **can the same RAG behavior be reproduced
using LangChain's abstractions, and what's actually gained or lost by
doing so?** The goal was never "replace EvidenceRAG with LangChain" — it
was to turn "I built a RAG pipeline from scratch" into a measured
statement about what a framework buys you.

### Fair-comparison design

The central constraint, and the one that makes the result mean anything:
**both sides use the same data, same chunks, same questions, and the same
underlying models.**

```
                SAME DATA / CHUNKS / QUESTIONS
                            │
                ┌───────────┴───────────┐
                ▼                       ▼
             CUSTOM                LANGCHAIN
                │                       │
           Hybrid (RRF)            Hybrid (RRF)
                │                       │
         Cross-encoder            Cross-encoder
          (same model)             (same model)
                │                       │
           Qwen3-4B                 Qwen3-4B
          (same model)             (same model)
```

The embedding model, reranker, and generator are each loaded **once** and
wrapped for both sides — `EvidenceRAGEmbeddings`, a reranking adapter, and
`EvidenceRAGLLM` wrap the *same* model objects the custom pipeline uses,
rather than loading a second copy for LangChain. So when results differ
(or don't), the difference is attributable to orchestration, not to a
second, separately-chosen model. The LangChain side (`documents.py`,
`embeddings.py`, `llm.py`, `pipeline.py`, `prompt.py`, `reranking.py`,
`retrievers.py`) uses LangChain's own `BM25Retriever` + FAISS +
`EnsembleRetriever` for retrieval composition — algorithmically
equivalent to the custom RRF hybrid, not byte-for-byte identical code,
since that's genuinely a different implementation of the same idea.
LangChain is an **optional** dependency (`requirements-langchain.txt` /
the `langchain` extra) — `pip install -e .` alone still supports the
full M1–M7 project unmodified.

The comparison reuses M7's evaluation machinery directly (`gold.py`,
`retrieval_metrics`, `evidence_metrics`, `answer_metrics`) rather than a
second scoring implementation, so Custom and LangChain are scored by
exactly the same code.

### Setup

| Setting | Value |
|---|---|
| Split | validation (281 papers, 1005 questions, 8302 chunks) |
| `retrieval_top_k` | 5 |
| `retrieval_candidate_depth` | 20 |
| RRF `k` | 60 |
| BM25 `k1` / `b` | 1.5 / 0.75 |
| Embedding model | `Qwen/Qwen3-Embedding-0.6B` |
| Reranker model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generator model | `Qwen/Qwen3-4B-Instruct-2507` |
| `max_new_tokens` | 64 |
| Random seed | 42 |
| Hardware | Kaggle, 2 × Tesla T4 |

### Results — full validation split (1005 questions, 888 with resolvable gold evidence)

| Metric | Custom | LangChain |
|---|---|---|
| Recall@5 | 0.2278 | 0.2278 |
| Recall@20 | 0.3539 | 0.3528 |
| MRR@5 | 0.1843 | 0.1844 |
| Evidence F1 | 0.2418 | 0.2426 |
| Answer F1 | 0.1167 | 0.1181 |
| Retrieval latency | 98.7 ms | 88.3 ms |
| Rerank latency | 105.1 ms | 105.3 ms |
| Generation latency | 11.083 s | 11.078 s |
| Total latency | 11.286 s | 11.271 s |

*(`reference_results/m8_validation/end_to_end/`, run-id
`validation-e2e-full-m8-final`, 2010 records = 1005 questions × 2
implementations. Retrieval/evidence metrics and retrieval/rerank latency
are identical to `reference_results/m8_validation/retrieval/`
(run-id `validation-retrieval-full-m8`) by construction — the end-to-end
run reused that already-completed retrieval pass and only added
generation, via `scripts/generate_m8_e2e.py`, rather than re-driving
retrieval through the embedder a second time. This was a deliberate
architectural choice, not a shortcut: loading the embedder and the 4B
generator onto the same GPU simultaneously during corpus-scale embedding
is what caused an earlier full end-to-end attempt to hit a CUDA OOM before
a single record was produced. Splitting retrieval and generation into two
GPU-isolated passes — reusing the first pass's results for the second —
resolved it without touching any retrieval/reranking settings or
retrieving anything twice.)*

### Complexity comparison

| | Custom | LangChain |
|---|---|---|
| Relevant LOC | 819 | 616 |
| Files | 12 | 8 |
| Components | 16 | 7 |
| Additional dependencies | 0 | langchain-core, langchain, langchain-community |

*(Custom LOC/files/components count only the orchestration modules — BM25
index, FAISS/dense index, RRF fusion, `rerank()`, prompt builder,
`generate_answer()`, `CustomPipeline` — excluding the three model-wrapper
files shared with, and not duplicated by, the LangChain side. LangChain's
count covers the entire `evidencerag.langchain_impl` package, all of it
integration code on top of those same shared model wrappers.)*

### Interpretation

Retrieval quality, evidence quality, and generated-answer quality are
essentially identical between the two implementations — Recall@5 is
identical to four decimal places, Answer F1 differs by 0.0014, and total
per-record latency differs by 15 ms out of 11.3 seconds. Generation
dominates total latency by a wide margin (~11.08 s generation vs. ~0.2 s
retrieval+reranking combined per record) — on this hardware and model,
the bottleneck is Qwen3-4B inference, not the retrieval architecture on
either side.

The measurable difference is engineering, not RAG quality: the custom
implementation is ~33% more LOC and roughly twice the component count,
in exchange for zero added dependencies and full control over every
stage; the LangChain implementation trades that ownership for less
orchestration code, at the cost of three additional framework
dependencies and less direct control over internals. Neither is "better"
in the abstract — this shows what happened for *this* pipeline, this
configuration, and this benchmark, reusing the same underlying models on
both sides so the framework itself is the only thing being measured.

---

## Project Layout

```
EvidenceRAG/
├── data/
│   ├── raw/                     # (gitignored) raw QASPER cache
│   └── processed/                # (gitignored) processed papers/chunks
├── experiments/                  # (gitignored) per-run outputs (m7/, m8/)
├── reference_results/            # committed, final benchmark outputs
│   ├── m7_validation/
│   └── m8_validation/
│       ├── retrieval/
│       └── end_to_end/
├── scripts/
│   ├── ingest_qasper.py
│   ├── chunk_qasper.py
│   ├── retrieve_smoke_test.py
│   ├── evaluate_m7.py
│   ├── generate_answers_m7.py
│   ├── evaluate_m8.py
│   └── generate_m8_e2e.py
├── src/evidencerag/
│   ├── config.py
│   ├── ingestion/
│   ├── chunking/
│   ├── retrieval/
│   ├── reranking/
│   ├── generation/
│   ├── evaluation/
│   ├── comparison/               # M8 custom-vs-LangChain orchestration
│   └── langchain_impl/           # M8 LangChain adapters/pipeline
└── tests/
```

## Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pip install -e .
pytest
```

For the LangChain comparison (M8):

```bash
pip install -r requirements-langchain.txt
```

GPU-bound stages (corpus embedding at scale, reranking at scale, and all
Qwen3-4B generation) are run on Kaggle (2 × Tesla T4), not locally — see
`scripts/evaluate_m7.py`, `scripts/evaluate_m8.py`, and
`scripts/generate_m8_e2e.py`.
