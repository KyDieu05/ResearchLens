# ResearchLens Implementation Status

Last updated: 2026-12-12

## Repository Audit
- **Initial state**: Only `ĐỒ ÁN MÔN IR.md` (source of truth) and `IMPLEMENTATION_PLAN.md` existed; no code or git repo.
- **Environment**: macOS (`macOS-26.7.3-arm64-arm-64bit`, 10 logical CPUs, 32 GB RAM), Python 3.11.15 managed via `uv` in `.venv`.
- **Dataset access verified**:
  - `princeton-nlp/LitSearch` pinned at commit `9573fb284a1026c998df47024b888a163f0f0e25`.
  - Cranfield loaded via `ir_datasets==0.6.3` (`ir_datasets.load("cranfield")`).

## Milestone Tracker
- [x] **Step 0 — Repository Scaffolding & Environment** (`8039e74`)
- [x] **Milestone 1 — Data Ingestion & Preprocessing (T1/T2)** (`269b062`)
  - Cranfield: `1,400` docs, `225` queries, `1,837` qrels (`-1`: 225, `1`: 128, `2`: 387, `3`: 734, `4`: 363), 0 exclusions, 0 discrepancies.
  - LitSearch: `64,183` docs, `597` queries, `639` relevant pairs (`1`: 639), 0 exclusions, 0 discrepancies.
- [x] **Milestone 2 — Indexing & Boolean/Phrase Retrieval (II/PII)** (`540b6aa`, optimized v2.0 `6ba34f6`)
- [x] **Milestone 3 — Ranking Engine (TF-IDF & BM25)** (`145c94e`, sparse CSC `6ba34f6`)
- [x] **Milestone 4 — End-to-End Integration** (`145c94e`)
- [x] **Milestone 5 — Evaluation Engine** (`50f03d2`, `ir-measures` + `pandas` `6ba34f6`)
- [x] **Milestones 6–8 — Full 16 Experiments, Baselines, Charts & Error Analysis** (`artifacts/main_run/` và `artifacts/issue1_run/` preserved; latest `artifacts/issue1_review_run/`):
  - All 16 configurations (`cranfield:E1..E8`, `litsearch:E1..E8`) completed with `status=completed`, `0` failed runs, and `0.0` score/ID difference between II and PII.
  - Practical recommendation: `E4` (`T2 / II / bm25`) for keyword search (`MAP@100=0.301329` Cranfield, `0.387936` LitSearch); `E8` (`T2 / PII / bm25`) when phrase search is needed.
- [x] **Milestone 9 — Streamlit Demo** (`d2e150a`)
- [x] **Issue #1 & MR !1 Review — Package-First Simplification & Compliance Audit** (`feature/issue-1-package-first-simplification`):
  - Replaced chunked SHA-256 with `hashlib.file_digest`; lifted shared index logic into `BaseIndex` (`indexing/base.py`); adopted `sklearn.feature_extraction.text.TfidfTransformer` (both `fit_transform` and query `transform`) + shared `build_tf_csc` (`retrieval/_ranking.py`); unified shifted-position set intersection in `BooleanRetriever`; consolidated T1/T2 doc loop in `TermSelector`.
  - Consolidated `evaluation/` single-query metrics and `Evaluator` onto `ir-measures` (exponential `nDCG@10` via `(2^rel - 1)` qrels), keeping variable-length `precision_recall_f1`. Added `support_mismatch_cases` (both directions) and `overall_pass_rate` alongside `accuracy_on_supported` in `evaluate_phrase_queries`.
  - Switched BM25 CSC construction to bounded `chunk_cols=4096` in-place scaling and verified isolated-process `ru_maxrss`; pinned exact environment in `requirements-lock.txt`.
  - Re-ran full 16 benchmarks (`artifacts/issue1_review_run/`), re-verified all 16 saved rankings against `Evaluator` (`round(6)` exact parity with `issue1_run` & `main_run`), and updated `docs/` & `notebooks/`.
  - `.venv/bin/pytest -v`: `22 passed in 0.85s` (no skipped/relaxed assertions).

## Artifact Paths
- Latest run: `artifacts/issue1_review_run/` (`manifest.json`, `dataset_stats.json`, `vocabulary_stats.csv`, `index_metrics.csv`, `summary.csv`, `baseline_summary.csv`, `per_query_metrics.csv`, `phrase_evaluation.json`, `best_configs.json`, `error_analysis.md`, `figures/*.png`)
- Preserved baseline & pre-review runs: `artifacts/main_run/`, `artifacts/issue1_run/`
- Local-only (gitignored): `data/processed/`, `data/evaluation/`, `indexes/`, `artifacts/*/rankings/`

## Remaining Gaps / Deferred Scope
- **Final presentation slides & course report formatting**: Lecturer's exact 5 slide section titles were not specified in `ĐỒ ÁN MÔN IR.md` (deferred to user).
- **Optional expansions**: `RAG / QASPER`, `Truth Reader / SciFact`, and `arXiv API` crawling remain out of scope.

## Blockers
- None.
