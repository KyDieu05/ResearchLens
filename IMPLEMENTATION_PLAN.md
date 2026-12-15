# ResearchLens --- Implementation Plan for Coding Agent

## 1. Mission and scope

Implement the mandatory Information Retrieval system described in `ĐỒ ÁN MÔN IR.md`. Work in the existing repository. Deliver a reproducible scientific-paper search engine, controlled experiments, error analysis, and Streamlit demo. This is not an LLM chatbot implementation.

Mandatory: Cranfield and LitSearch; T1/T2 term selection; Inverted Index (II) and Positional Inverted Index (PII); Boolean baseline, TF-IDF cosine and BM25; evaluation, 16 experiment runs, demo, documentation and tests. Defer RAG/QASPER, Truth Reader/SciFact, arXiv crawling, vector databases and deployment. FastAPI is optional and must not block delivery.

## 2. Agent operating rules

-   [ ] Inspect repository tree, README, dependencies, git status, existing tests and implementation. Produce a gap analysis mapping existing code to this plan before editing.
-   [ ] Preserve working code and user changes. Do not reset, force push, delete existing directories or merge automatically. Use small reviewable commits; follow repository conventions.
-   [ ] Execute milestones in dependency order; independent work may run in parallel after interfaces are agreed. Run tests at each gate. Update `docs/implementation_status.md` with completed work, commands, evidence, remaining work and blockers.
-   [ ] Do not fabricate datasets, results, citations or successful test runs. If external data cannot be fetched, report the blocker; synthetic fixtures are for tests only.
-   [ ] Keep raw data, generated indexes, caches and large benchmark outputs out of Git. Never delete raw data or user files during cleanup. Reuse compatible indexes across rankers; invalidate cache on corpus/config changes.
-   [ ] Implement core IR algorithms explicitly rather than delegating the entire retrieval engine to a search library. Libraries for loading, stemming, numerical operations and independent metric verification are acceptable.

## 3. Target architecture

Adapt the existing layout rather than replacing it. Suggested modules:

  ----------------------------------------------------------------------------------------------------------------------
  Module                              Responsibility
  ----------------------------------- ----------------------------------------------------------------------------------
  ingestion/                          schema, dataset_loader, data_validator

  preprocessing/                      tokenizer, stopwords, stemmer, term_selector

  indexing/                           inverted_index, positional_index, index_manager

  retrieval/                          boolean_retriever, tfidf_retriever, bm25_retriever, query_processor

  evaluation/                         precision_recall, map, ranking_metrics, index_metrics, evaluator, error_analysis

  scripts/                            download_datasets, build_index, run_experiments, generate_report

  configs/                            settings.yaml, experiments.yaml

  frontend/                           Streamlit demo

  tests/, docs/, notebooks/           tests, methodology, analysis
  ----------------------------------------------------------------------------------------------------------------------

Use a shared index interface exposing postings, TF, DF, document lengths, corpus size and average document length. PII additionally exposes positions. Both rankers must consume either index without duplicating ranking logic. Separate ingestion, preprocessing, indexing, ranking and evaluation so each can be tested and timed independently.

## 4. Decisions to record before implementation

The source leaves the following parameters open. The values below are proposed defaults, not lecturer requirements. Record actual choices and justification in `docs/methodology.md` and config; preserve existing equivalent conventions if justified. Do not tune on the final evaluation queries.

-   Python version and dependency lock: follow repository; otherwise Python 3.11+ with pinned dependencies.
-   Text fields: title + abstract/body as available; use the same fields for all configurations; prevent phrase matches crossing field boundaries.
-   T1: lowercase, tokenize, English stopword removal, Porter stemming. Freeze tokenizer and stopword list/version.
-   T2: T1 followed by corpus-level DF filtering. Initial defaults min_df=2, max_df_ratio=0.95 (inclusive bounds). Compute DF on corpus only, not queries or qrels. Log thresholds and actual removed terms. Use the same vocabulary for query processing.
-   TF-IDF: raw TF times smoothed IDF `ln((N+1)/(df+1))+1`, cosine similarity with full document and query norms. Explain the choice; handle zero vectors.
-   BM25: k1=1.2, b=0.75; positive IDF `ln(1+(N-df+0.5)/(df+0.5))`; document length measured after selected preprocessing. Document query-term repetition policy (default unique terms for BM25). Handle empty corpus and zero average length.
-   Relevance: inspect actual qrels semantics first; proposed binary threshold relevance \> 0 only if supported by dataset encoding. Preserve graded labels for nDCG; document treatment of unjudged documents and queries without positives.
-   Phrase semantics: retain original token offsets before stopword/DF removal; do not renumber surviving tokens. For exact normalized phrase matching including filtered words, verify candidate text against original normalized token sequence, or explicitly report unsupported cases. Do not claim exact phrase matching from compressed positions. II cannot independently verify adjacency; any text-scan fallback must be separately labeled and measured.
-   Ranking: deterministic score descending, then doc_id ascending; return at most 100 positive-score results; no duplicate IDs.

## 5. Milestone 1 --- Data ingestion and preprocessing (source day 1)

-   [ ] Identify and pin authoritative dataset IDs, configurations, revisions and licenses; download Cranfield and LitSearch through reproducible scripts. Do not assume dataset counts are correct until inspected.
-   [ ] Normalize to documents `{doc_id,title,text}`, queries `{query_id,text}`, qrels `{query_id,doc_id,relevance}`. Preserve IDs as strings and retain source metadata as needed.
-   [ ] Validate unique IDs, missing/empty fields, encoding, duplicate qrels, orphan references, relevance values and split alignment. Report exclusions and reasons; do not silently remove judgments.
-   [ ] Verify expected source counts: Cranfield 1,400 docs / 225 queries / 1,837 judgments; LitSearch 64,183 papers / 597 queries / 639 relevant pairs (MTEB configuration). Investigate and document differences rather than forcing counts.
-   [ ] Save normalized documents/queries as JSONL and qrels as TSV (or existing equivalent); create corpus manifest with revision, counts and checksum.
-   [ ] Implement T1 and T2, query preprocessing and vocabulary statistics: TF, DF, vocabulary size, removed terms, reduction ratio and processing time.
-   [ ] Produce real corpus document/query examples before and after T1/T2, including DF and reason for each removed term. For tokens removed before vocabulary construction, report DF from an explicitly defined pre-filter token space or mark unavailable with explanation.
-   [ ] Tests: loader schema, duplicate IDs, orphan qrels, malformed input, deterministic tokenization, stemming, DF boundaries, unknown terms, empty text/query, position preservation.

Gate: both datasets load through the same interface; validation and preprocessing reports exist; tests pass. Record actual counts and unresolved data issues.

## 6. Milestone 2 --- Indexing and Boolean retrieval (day 2)

-   [ ] Implement II: term -\> postings(doc_id, TF); PII: term -\> postings(doc_id, TF, original positions). Store DF, document lengths, corpus size and average length.
-   [ ] Build and persist indexes for each dataset × term strategy × index type (8 indexes). Include schema/config version and corpus fingerprint. Test save/load round trips.
-   [ ] Implement Boolean AND/OR with documented query syntax, precedence and deterministic results. Keep Boolean baseline separate from scored ranking; document any ordering/cutoff used for evaluation.
-   [ ] Implement PII phrase query via position intersection and documented handling of filtered tokens; II must report unsupported phrase verification or separately labeled fallback.
-   [ ] Measure index build time, serialized bytes, memory and query latency; compare II and PII using the same serialization and measurement method.
-   [ ] Construct phrase fixtures with known positive/negative matches, repeated terms, stopword gaps, reversed order, field boundaries and missing terms. Add a real LitSearch abstract example showing term positions and II/PII behavior.

Gate: both indexes work and expose equivalent TF/DF/length statistics for the same corpus and strategy; Boolean and phrase tests pass; index comparison report exists.

## 7. Milestone 3 --- Ranking (day 3)

-   [ ] Implement TF-IDF document/query weights and cosine similarity using shared postings. Precompute full document norms; do not normalize only over matching terms.
-   [ ] Implement BM25 with configurable k1/b and correct TF saturation, length normalization and IDF. Document exact formulas and rationale for both models.
-   [ ] Expose common search interface accepting dataset, term strategy, index type, ranker, query and top_k. Return doc_id, score and metadata; optionally provide per-term score contributions.
-   [ ] Test manually calculable corpora for TF-IDF and BM25, tie-breaking, repeated query terms, OOV terms, empty queries, zero norms, length normalization and top_k.
-   [ ] Verify identical ordinary keyword ranking for II/PII when statistics and ranker are identical (within numerical tolerance). Do not add phrase boosts to only one index in the main experiment.

Gate: both rankers run against both index types and both term strategies; hand-calculated tests pass.

## 8. Milestone 4 --- Integration (day 4)

-   [ ] Wire configuration-driven pipeline and CLI scripts; run smoke queries on both real corpora across all eight configurations.
-   [ ] Validate ID mapping to qrels, ranking order, score validity and deterministic results. Add end-to-end integration tests.
-   [ ] Separate index build/load from query execution; avoid rebuilding per query. Use bounded memory where practical and log resource usage.
-   [ ] Freeze a reproducible code revision and config before full experiments; record environment, dataset revisions and commands.

Gate: all 8 configurations run on both datasets without manual code changes.

## 9. Milestone 5 --- Evaluation engine (day 5)

For each query return at most 100 nonzero (under proposed rankers, positive) scores. Use all judged relevant documents as recall/AP denominator, not only retrieved documents.

-   [ ] Implement Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2PR/(P+R); empty result gives zero. Macro-average per query; do not compute F1 from averaged P/R.
-   [ ] AP@100 = sum of P@k × binary relevance(k) over returned ranks up to 100 / total relevant documents. MAP@100 = mean AP@100 over evaluation queries. Label cutoff and denominator convention explicitly.
-   [ ] Implement MRR, nDCG@10 (graded gain `2^rel-1`, after validating label semantics), P@10 (denominator 10), R@10. Label MRR cutoff if computed on top 100. Define zero-denominator handling and query inclusion consistently.
-   [ ] Test hand-computed rankings, no hits, empty results, duplicate IDs, ties, fewer than 10 results, multiple relevant docs and graded labels. Independently cross-check compatible metrics against a reference implementation; explain convention differences.
-   [ ] Measure vocabulary reduction, preprocessing/build time, index bytes, peak process RSS, query latency (mean, median, p95), phrase-query accuracy separately from retrieval metrics. Record machine/OS/Python, timing boundaries, warmup, repetitions and cache state. Proposed default: one warmup and three measured passes for latency; separate timing from report generation.

Gate: evaluator tests pass and metric definitions are documented.

## 10. Milestones 6--7 --- Full experiments (days 6--7)

  ID   Term   Index   Ranker
  ---- ------ ------- --------
  E1   T1     II      TF-IDF
  E2   T1     II      BM25
  E3   T2     II      TF-IDF
  E4   T2     II      BM25
  E5   T1     PII     TF-IDF
  E6   T1     PII     BM25
  E7   T2     PII     TF-IDF
  E8   T2     PII     BM25

-   [ ] Run E1--E8 on all Cranfield queries, then E1--E8 on all LitSearch queries. Expected 16 experiment runs and 6,576 ranked query executions before repetitions/baselines if counts match source.
-   [ ] Evaluate Boolean baseline separately using a documented deterministic query interpretation and ordering. Do not mix it into E1--E8.
-   [ ] Hold corpus, text fields, qrels, query set, cutoff and metric rules constant within each dataset. Only vary the intended factors. Run phrase functionality benchmark separately.
-   [ ] Persist per-query ranked IDs/scores, metrics, aggregate results, index/resource measurements, configuration, run ID and manifest. Make runs resumable and prevent stale result mixing. Failed runs must be marked failed, not represented as zero-quality runs.
-   [ ] Export summary CSV/JSON and charts for MAP@100, P/R/F1, MRR, nDCG@10, P@10, R@10, vocabulary, index size/build time/RSS and latency. Report baseline separately.
-   [ ] Compare paired configurations to isolate T1/T2, TF-IDF/BM25 and II/PII effects. Explain identical II/PII ranking when applicable. Select best per dataset by MAP@100 (proposed primary criterion), with nDCG@10 then latency as tie-breakers; report tradeoffs rather than claiming a universal winner. Any cross-dataset default selection must state its rule. Selection on these benchmark queries is descriptive, not independent validation.

Gate: all 16 configurations have complete real results, expected query coverage and reproducible manifests, or explicitly documented blockers. No invented numbers.

## 11. Milestone 8 --- Error analysis (day 8)

-   [ ] Select 3--5 good and 3--5 bad real queries using a documented criterion; cover both corpora where feasible. Include query text, relevant IDs, retrieved IDs, ranks, scores and metrics.
-   [ ] Analyze term filtering, vocabulary mismatch, stemming, TF/IDF, BM25 length effects and missing relevant documents. Show actual term statistics and score contributions for high/low-ranked documents.
-   [ ] Include real before/after T1/T2 examples and real phrase query from LitSearch. Explain II vs PII limitations and costs.
-   [ ] Answer the five research questions from the source: T2 vs T1 MAP, BM25 vs TF-IDF across corpora, PII ranking vs phrase capability, accuracy/latency tradeoff, Cranfield vs LitSearch differences. Distinguish observations from hypotheses; acknowledge incomplete qrels.

Gate: `docs/experiments.md` and error-analysis artifacts cite actual run IDs and real examples.

## 12. Milestone 9 --- Streamlit demo (day 9)

-   [ ] Build UI with dataset, T1/T2, II/PII and TF-IDF/BM25 selectors; default to selected best configuration, retain all selectors for comparison as required by source.
-   [ ] Query input, top 10 results with title, abstract/text and score; show active configuration and measured query time. Handle empty input, no matches, unavailable indexes and loading errors.
-   [ ] Support Boolean and phrase demonstration where practical; label unsupported II phrase behavior. Cache index loading; never run full benchmark on UI interaction.
-   [ ] Use direct Python calls unless existing FastAPI is already useful. Smoke-test both corpora and configurations.

Gate: documented command launches usable local demo with real search results.

## 13. Milestones 10--11 --- Documentation and release (days 10--11)

-   [ ] README: setup, dependencies, data download, index build, tests, benchmark, report generation and demo commands. Verify commands from a clean environment where possible.
-   [ ] `docs/architecture.md`: pipeline, interfaces, index structures and design decisions. `docs/methodology.md`: formulas, preprocessing, parameters, qrels rules and metric conventions. `docs/experiments.md`: real tables, charts, analysis and limitations. `docs/references.md`: verified dataset/algorithm references, no invented citations.
-   [ ] Prepare report and slide-ready content with real examples and figures. Source mentions five lecturer sections but does not enumerate their exact titles; flag this for human confirmation rather than inventing requirements.
-   [ ] Run full test suite and final pipeline checks; verify saved metrics against evaluator, demo launch and artifact completeness. Prepare reproducible release instructions and presentation Q&A about formulas, datasets, indexes and errors.
-   [ ] If full rerun is resource-prohibitive, report precisely what was rerun versus verified from saved artifacts. Do not mark unexecuted work complete.

## 14. Required output contract

Suggested paths (adapt to existing repository):

``` text
artifacts/<run_id>/
  manifest.json
  dataset_stats.json
  vocabulary_stats.csv
  index_metrics.csv
  rankings/<dataset>/<experiment>.jsonl
  per_query_metrics.csv
  summary.csv
  baseline_summary.csv
  phrase_evaluation.json
  figures/
  error_analysis.md
```

Each result must identify dataset/revision, experiment, configuration, code revision and run status. Keep large outputs local or in approved artifact storage; commit small summaries and reproducibility scripts as appropriate.

## 15. Definition of done

-   [ ] Existing repository assessed; no unrelated destructive changes.
-   [ ] Both real datasets validated; T1/T2 and II/PII implemented and tested.
-   [ ] Boolean, phrase, TF-IDF and BM25 behavior verified.
-   [ ] All 16 main runs completed with per-query and aggregate metrics; separate baseline and phrase evaluation available.
-   [ ] Performance measurements and controlled comparisons documented.
-   [ ] Real error analysis, best-configuration selection and working Streamlit demo delivered.
-   [ ] Tests, reproducibility instructions, methodology, report and slide-ready content complete.
-   [ ] Final agent report lists changed files, commits, test commands/results, benchmark paths, actual results, deviations from source, decisions, limitations and outstanding blockers.

Start now with repository audit and Milestone 1. Continue through mandatory milestones when gates pass; do not stop at merely proposing code. If blocked, complete independent work and report the precise blocker. Optional RAG/Truth Reader require separate approval after mandatory scope is complete.
