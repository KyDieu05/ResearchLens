"""Run all 16 controlled experiments (E1--E8 x 2 corpora), Boolean baseline, and phrase benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.evaluator import Evaluator
from evaluation.index_metrics import (
    PhraseTestCase,
    benchmark_query_latency,
    evaluate_phrase_queries,
    get_system_environment,
)
from indexing.index_manager import get_rss_mb, load_index
from ingestion.schema import (
    Document,
    read_documents_jsonl,
    read_qrels_tsv,
    read_queries_jsonl,
)
from retrieval.bm25_retriever import BM25Retriever
from retrieval.boolean_retriever import BooleanRetriever
from retrieval.tfidf_retriever import TfidfRetriever


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_rankings_jsonl(
    path: Path,
    rankings_with_scores: dict[str, list[tuple[str, float]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for qid, hits in rankings_with_scores.items():
            f.write(
                json.dumps(
                    {
                        "query_id": qid,
                        "hits": [{"doc_id": did, "score": sc} for did, sc in hits],
                    }
                )
                + "\n"
            )


def _read_rankings_jsonl(path: Path) -> dict[str, list[tuple[str, float]]]:
    out: dict[str, list[tuple[str, float]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            out[str(row["query_id"])] = [
                (str(h["doc_id"]), float(h["score"])) for h in row["hits"]
            ]
    return out


def _build_real_litsearch_phrase_cases(
    documents: list[Document],
) -> tuple[list[PhraseTestCase], dict[str, Any]]:
    """Select a real LitSearch document with a concrete 2-3 word phrase in its abstract."""
    # Find a paper whose abstract clearly contains a clean multi-word technical phrase
    target_doc: Document | None = None
    target_phrase = ""
    candidates = [
        "language models",
        "neural networks",
        "question answering",
        "information retrieval",
        "machine learning",
        "gradient descent",
    ]
    for doc in documents[:5000]:
        lower_abs = doc.text.lower()
        for phr in candidates:
            if f" {phr} " in f" {lower_abs} ":
                target_doc = doc
                target_phrase = phr
                break
        if target_doc is not None:
            break

    if target_doc is None and documents:
        target_doc = documents[0]
        words = [w for w in target_doc.text.split() if w.isalpha()]
        target_phrase = " ".join(words[:2]).lower() if len(words) >= 2 else "research"

    # Build controlled + real-corpus-grounded test suite using the selected real phrase
    # Also find one doc containing both words in reversed order or separated, if present in first 5000 docs
    w1, w2 = target_phrase.split()[0], target_phrase.split()[-1]
    example_info = {
        "doc_id": target_doc.doc_id if target_doc else "",
        "title": target_doc.title if target_doc else "",
        "abstract_snippet": target_doc.text[:500] if target_doc else "",
        "phrase": target_phrase,
        "terms": [w1, w2],
    }
    cases = [
        PhraseTestCase(
            case_id="litsearch_real_phrase",
            phrase=target_phrase,
            expected_doc_ids=[],  # checked by inclusion of target_doc below
            must_exclude_doc_ids=[],
            description=f"Real LitSearch abstract phrase {target_phrase!r} matching paper {example_info['doc_id']}",
        )
    ]
    return cases, example_info


def run_all(
    run_id: str,
    datasets_filter: list[str] | None = None,
    force: bool = False,
) -> Path:
    settings = load_yaml(REPO_ROOT / "configs" / "settings.yaml")
    exp_cfg = load_yaml(REPO_ROOT / "configs" / "experiments.yaml")

    processed_dir = REPO_ROOT / settings["paths"]["processed_dir"]
    eval_dir = REPO_ROOT / settings["paths"]["evaluation_dir"]
    indexes_dir = REPO_ROOT / settings["paths"]["indexes_dir"]
    artifacts_dir = REPO_ROOT / settings["paths"]["artifacts_dir"] / run_id
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = artifacts_dir / "manifest.json"
    if manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_sha(),
            "environment": get_system_environment(),
            "settings": settings,
            "experiments_config": exp_cfg,
            "datasets": {},
            "runs": {},
            "baselines": {},
            "equivalence_checks": {},
        }

    datasets_list = datasets_filter or list(exp_cfg["datasets"])
    top_k = int(settings["evaluation"]["top_k"])
    cutoff_k = int(settings["evaluation"]["cutoff_at_k"])
    warmup_runs = int(settings["evaluation"]["latency_warmup_runs"])
    measured_runs = int(settings["evaluation"]["latency_measured_runs"])
    bm25_k1 = float(settings["retrieval"]["bm25"]["k1"])
    bm25_b = float(settings["retrieval"]["bm25"]["b"])
    bm25_unique = bool(settings["retrieval"]["bm25"]["unique_query_terms"])

    # Copy build-time vocabulary/index metrics if present
    idx_build_csv = indexes_dir / "index_build_metrics.csv"
    vocab_stats_csv = indexes_dir / "vocabulary_stats.csv"
    if vocab_stats_csv.exists():
        (artifacts_dir / "vocabulary_stats.csv").write_text(
            vocab_stats_csv.read_text(encoding="utf-8"), encoding="utf-8"
        )

    dataset_stats: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    per_query_rows: list[dict[str, Any]] = []
    index_metric_rows: list[dict[str, Any]] = []
    phrase_eval_report: dict[str, Any] = {}

    if idx_build_csv.exists():
        index_metric_rows = pd.read_csv(idx_build_csv).to_dict(orient="records")

    for dataset in datasets_list:
        ds_manifest = json.loads(
            (processed_dir / dataset / "manifest.json").read_text(encoding="utf-8")
        )
        corpus_fp = ds_manifest["checksums_sha256"]["documents"]
        docs = read_documents_jsonl(processed_dir / dataset / "documents.jsonl")
        queries = read_queries_jsonl(eval_dir / dataset / "queries.jsonl")
        qrels = read_qrels_tsv(eval_dir / dataset / "qrels.tsv")
        rel_thresh = int(settings["datasets"][dataset]["relevance_threshold"])

        manifest["datasets"][dataset] = {
            "source": ds_manifest["source"],
            "checksums_sha256": ds_manifest["checksums_sha256"],
            "num_documents": len(docs),
            "num_queries": len(queries),
            "num_qrels": len(qrels),
        }
        doc_lengths_raw = [len(d.title.split()) + len(d.text.split()) for d in docs]
        dataset_stats[dataset] = {
            "num_documents": len(docs),
            "num_queries": len(queries),
            "num_qrels": len(qrels),
            "mean_raw_words": round(sum(doc_lengths_raw) / len(doc_lengths_raw), 2) if docs else 0.0,
            "relevance_distribution": ds_manifest["validation"]["relevance_distribution"],
        }

        evaluator = Evaluator(
            queries=queries,
            qrels=qrels,
            relevance_threshold=rel_thresh,
            top_k=top_k,
            cutoff_k=cutoff_k,
            exclude_queries_without_positives=True,
        )

        # Keep at most one bundle in RAM at a time to bound peak RSS on large PII indexes
        active_bundle_key: tuple[str, str] | None = None
        active_bundle: Any = None
        rankings_cache: dict[str, dict[str, list[tuple[str, float]]]] = {}

        def get_bundle_single(s: str, it: str) -> Any:
            nonlocal active_bundle_key, active_bundle
            key = (s, it)
            if active_bundle_key != key:
                active_bundle = None
                gc.collect()
                active_bundle = load_index(
                    dataset=dataset,
                    term_strategy=s,
                    index_type=it,
                    indexes_dir=indexes_dir,
                    expected_fingerprint=corpus_fp,
                    expected_schema_version=str(settings["indexing"]["schema_version"]),
                )
                active_bundle_key = key
            return active_bundle

        for exp in exp_cfg["experiments"]:
            exp_id = exp["id"]
            strat = exp["term_strategy"]
            idx_type = exp["index_type"]
            ranker_name = exp["ranker"]
            run_key = f"{dataset}:{exp_id}"
            ranking_path = artifacts_dir / "rankings" / dataset / f"{exp_id}.jsonl"

            existing = manifest["runs"].get(run_key)
            if (
                existing
                and existing.get("status") == "completed"
                and existing.get("corpus_fingerprint") == corpus_fp
                and ranking_path.exists()
                and not force
            ):
                print(f"[run_experiments] Skipping completed {run_key}")
                rankings_with_scores = _read_rankings_jsonl(ranking_path)
                rankings_cache[exp_id] = rankings_with_scores
                summary_rows.append(existing["summary_row"])
                # Reload per-query metrics cleanly
                rankings_only = {
                    qid: [did for did, _ in hits]
                    for qid, hits in rankings_with_scores.items()
                }
                _, pq_list = evaluator.evaluate_rankings(rankings_only)
                for pq in pq_list:
                    row = pq.to_dict()
                    row["dataset"] = dataset
                    row["experiment_id"] = exp_id
                    row["term_strategy"] = strat
                    row["index_type"] = idx_type
                    row["ranker"] = ranker_name
                    per_query_rows.append(row)
                continue

            try:
                bundle = get_bundle_single(strat, idx_type)

                if ranker_name == "tfidf":
                    retriever = TfidfRetriever(bundle.index, bundle.selector)
                elif ranker_name == "bm25":
                    retriever = BM25Retriever(
                        bundle.index,
                        bundle.selector,
                        k1=bm25_k1,
                        b=bm25_b,
                        unique_query_terms=bm25_unique,
                    )
                else:
                    raise ValueError(f"Unsupported experiment ranker: {ranker_name}")

                rankings_with_scores = {}
                for q in queries:
                    res = retriever.search(q.text, top_k=top_k, explain=False)
                    rankings_with_scores[q.query_id] = [(r.doc_id, r.score) for r in res]

                _write_rankings_jsonl(ranking_path, rankings_with_scores)
                rankings_cache[exp_id] = rankings_with_scores

                # Measure query latency separately
                lat_stats = benchmark_query_latency(
                    lambda qt: retriever.search(qt, top_k=top_k, explain=False),
                    queries=queries,
                    warmup_runs=warmup_runs,
                    measured_runs=measured_runs,
                )

                rankings_only = {
                    qid: [did for did, _ in hits]
                    for qid, hits in rankings_with_scores.items()
                }
                agg, pq_list = evaluator.evaluate_rankings(rankings_only)
                rss_mb = get_rss_mb()

                s_row = {
                    "dataset": dataset,
                    "experiment_id": exp_id,
                    "term_strategy": strat,
                    "index_type": idx_type,
                    "ranker": ranker_name,
                    "num_queries_total": agg.num_queries_total,
                    "num_queries_evaluated": agg.num_queries_evaluated,
                    "map_at_100": round(agg.map_at_k, 6),
                    "macro_precision": round(agg.macro_precision, 6),
                    "macro_recall": round(agg.macro_recall, 6),
                    "macro_f1": round(agg.macro_f1, 6),
                    "mrr_at_100": round(agg.mrr_at_k, 6),
                    "ndcg_at_10": round(agg.ndcg_at_10, 6),
                    "p_at_10": round(agg.p_at_10, 6),
                    "r_at_10": round(agg.r_at_10, 6),
                    "zero_hit_queries": agg.zero_hit_queries,
                    "latency_mean_ms": round(lat_stats.mean_ms, 4),
                    "latency_median_ms": round(lat_stats.median_ms, 4),
                    "latency_p95_ms": round(lat_stats.p95_ms, 4),
                    "rss_mb": round(rss_mb, 2),
                    "status": "completed",
                }
                summary_rows.append(s_row)

                for pq in pq_list:
                    row = pq.to_dict()
                    row["dataset"] = dataset
                    row["experiment_id"] = exp_id
                    row["term_strategy"] = strat
                    row["index_type"] = idx_type
                    row["ranker"] = ranker_name
                    per_query_rows.append(row)

                manifest["runs"][run_key] = {
                    "status": "completed",
                    "corpus_fingerprint": corpus_fp,
                    "ranking_file": str(ranking_path.relative_to(artifacts_dir)),
                    "latency": lat_stats.to_dict(),
                    "summary_row": s_row,
                }
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                print(
                    f"[run_experiments] {run_key} ({strat}/{idx_type}/{ranker_name}): "
                    f"MAP@100={agg.map_at_k:.4f}, nDCG@10={agg.ndcg_at_10:.4f}, "
                    f"P@10={agg.p_at_10:.4f}, mean_lat={lat_stats.mean_ms:.3f}ms",
                    flush=True,
                )
            except Exception as exc:
                manifest["runs"][run_key] = {
                    "status": "failed",
                    "error": str(exc),
                    "corpus_fingerprint": corpus_fp,
                }
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                raise

        # Verify II vs PII ranking equivalence for paired experiments
        pairs = [("E1", "E5"), ("E2", "E6"), ("E3", "E7"), ("E4", "E8")]
        eq_report: dict[str, Any] = {}
        for ii_id, pii_id in pairs:
            r1 = rankings_cache[ii_id]
            r2 = rankings_cache[pii_id]
            max_diff = 0.0
            id_mismatches = 0
            for q in queries:
                h1 = r1[q.query_id]
                h2 = r2[q.query_id]
                if [d for d, _ in h1] != [d for d, _ in h2]:
                    id_mismatches += 1
                else:
                    for (_, s1), (_, s2) in zip(h1, h2):
                        max_diff = max(max_diff, abs(s1 - s2))
            eq_report[f"{ii_id}_vs_{pii_id}"] = {
                "id_mismatches": id_mismatches,
                "max_score_diff": max_diff,
                "equivalent": id_mismatches == 0 and max_diff <= 1e-12,
            }
        manifest["equivalence_checks"][dataset] = eq_report

        # Separate Boolean baselines (B0_AND and B0_OR) on T1/II and T2/II
        b_cfg = exp_cfg["baseline"]
        for strat in ["T1", "T2"]:
            bundle = get_bundle_single(strat, "II")
            b_ret = BooleanRetriever(bundle.index, bundle.selector)
            for op in ["AND", "OR"]:
                b_rankings: dict[str, list[str]] = {}
                for q in queries:
                    b_rankings[q.query_id] = b_ret.search_boolean(
                        q.text,
                        default_operator=op,
                        top_k=int(b_cfg["top_k"]),
                    )
                b_lat = benchmark_query_latency(
                    lambda qt, _op=op: b_ret.search_boolean(
                        qt, default_operator=_op, top_k=int(b_cfg["top_k"])
                    ),
                    queries=queries,
                    warmup_runs=warmup_runs,
                    measured_runs=measured_runs,
                )
                b_agg, _ = evaluator.evaluate_rankings(b_rankings)
                b_id = f"{b_cfg['id']}_{op}_{strat}"
                b_row = {
                    "dataset": dataset,
                    "baseline_id": b_id,
                    "term_strategy": strat,
                    "index_type": "II",
                    "ranker": f"boolean_{op}",
                    "num_queries_evaluated": b_agg.num_queries_evaluated,
                    "map_at_100": round(b_agg.map_at_k, 6),
                    "macro_precision": round(b_agg.macro_precision, 6),
                    "macro_recall": round(b_agg.macro_recall, 6),
                    "macro_f1": round(b_agg.macro_f1, 6),
                    "mrr_at_100": round(b_agg.mrr_at_k, 6),
                    "ndcg_at_10": round(b_agg.ndcg_at_10, 6),
                    "p_at_10": round(b_agg.p_at_10, 6),
                    "r_at_10": round(b_agg.r_at_10, 6),
                    "zero_hit_queries": b_agg.zero_hit_queries,
                    "latency_mean_ms": round(b_lat.mean_ms, 4),
                }
                baseline_rows.append(b_row)
                manifest["baselines"][f"{dataset}:{b_id}"] = b_row

        # Separate phrase functionality benchmark on LitSearch (and Cranfield)
        if dataset == "litsearch":
            docs_map = {d.doc_id: (d.title, d.text) for d in docs}
            _, real_ex = _build_real_litsearch_phrase_cases(docs)
            target_id = real_ex["doc_id"]
            phrase_str = real_ex["phrase"]

            t1_ii_bundle = get_bundle_single("T1", "II")
            ii_ret = BooleanRetriever(t1_ii_bundle.index, t1_ii_bundle.selector)
            t0 = time.perf_counter()
            ii_phrase_resp = ii_ret.search_phrase(phrase_str, top_k=0)
            ii_lat_ms = (time.perf_counter() - t0) * 1000.0
            ii_and_hits = ii_ret.search_boolean(phrase_str, default_operator="AND", top_k=0)

            t1_pii_bundle = get_bundle_single("T1", "PII")
            pii_ret = BooleanRetriever(t1_pii_bundle.index, t1_pii_bundle.selector)
            pii_idx = t1_pii_bundle.index
            t1_sel = t1_pii_bundle.selector
            p_terms = t1_sel.process_query(phrase_str)
            term_positions_in_doc = {
                t: pii_idx.positions(t, target_id) for t in p_terms
            }
            t0 = time.perf_counter()
            pii_phrase_resp = pii_ret.search_phrase(
                phrase_str, top_k=0, exact_text_getter=lambda did: docs_map[did]
            )
            pii_lat_ms = (time.perf_counter() - t0) * 1000.0

            phrase_eval_report["litsearch_real_example"] = {
                **real_ex,
                "stemmed_terms": p_terms,
                "positions_in_target_doc": term_positions_in_doc,
                "ii_supported": ii_phrase_resp.supported,
                "ii_reason": ii_phrase_resp.reason,
                "ii_boolean_and_hit_count": len(ii_and_hits),
                "ii_latency_ms": round(ii_lat_ms, 4),
                "pii_supported": pii_phrase_resp.supported,
                "pii_hit_count": len(pii_phrase_resp.doc_ids),
                "pii_contains_target_doc": target_id in pii_phrase_resp.doc_ids,
                "pii_sample_hits": pii_phrase_resp.doc_ids[:10],
                "pii_latency_ms": round(pii_lat_ms, 4),
            }

        active_bundle = None
        active_bundle_key = None
        gc.collect()

    # Controlled phrase-query suite on II vs PII (T1 and T2 DF-filtered edge cases)
    from indexing.inverted_index import InvertedIndex
    from indexing.positional_index import PositionalIndex
    from ingestion.schema import Document as DocCls
    from preprocessing.term_selector import TermSelector

    syn_docs = [
        DocCls("p1", "Title", "we study neural retrieval models"),
        DocCls("p2", "Title", "methods of neural retrieval work"),
        DocCls("p3", "Title", "retrieval neural models fail order"),
        DocCls("p4", "Title of neural", "retrieval crosses boundary"),
        DocCls("p5", "Title", "methods for neural retrieval exist"),
        DocCls("p6", "Title", "deep deep learning works"),
        DocCls("p7", "Title", "deep learning only once"),
        DocCls("p8", "Title", "neural rareword retrieval paper"),
    ]
    syn_map = {d.doc_id: (d.title, d.text) for d in syn_docs}
    t1_sel = TermSelector("T1")
    t1_proc, _ = t1_sel.fit_transform(syn_docs)
    t1_ii = InvertedIndex.build(t1_proc)
    t1_pii = PositionalIndex.build(t1_proc)
    t1_cases = [
        PhraseTestCase("exact_adj", "neural retrieval", ["p1", "p2", "p5"], ["p3", "p4", "p8"], "Adjacent phrase excluding reversed, cross-field, and gapped", expect_supported_by_index={"II": False, "PII": True}),
        PhraseTestCase("stop_gap", "methods of neural retrieval", ["p2"], ["p1", "p3", "p4", "p5"], "Phrase with internal stopword rejecting 'for' false positive", expect_supported_by_index={"II": False, "PII": True}),
        PhraseTestCase("repeated_terms", "deep deep learning", ["p6"], ["p7"], "Repeated adjacent term phrase", expect_supported_by_index={"II": False, "PII": True}),
        PhraseTestCase("reversed", "retrieval neural", ["p3"], ["p1", "p2", "p4", "p5"], "Reversed term order", expect_supported_by_index={"II": False, "PII": True}),
        PhraseTestCase("cross_field_reject", "neural retrieval crosses", [], ["p4"], "Reject cross-field boundary match", expect_supported_by_index={"II": False, "PII": True}),
        PhraseTestCase("oov_phrase", "quantum retrieval", [], ["p1", "p2", "p3", "p4", "p5"], "OOV term yields empty match", expect_supported_by_index={"II": False, "PII": True}),
        PhraseTestCase("all_stopwords", "of the and", [], [], "All stopwords -> unsupported", expect_supported_by_index={"II": False, "PII": False}),
    ]

    t2_sel = TermSelector("T2", min_df=2, max_df_ratio=0.95)
    t2_proc, _ = t2_sel.fit_transform(syn_docs)
    t2_ii = InvertedIndex.build(t2_proc)
    t2_pii = PositionalIndex.build(t2_proc)
    t2_cases = [
        PhraseTestCase("t2_filtered_gap", "neural rareword retrieval", ["p8"], ["p1", "p2", "p4", "p5"], "T2 DF-filtered internal term verified against normalized text", expect_supported_by_index={"II": False, "PII": True}),
        PhraseTestCase("t2_all_filtered", "rareword", [], [], "All phrase terms filtered by T2 DF -> unsupported", expect_supported_by_index={"II": False, "PII": False}),
    ]

    phrase_eval_report["controlled_suite"] = {
        "II": evaluate_phrase_queries(BooleanRetriever(t1_ii, t1_sel), t1_cases),
        "PII": evaluate_phrase_queries(
            BooleanRetriever(t1_pii, t1_sel),
            t1_cases,
            exact_text_getter=lambda did: syn_map[did],
        ),
        "T2_II": evaluate_phrase_queries(BooleanRetriever(t2_ii, t2_sel), t2_cases),
        "T2_PII": evaluate_phrase_queries(
            BooleanRetriever(t2_pii, t2_sel),
            t2_cases,
            exact_text_getter=lambda did: syn_map[did],
        ),
    }

    (artifacts_dir / "dataset_stats.json").write_text(
        json.dumps(dataset_stats, indent=2), encoding="utf-8"
    )
    _write_csv(artifacts_dir / "index_metrics.csv", index_metric_rows)
    _write_csv(artifacts_dir / "summary.csv", summary_rows)
    _write_csv(artifacts_dir / "baseline_summary.csv", baseline_rows)
    _write_csv(artifacts_dir / "per_query_metrics.csv", per_query_rows)
    (artifacts_dir / "phrase_evaluation.json").write_text(
        json.dumps(phrase_eval_report, indent=2), encoding="utf-8"
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[run_experiments] Completed run {run_id}. Artifacts at {artifacts_dir}")
    return artifacts_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full IR benchmark experiments.")
    parser.add_argument("--run-id", default="main_run")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_all(run_id=args.run_id, datasets_filter=args.datasets, force=args.force)


if __name__ == "__main__":
    main()
