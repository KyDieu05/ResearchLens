"""Generate matplotlib benchmark charts and real error_analysis.md from run artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.error_analysis import (
    compare_t1_t2_example,
    inspect_query_case,
    select_good_and_bad_queries,
)
from evaluation.evaluator import QueryEvalResult, build_qrels_lookup
from ingestion.schema import read_documents_jsonl, read_qrels_tsv, read_queries_jsonl
from retrieval.engine import SearchEngine


def _read_csv(path: Path) -> list[dict[str, Any]]:
    return pd.read_csv(path, dtype={"query_id": str}).to_dict(orient="records")


def select_best_configs(summary_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Select best configuration per dataset by MAP@100, tie-break nDCG@10 desc then latency asc."""
    best: dict[str, dict[str, Any]] = {}
    for row in summary_rows:
        ds = row["dataset"]
        score_key = (
            float(row["map_at_100"]),
            float(row["ndcg_at_10"]),
            -float(row["latency_mean_ms"]),
        )
        if ds not in best:
            best[ds] = row
        else:
            prev = best[ds]
            prev_key = (
                float(prev["map_at_100"]),
                float(prev["ndcg_at_10"]),
                -float(prev["latency_mean_ms"]),
            )
            if score_key > prev_key:
                best[ds] = row
    return best


def generate_figures(artifacts_dir: Path, summary_rows: list[dict[str, Any]], index_rows: list[dict[str, Any]], vocab_rows: list[dict[str, Any]]) -> list[Path]:
    """Produce publication-ready comparison plots in artifacts/<run_id>/figures/."""
    fig_dir = artifacts_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    datasets = sorted({r["dataset"] for r in summary_rows})

    # 1. MAP@100 & nDCG@10 across E1--E8 per dataset
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 4.8), squeeze=False)
    for idx, ds in enumerate(datasets):
        ax = axes[0][idx]
        rows = [r for r in summary_rows if r["dataset"] == ds]
        labels = [f"{r['experiment_id']}\n({r['term_strategy']}/{r['index_type']}/{r['ranker']})" for r in rows]
        x = np.arange(len(rows))
        w = 0.36
        maps = [float(r["map_at_100"]) for r in rows]
        ndcgs = [float(r["ndcg_at_10"]) for r in rows]
        ax.bar(x - w / 2, maps, width=w, label="MAP@100", color="#2563eb")
        ax.bar(x + w / 2, ndcgs, width=w, label="nDCG@10", color="#10b981")
        ax.set_title(f"{ds.capitalize()}: MAP@100 vs nDCG@10 (E1–E8)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Score")
        ax.set_ylim(0, max(max(maps + ndcgs, default=0.5) * 1.18, 0.1))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
    plt.tight_layout()
    p1 = fig_dir / "retrieval_map_ndcg.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1)

    # 2. Macro Precision, Recall, F1 (on unique II configurations E1-E4)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 4.5), squeeze=False)
    for idx, ds in enumerate(datasets):
        ax = axes[0][idx]
        rows = [r for r in summary_rows if r["dataset"] == ds and r["index_type"] == "II"]
        labels = [f"{r['experiment_id']} ({r['term_strategy']}+{r['ranker']})" for r in rows]
        x = np.arange(len(rows))
        w = 0.25
        ax.bar(x - w, [float(r["macro_precision"]) for r in rows], width=w, label="Precision", color="#3b82f6")
        ax.bar(x, [float(r["macro_recall"]) for r in rows], width=w, label="Recall", color="#f59e0b")
        ax.bar(x + w, [float(r["macro_f1"]) for r in rows], width=w, label="F1", color="#8b5cf6")
        ax.set_title(f"{ds.capitalize()}: Macro Precision / Recall / F1")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Score")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
    plt.tight_layout()
    p2 = fig_dir / "precision_recall_f1.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(p2)

    # 3. Index Size (MB) & Build Time (s) comparison (II vs PII)
    if index_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        labels = [f"{r['dataset']}\n{r['term_strategy']}/{r['index_type']}" for r in index_rows]
        x = np.arange(len(index_rows))
        colors = ["#2563eb" if r["index_type"] == "II" else "#ef4444" for r in index_rows]
        ax1.bar(x, [float(r["serialized_mb"]) for r in index_rows], color=colors)
        ax1.set_title("Serialized Index Size (MB): II vs PII")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax1.set_ylabel("MB")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

        ax2.bar(x, [float(r["build_time_sec"]) for r in index_rows], color=colors)
        ax2.set_title("Index Build Time (sec): II vs PII")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax2.set_ylabel("Seconds")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        p3 = fig_dir / "index_size_and_build_time.png"
        fig.savefig(p3, dpi=160)
        plt.close(fig)
        saved.append(p3)

    # 4. Query Latency (Mean & P95 ms)
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 4.5), squeeze=False)
    for idx, ds in enumerate(datasets):
        ax = axes[0][idx]
        rows = [r for r in summary_rows if r["dataset"] == ds]
        labels = [f"{r['experiment_id']}\n{r['term_strategy']}/{r['index_type']}/{r['ranker']}" for r in rows]
        x = np.arange(len(rows))
        w = 0.35
        ax.bar(x - w / 2, [float(r["latency_mean_ms"]) for r in rows], width=w, label="Mean (ms)", color="#0ea5e9")
        ax.bar(x + w / 2, [float(r["latency_p95_ms"]) for r in rows], width=w, label="P95 (ms)", color="#f97316")
        ax.set_title(f"{ds.capitalize()}: Query Latency (ms)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Milliseconds")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
    plt.tight_layout()
    p4 = fig_dir / "query_latency.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    saved.append(p4)

    # 5. Vocabulary size reduction (Raw vs T1 vs T2)
    if vocab_rows:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        t1_rows = {r["dataset"]: r for r in vocab_rows if r["strategy"] == "T1"}
        t2_rows = {r["dataset"]: r for r in vocab_rows if r["strategy"] == "T2"}
        ds_list = sorted(t1_rows.keys())
        x = np.arange(len(ds_list))
        w = 0.25
        raw_v = [int(t1_rows[d]["raw_vocab_size"]) for d in ds_list]
        t1_v = [int(t1_rows[d]["selected_vocab_size"]) for d in ds_list]
        t2_v = [int(t2_rows[d]["selected_vocab_size"]) if d in t2_rows else 0 for d in ds_list]
        ax.bar(x - w, raw_v, width=w, label="Raw Tokens", color="#94a3b8")
        ax.bar(x, t1_v, width=w, label="T1 (Stopword + Stem)", color="#3b82f6")
        ax.bar(x + w, t2_v, width=w, label="T2 (T1 + DF Filter)", color="#10b981")
        ax.set_title("Vocabulary Size Across Term Selection Strategies")
        ax.set_xticks(x)
        ax.set_xticklabels([d.capitalize() for d in ds_list])
        ax.set_ylabel("Unique Terms")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
        plt.tight_layout()
        p5 = fig_dir / "vocabulary_reduction.png"
        fig.savefig(p5, dpi=160)
        plt.close(fig)
        saved.append(p5)

    return saved


def _render_error_analysis_md(
    run_id: str,
    summary_rows: list[dict[str, Any]],
    per_query_rows: list[dict[str, Any]],
    best_configs: dict[str, dict[str, Any]],
    phrase_eval: dict[str, Any],
    engine: SearchEngine,
) -> str:
    lines: list[str] = [
        f"# Error Analysis & Real Corpus Examples (Run `{run_id}`)",
        "",
        "## 1. Best Configuration Selection",
        "",
        "Selection rule: maximize `MAP@100`, break ties by `nDCG@10` descending, then `latency_mean_ms` ascending.",
        "",
    ]

    for ds, row in best_configs.items():
        lines.append(
            f"- **{ds}**: `{row['experiment_id']}` "
            f"(`{row['term_strategy']} / {row['index_type']} / {row['ranker']}`) — "
            f"MAP@100={row['map_at_100']}, nDCG@10={row['ndcg_at_10']}, "
            f"P@10={row['p_at_10']}, MRR@100={row['mrr_at_100']}, "
            f"mean latency={row['latency_mean_ms']} ms"
        )
    lines.append("")

    # 2. Real T1 vs T2 document & query examples on Cranfield and LitSearch
    lines.append("## 2. Real T1 vs T2 Term Selection Examples")
    lines.append("")
    for ds in sorted(best_configs.keys()):
        docs = read_documents_jsonl(REPO_ROOT / "data" / "processed" / ds / "documents.jsonl")
        queries = read_queries_jsonl(REPO_ROOT / "data" / "evaluation" / ds / "queries.jsonl")
        qrels = read_qrels_tsv(REPO_ROOT / "data" / "evaluation" / ds / "qrels.tsv")
        bin_rel, _ = build_qrels_lookup(qrels, relevance_threshold=0)
        docs_by_id = {d.doc_id: d for d in docs}

        t1_sel = engine.get_bundle(ds, "T1", "II").selector
        t2_sel = engine.get_bundle(ds, "T2", "II").selector

        # Prefer a real (query, relevant_doc) pair showing BOTH T1 stopword and T2 DF removals
        sample_q = queries[0]
        sample_d = docs[0]
        matched_pair = False
        for q in queries:
            rels = sorted(bin_rel.get(q.query_id, set()))
            if not rels:
                continue
            q_tr = t2_sel.explain_tokens(q.text)["trace"]
            has_q_stop = any(t["removal_reason"] == "stopword" for t in q_tr)
            has_q_df = any(t["removal_reason"] and t["removal_reason"].startswith("df") for t in q_tr)
            if has_q_stop and has_q_df:
                for did in rels:
                    d_obj = docs_by_id[did]
                    d_tr = t2_sel.explain_tokens(d_obj.text)["trace"]
                    if any(t["removal_reason"] and t["removal_reason"].startswith("df") for t in d_tr):
                        sample_q = q
                        sample_d = d_obj
                        matched_pair = True
                        break
            if matched_pair:
                break
        if not matched_pair:
            for q in queries:
                rels = sorted(bin_rel.get(q.query_id, set()))
                if rels:
                    sample_q = q
                    sample_d = docs_by_id[rels[0]]
                    break

        ex = compare_t1_t2_example(sample_d, sample_q, t1_sel, t2_sel)

        lines.append(f"### {ds.capitalize()} Example: Doc `{ex['doc_id']}` & Query `{ex['query_id']}`")
        lines.append(f"- **Document Title**: {ex['doc_title']}")
        lines.append(f"- **Document Snippet**: {ex['doc_text_snippet']}...")
        lines.append(f"- **Query Text**: `{ex['query_text']}`")
        lines.append(f"- **Query Raw Tokens**: `{ex['query_raw_tokens']}`")
        lines.append(f"- **Query After T1**: `{ex['query_t1_tokens']}`")
        lines.append(f"- **Query After T2**: `{ex['query_t2_tokens']}`")
        lines.append("")
        lines.append("| Token (Query) | Raw DF | Stemmed | T1 DF | Kept T1? | Kept T2? | Removal Reason |")
        lines.append("|---|---:|---|---:|:---:|:---:|---|")
        for tr in ex["query_trace"]:
            lines.append(
                f"| `{tr['raw_token']}` | {tr['raw_df']} | `{tr['stemmed'] or '-'}` | "
                f"{tr['t1_df'] if tr['t1_df'] is not None else '-'} | "
                f"{'Yes' if tr['kept_t1'] else 'No'} | {'Yes' if tr['kept_t2'] else 'No'} | "
                f"{tr['removal_reason'] or 'kept'} |"
            )
        lines.append("")

        # List both T1-removed stopwords and T2-removed DF terms from the document
        removed_doc_sample = ex["doc_removed_df"][:10] + ex["doc_removed_stops"][:10]
        lines.append(
            f"Sample removed tokens from Document `{ex['doc_id']}` "
            f"(T2 DF removals: {len(ex['doc_removed_df'])}, T1 stopwords: {len(ex['doc_removed_stops'])}; up to 10 each shown):"
        )
        lines.append("")
        lines.append("| Position | Field | Raw Token | Raw DF | Stemmed | T1 DF | Reason |")
        lines.append("|---:|---|---|---:|---|---:|---|")
        for tr in removed_doc_sample:
            lines.append(
                f"| {tr['position']} | {tr['field']} | `{tr['raw_token']}` | {tr['raw_df']} | "
                f"`{tr['stemmed'] or '-'}` | {tr['t1_df'] if tr['t1_df'] is not None else '-'} | "
                f"{tr['removal_reason']} |"
            )
        lines.append("")

    # 3. Good & Bad Query Error Analysis per dataset (using each dataset's best config)
    lines.append("## 3. Good and Bad Query Diagnostics")
    lines.append("")
    lines.append(
        "Selection criterion: top 3 highest-`AP@100` queries (good) and bottom 3 lowest-`AP@100` queries (bad) "
        "on each dataset's best configuration (`MAP@100` primary criterion)."
    )
    lines.append("")

    for ds, best_row in best_configs.items():
        exp_id = best_row["experiment_id"]
        strat = best_row["term_strategy"]
        idx_type = best_row["index_type"]
        ranker = best_row["ranker"]

        queries = read_queries_jsonl(REPO_ROOT / "data" / "evaluation" / ds / "queries.jsonl")
        q_by_id = {q.query_id: q for q in queries}
        qrels = read_qrels_tsv(REPO_ROOT / "data" / "evaluation" / ds / "qrels.tsv")
        bin_rel, graded_rel = build_qrels_lookup(qrels, relevance_threshold=0)

        pq_objs = [
            QueryEvalResult(
                query_id=r["query_id"],
                num_retrieved=int(r["num_retrieved"]),
                num_relevant_total=int(r["num_relevant_total"]),
                num_relevant_retrieved=int(r["num_relevant_retrieved"]),
                precision=float(r["precision"]),
                recall=float(r["recall"]),
                f1=float(r["f1"]),
                ap_at_k=float(r["ap_at_k"]),
                mrr_at_k=float(r["mrr_at_k"]),
                ndcg_at_10=float(r["ndcg_at_10"]),
                p_at_10=float(r["p_at_10"]),
                r_at_10=float(r["r_at_10"]),
            )
            for r in per_query_rows
            if r["dataset"] == ds and r["experiment_id"] == exp_id
        ]
        good_q, bad_q = select_good_and_bad_queries(pq_objs, q_by_id, n_good=3, n_bad=3)

        lines.append(f"### {ds.capitalize()} (`{exp_id}`: {strat} / {idx_type} / {ranker})")
        lines.append("")
        for label, group in [("Good Queries", good_q), ("Bad Queries", bad_q)]:
            lines.append(f"#### {label}")
            lines.append("")
            for item in group:
                q_obj = q_by_id[item.query_id]
                diag = inspect_query_case(
                    engine=engine,
                    dataset=ds,
                    query=q_obj,
                    relevant_doc_ids=bin_rel.get(item.query_id, set()),
                    graded_map=graded_rel.get(item.query_id, {}),
                    term_strategy=strat,
                    index_type=idx_type,
                    ranker=ranker,
                    top_k=3,
                )
                lines.append(
                    f"- **Query `{item.query_id}`** (`AP@100={item.ap_at_k:.4f}`, "
                    f"`nDCG@10={item.ndcg_at_10:.4f}`, `P@10={item.p_at_10:.4f}`, "
                    f"`Rel={item.num_relevant_retrieved}/{item.num_relevant_total}`): "
                    f"{q_obj.text}"
                )
                lines.append(f"  - Processed terms & DF: `{diag['term_dfs']}`")
                lines.append("  - Top 3 retrieved:")
                for h in diag["top_hits"]:
                    lines.append(
                        f"    - Rank {h['rank']}: `{h['doc_id']}` (score={h['score']}, "
                        f"rel={h['is_relevant']}, grade={h['grade']}, dl={h['doc_length']}) "
                        f"contribs={h['term_contributions']} — *{h['title']}*"
                    )
                lines.append("  - Gold relevant docs (up to 3 shown):")
                for rd in diag["relevant_details"][:3]:
                    lines.append(
                        f"    - Gold `{rd['doc_id']}` (grade={rd['grade']}, rank={rd['retrieved_rank']}, "
                        f"score={rd['score']}, dl={rd['doc_length']}): matched={rd['matched_query_terms']}, "
                        f"missed={rd['missed_query_terms']} — *{rd['title']}*"
                    )
            lines.append("")

    lines.extend(["## 4. Phrase queries on real documents", ""])
    for dataset in ("cranfield", "litsearch"):
        key = f"{dataset}_real_example"
        if key not in phrase_eval:
            continue
        lex = phrase_eval[key]
        lines.extend(
            [
                f"### {dataset.capitalize()}",
                "",
                f"- **Paper ID**: `{lex['doc_id']}`",
                f"- **Title**: {lex['title']}",
                f"- **Snippet** — {lex['snippet']}...",
                f"- **Phrase Tested**: `{lex['phrase']}` (stemmed terms: `{lex['stemmed_terms']}`)",
                f"- **Positions in Paper `{lex['doc_id']}`**: `{lex['positions_in_target_doc']}`",
                f"- **Inverted Index (II)**: `supported={lex['ii_supported']}` — {lex['ii_reason']}",
                f"- **Positional Inverted Index (PII)**: `supported={lex['pii_supported']}`, "
                f"hits={lex['pii_hit_count']}, target paper matched=`{lex['pii_contains_target_doc']}`, "
                f"latency={lex['pii_latency_ms']} ms",
                "",
            ]
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate charts, best-config selection, and error analysis.")
    parser.add_argument("--run-id", default="aligned_pipeline")
    args = parser.parse_args()

    artifacts_dir = REPO_ROOT / "artifacts" / args.run_id
    summary_rows = _read_csv(artifacts_dir / "summary.csv")
    index_rows = _read_csv(artifacts_dir / "index_metrics.csv") if (artifacts_dir / "index_metrics.csv").exists() else []
    vocab_rows = _read_csv(artifacts_dir / "vocabulary_stats.csv") if (artifacts_dir / "vocabulary_stats.csv").exists() else []
    per_query_rows = _read_csv(artifacts_dir / "per_query_metrics.csv")
    phrase_eval = json.loads((artifacts_dir / "phrase_evaluation.json").read_text(encoding="utf-8"))

    figs = generate_figures(artifacts_dir, summary_rows, index_rows, vocab_rows)
    best_configs = select_best_configs(summary_rows)
    (artifacts_dir / "best_configs.json").write_text(
        json.dumps(best_configs, indent=2), encoding="utf-8"
    )

    engine = SearchEngine(
        processed_dir=REPO_ROOT / "data" / "processed",
        indexes_dir=REPO_ROOT / "indexes",
    )
    ea_md = _render_error_analysis_md(
        run_id=args.run_id,
        summary_rows=summary_rows,
        per_query_rows=per_query_rows,
        best_configs=best_configs,
        phrase_eval=phrase_eval,
        engine=engine,
    )
    (artifacts_dir / "error_analysis.md").write_text(ea_md, encoding="utf-8")
    print(f"[generate_report] Wrote {len(figs)} figures and error_analysis.md to {artifacts_dir}")


if __name__ == "__main__":
    main()
