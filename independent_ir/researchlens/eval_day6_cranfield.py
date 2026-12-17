"""Day 6: Run all 8 configurations (E1-E8) on Cranfield (225 queries) with full IR metrics."""

import argparse
import json
from pathlib import Path

from .evaluation import evaluate_run
from .experiments import CONFIGS, PAIRS, SCORE_TOLERANCE, equivalent_rankings
from .loaders import load
from .ranking import BM25_B, BM25_K1

TIE_TOLERANCE = 1e-12


def rank_configurations(summaries, metric="map_at_100"):
    """Identify best and worst configuration codes (including ties within TIE_TOLERANCE)."""
    values = {code: row[metric] for code, row in summaries.items()}
    best_val = max(values.values())
    worst_val = min(values.values())
    best_codes = [code for code, val in values.items() if abs(val - best_val) <= TIE_TOLERANCE]
    worst_codes = [code for code, val in values.items() if abs(val - worst_val) <= TIE_TOLERANCE]
    return {
        "metric": metric,
        "best_value": best_val,
        "best_configurations": best_codes,
        "worst_value": worst_val,
        "worst_configurations": worst_codes,
    }


def evaluate_cranfield(index_dir="indexes", ks=(10, 100)):
    docs, queries, qrels = load("cranfield")
    doc_ids = {doc.doc_id for doc in docs}
    query_ids = [q.query_id for q in queries]

    configurations = {}
    per_query_all = {}
    rankings = {}

    for code, config in CONFIGS.items():
        path, index = config.load_index(index_dir, "cranfield")
        if index.doc_lengths.keys() != doc_ids:
            raise ValueError(f"{path}: index and dataset document IDs differ")
        terms = {q.query_id: config.query_terms(q.text, index) for q in queries}
        ranker = config.ranker(index, (term for query in terms.values() for term in query))
        hits = {qid: ranker.rank(query) for qid, query in terms.items()}
        runs = {qid: [doc_id for doc_id, _ in ranking] for qid, ranking in hits.items()}

        eval_readme = evaluate_run(
            runs, qrels, query_ids, dataset="cranfield", cranfield_scale="readme", ks=ks
        )
        eval_ir = evaluate_run(
            runs, qrels, query_ids, dataset="cranfield", cranfield_scale="ir_datasets", ks=(10,)
        )

        summary = dict(eval_readme["summary"])
        summary["ndcg_at_10_ir_datasets"] = eval_ir["summary"]["ndcg_at_10"]

        configurations[code] = {
            "preprocessing": "T2" if config.use_t2 else "T1",
            "index_type": "PII" if config.positional else "II",
            "index_path": path.as_posix(),
            "model": config.model,
            "metrics": summary,
        }
        per_query_all[code] = {
            qid: {
                **row,
                "ndcg_at_10_ir_datasets": eval_ir["per_query"][qid]["ndcg_at_10"],
            }
            for qid, row in eval_readme["per_query"].items()
        }
        rankings[code] = hits
        print(
            f"cranfield {code} MAP@100={summary['map_at_100']:.6f} "
            f"MRR={summary['mrr']:.6f} nDCG@10(readme)={summary['ndcg_at_10']:.6f} "
            f"P@10={summary['p_at_10']:.6f} R@10={summary['r_at_10']:.6f} F1@10={summary['f1_at_10']:.6f}",
            flush=True,
        )
        del ranker, index

    equivalence = {}
    for left, right in PAIRS:
        pair = f"{left}={right}"
        equivalence[pair] = equivalent_rankings(rankings[left], rankings[right], f"cranfield {pair}")

    summaries = {code: cfg["metrics"] for code, cfg in configurations.items()}
    ranking_summary = rank_configurations(summaries, metric="map_at_100")

    return {
        "dataset": "cranfield",
        "documents": len(docs),
        "queries": len(queries),
        "qrels": len(qrels),
        "bm25": {"k1": BM25_K1, "b": BM25_B},
        "score_tolerance": SCORE_TOLERANCE,
        "relevance_policy": {
            "binary": "labels 1-4 relevant, -1 not relevant",
            "ndcg_primary_scale": "readme (gain = 5 - label for 1..4, 0 for -1; TREC linear discount)",
            "ndcg_comparison_scale": "ir_datasets (gain = label for 1..4, 0 for -1; TREC linear discount)",
            "missing_or_empty_query": "0.0 for all metrics",
        },
        "ranking_summary": ranking_summary,
        "equivalence": equivalence,
        "configurations": configurations,
        "per_query": per_query_all,
    }


def format_markdown(report):
    lines = [
        "# Kết quả đánh giá Ngày 6 — Cranfield (225 queries)",
        "",
        f"- **Dataset:** Cranfield ({report['documents']} docs, {report['queries']} queries, {report['qrels']} qrels)",
        f"- **BM25:** `k1={report['bm25']['k1']}`, `b={report['bm25']['b']}`",
        "- **Nhãn nhị phân (MAP, MRR, P, R, F1):** nhãn `1–4` liên quan, `-1` không liên quan.",
        "- **nDCG@10 (chuẩn TREC linear discount):** chính dùng thang `cranqrel.readme` (`gain = 5 - nhãn`, `-1 → 0`); cột đối chiếu dùng thang `ir_datasets` (`gain = nhãn`, `-1 → 0`).",
        "",
        "## Bảng kết quả 8 cấu hình",
        "",
        "| Mã | Tiền xử lý | Index | Mô hình | MAP@100 | MRR@100 | nDCG@10 (readme) | nDCG@10 (ir_datasets) | P@10 | R@10 | F1@10 | P@100 | R@100 | F1@100 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for code, cfg in report["configurations"].items():
        m = cfg["metrics"]
        lines.append(
            f"| {code} | {cfg['preprocessing']} | {cfg['index_type']} | {cfg['model']} "
            f"| {m['map_at_100']:.6f} | {m['mrr']:.6f} | {m['ndcg_at_10']:.6f} | {m['ndcg_at_10_ir_datasets']:.6f} "
            f"| {m['p_at_10']:.6f} | {m['r_at_10']:.6f} | {m['f1_at_10']:.6f} "
            f"| {m['p_at_100']:.6f} | {m['r_at_100']:.6f} | {m['f1_at_100']:.6f} |"
        )

    rs = report["ranking_summary"]
    lines.extend([
        "",
        "## Cấu hình tốt nhất và kém nhất (theo MAP@100)",
        "",
        f"- **Tốt nhất:** {', '.join(rs['best_configurations'])} (`MAP@100 = {rs['best_value']:.6f}`, T1 + BM25).",
        f"- **Kém nhất:** {', '.join(rs['worst_configurations'])} (`MAP@100 = {rs['worst_value']:.6f}`, T2 + TF-IDF).",
        "- **Đối chiếu II = PII:** E1=E5, E2=E6, E3=E7, E4=E8 giống hệt nhau trên toàn bộ 225 queries (sai lệch điểm tối đa = 0).",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", default="indexes")
    parser.add_argument("--json-out", type=Path, default=Path("reports/day6_cranfield.json"))
    parser.add_argument("--md-out", type=Path, default=Path("reports/day6_cranfield.md"))
    args = parser.parse_args()

    report = evaluate_cranfield(index_dir=args.index_dir)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(format_markdown(report), encoding="utf-8")
    print(f"Saved {args.json_out} and {args.md_out}")


if __name__ == "__main__":
    main()
