"""Day 7: Run all 8 configurations (E1-E8) on LitSearch (597 queries) and compare with Cranfield."""

import argparse
import json
from pathlib import Path

from .eval_day6_cranfield import rank_configurations
from .evaluation import evaluate_run, relevant_docs_by_query
from .experiments import CONFIGS, PAIRS, SCORE_TOLERANCE, equivalent_rankings
from .loaders import load
from .ranking import BM25_B, BM25_K1

DATASET = "litsearch"
DAY4_TOLERANCE = 1e-6


def evaluate_litsearch(index_dir="indexes", ks=(10, 100)):
    docs, queries, qrels = load(DATASET)
    doc_ids = {doc.doc_id for doc in docs}
    query_ids = [q.query_id for q in queries]
    relevant = relevant_docs_by_query(qrels, DATASET)

    configurations, per_query, rankings = {}, {}, {}
    for code, config in CONFIGS.items():
        path, index = config.load_index(index_dir, DATASET)
        if index.doc_lengths.keys() != doc_ids:
            raise ValueError(f"{path}: index and dataset document IDs differ")
        terms = {q.query_id: config.query_terms(q.text, index) for q in queries}
        ranker = config.ranker(index, (term for query in terms.values() for term in query))
        hits = {qid: ranker.rank(query) for qid, query in terms.items()}
        runs = {qid: [doc_id for doc_id, _ in ranking] for qid, ranking in hits.items()}
        result = evaluate_run(runs, qrels, query_ids, dataset=DATASET, ks=ks)
        configurations[code] = {
            "preprocessing": "T2" if config.use_t2 else "T1",
            "index_type": "PII" if config.positional else "II",
            "index_path": path.as_posix(),
            "model": config.model,
            "metrics": result["summary"],
        }
        per_query[code] = result["per_query"]
        rankings[code] = hits
        m = result["summary"]
        print(
            f"{DATASET} {code} MAP@100={m['map_at_100']:.6f} MRR={m['mrr']:.6f} "
            f"nDCG@10={m['ndcg_at_10']:.6f} P@10={m['p_at_10']:.6f} "
            f"R@10={m['r_at_10']:.6f} F1@10={m['f1_at_10']:.6f}",
            flush=True,
        )
        del ranker, index

    equivalence = {
        f"{a}={b}": equivalent_rankings(rankings[a], rankings[b], f"{DATASET} {a}={b}")
        for a, b in PAIRS
    }
    return {
        "dataset": DATASET,
        "documents": len(docs),
        "queries": len(queries),
        "qrels": len(qrels),
        "bm25": {"k1": BM25_K1, "b": BM25_B},
        "score_tolerance": SCORE_TOLERANCE,
        "relevance_policy": "binary: every listed paper has gain 1; missing or empty query scores 0.0",
        "max_possible_p_at_10": sum(
            min(len(relevant.get(qid, ())), 10) / 10 for qid in query_ids
        ) / len(query_ids),
        "ranking_summary": rank_configurations(
            {code: c["metrics"] for code, c in configurations.items()}
        ),
        "equivalence": equivalence,
        "configurations": configurations,
        "query_texts": {q.query_id: q.text for q in queries},
        "per_query": per_query,
    }


def check_day4(report, day4_path):
    """Compare MAP@100 with the saved day-4 run; return a list of differing configurations."""
    if not day4_path.exists():
        return None
    saved = json.loads(day4_path.read_text(encoding="utf-8"))["datasets"][DATASET]["configurations"]
    return [
        f"{code}: ngày 4 = {saved[code]['map_at_100']:.6f}, ngày 7 = {c['metrics']['map_at_100']:.6f}"
        for code, c in report["configurations"].items()
        if abs(saved[code]["map_at_100"] - c["metrics"]["map_at_100"]) > DAY4_TOLERANCE
    ]


def _percent(new, old):
    return f"{(new - old) / old * 100:+.1f}%" if old else "n/a"


def _query_table(report, code, baseline, query_ids):
    lines = [
        f"| Query ID | Nội dung | AP@100 {code} | AP@100 {baseline} | R@100 {code} |",
        "|---|---|---:|---:|---:|",
    ]
    for qid in query_ids:
        text = " ".join(report["query_texts"][qid].split()).replace("|", "\\|")
        best, base = report["per_query"][code][qid], report["per_query"][baseline][qid]
        lines.append(
            f"| {qid} | {text} | {best['ap_at_100']:.4f} | {base['ap_at_100']:.4f} | {best['r_at_100']:.4f} |"
        )
    return lines


def format_markdown(report, cranfield=None, day4_differences=None, n_examples=5):
    configs = report["configurations"]
    lines = [
        f"# Kết quả đánh giá Ngày 7 — LitSearch ({report['queries']} queries)",
        "",
        f"- **Dataset:** {report['documents']} docs, {report['queries']} queries, {report['qrels']} qrels",
        f"- **BM25:** `k1={report['bm25']['k1']}`, `b={report['bm25']['b']}`",
        "- **Nhãn:** nhị phân, mọi bài trong danh sách đáp án có gain 1.",
        f"- **P@10 tối đa có thể đạt:** {report['max_possible_p_at_10']:.6f}, vì mỗi query có rất ít bài liên quan.",
    ]
    if day4_differences is not None:
        lines.append(
            "- **Đối chiếu MAP@100 với ngày 4:** "
            + ("khớp cả 8 cấu hình." if not day4_differences else "LỆCH — " + "; ".join(day4_differences))
        )
    lines += [
        "",
        "## Bảng kết quả 8 cấu hình",
        "",
        "| Mã | Tiền xử lý | Index | Mô hình | MAP@100 | MRR@100 | nDCG@10 | P@10 | R@10 | F1@10 | P@100 | R@100 | F1@100 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    keys = ("map_at_100", "mrr", "ndcg_at_10", "p_at_10", "r_at_10", "f1_at_10", "p_at_100", "r_at_100", "f1_at_100")
    for code, c in configs.items():
        values = " | ".join(f"{c['metrics'][k]:.6f}" for k in keys)
        lines.append(f"| {code} | {c['preprocessing']} | {c['index_type']} | {c['model']} | {values} |")

    rs = report["ranking_summary"]
    best, worst = rs["best_configurations"][0], rs["worst_configurations"][0]

    def label(code):
        return f"{configs[code]['preprocessing']} + {configs[code]['model']}"

    lines += [
        "",
        "## Cấu hình tốt nhất và kém nhất (theo MAP@100)",
        "",
        f"- **Tốt nhất:** {', '.join(rs['best_configurations'])} (`{rs['best_value']:.6f}`, {label(best)}).",
        f"- **Kém nhất:** {', '.join(rs['worst_configurations'])} (`{rs['worst_value']:.6f}`, {label(worst)}).",
        f"- **II và PII:** {', '.join(report['equivalence'])} có thứ hạng giống hệt nhau trên mọi query.",
    ]

    baseline = next(
        code for code, c in configs.items()
        if c["model"] == "TF-IDF" and c["index_type"] == configs[best]["index_type"]
        and c["preprocessing"] == configs[best]["preprocessing"]
    )
    if baseline == best:
        baseline = worst
    rows, base = report["per_query"][best], report["per_query"][baseline]
    gap = {qid: rows[qid]["ap_at_100"] - base[qid]["ap_at_100"] for qid in rows}
    n = len(rows)
    counts = [
        (f"{best} có đủ mọi bài liên quan ở đầu danh sách (AP = 1)", sum(r["ap_at_100"] >= 1 - 1e-12 for r in rows.values())),
        (f"{best} có ít nhất một bài liên quan trong top 10", sum(r["r_at_10"] > 0 for r in rows.values())),
        (f"{best} không có bài liên quan nào trong top 100 (AP = 0)", sum(r["ap_at_100"] == 0 for r in rows.values())),
        (f"{best} tốt hơn {baseline}", sum(g > 1e-12 for g in gap.values())),
        (f"{best} bằng {baseline}", sum(abs(g) <= 1e-12 for g in gap.values())),
        (f"{best} kém hơn {baseline}", sum(g < -1e-12 for g in gap.values())),
    ]
    lines += ["", f"## Phân bố theo query ({best} so với {baseline})", "", "| Nhóm query | Số query | Tỷ lệ |", "|---|---:|---:|"]
    lines += [f"| {name} | {count} | {count / n * 100:.1f}% |" for name, count in counts]

    good = sorted(rows, key=lambda q: (-rows[q]["ap_at_100"], -gap[q], int(q)))[:n_examples]
    bad = sorted(rows, key=lambda q: (rows[q]["ap_at_100"], gap[q], int(q)))[:n_examples]
    lines += [
        "",
        f"## Query tốt và xấu của {best}",
        "",
        f"Xếp theo AP@100. Khi bằng nhau, ưu tiên query có chênh lệch với {baseline} lớn hơn, rồi tới ID nhỏ hơn.",
        "",
        "### Tốt",
        "",
        *_query_table(report, best, baseline, good),
        "",
        "### Xấu",
        "",
        *_query_table(report, best, baseline, bad),
    ]

    if cranfield:
        cc = cranfield["configurations"]
        lines += [
            "",
            "## Đối chiếu Cranfield và LitSearch",
            "",
            "| Mã | MAP@100 Cranfield | MAP@100 LitSearch | R@100 Cranfield | R@100 LitSearch |",
            "|---|---:|---:|---:|---:|",
        ]
        for code in configs:
            a, b = cc[code]["metrics"], configs[code]["metrics"]
            lines.append(
                f"| {code} | {a['map_at_100']:.6f} | {b['map_at_100']:.6f} | {a['r_at_100']:.6f} | {b['r_at_100']:.6f} |"
            )
        lines += ["", "| Thay đổi MAP@100 | Cranfield | LitSearch |", "|---|---:|---:|"]
        for name, new, old in (
            ("T1: TF-IDF → BM25 (E1 → E2)", "E2", "E1"),
            ("T2: TF-IDF → BM25 (E3 → E4)", "E4", "E3"),
            ("TF-IDF: T1 → T2 (E1 → E3)", "E3", "E1"),
            ("BM25: T1 → T2 (E2 → E4)", "E4", "E2"),
        ):
            cells = [_percent(s[new]["metrics"]["map_at_100"], s[old]["metrics"]["map_at_100"]) for s in (cc, configs)]
            lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
        lines += [
            "",
            "Không so trực tiếp P@10 giữa hai bộ, vì số tài liệu liên quan trung bình mỗi query khác nhau.",
        ]
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", default="indexes")
    parser.add_argument("--day4", type=Path, default=Path("reports/day4.json"))
    parser.add_argument("--cranfield", type=Path, default=Path("reports/day6_cranfield.json"))
    parser.add_argument("--json-out", type=Path, default=Path("reports/day7_litsearch.json"))
    parser.add_argument("--md-out", type=Path, default=Path("reports/day7_litsearch.md"))
    args = parser.parse_args()

    report = evaluate_litsearch(args.index_dir)
    differences = check_day4(report, args.day4)
    cranfield = json.loads(args.cranfield.read_text(encoding="utf-8")) if args.cranfield.exists() else None
    if differences:
        print("CẢNH BÁO: MAP@100 lệch so với ngày 4:", *differences, sep="\n  ")
    for path, text in (
        (args.json_out, json.dumps(report, indent=2, ensure_ascii=False) + "\n"),
        (args.md_out, format_markdown(report, cranfield, differences)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"Saved {args.json_out} and {args.md_out}")


if __name__ == "__main__":
    main()
