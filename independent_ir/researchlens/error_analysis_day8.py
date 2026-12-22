"""Day 8: Error analysis with real good/bad queries, T1/T2, TF-IDF/BM25 and phrase examples.

The report states measured evidence only. Causes still need to be written after reading the texts.
"""

import argparse
import re
from pathlib import Path

from .boolean import boolean_and, phrase_query
from .evaluation import average_precision, relevant_docs_by_query
from .experiments import CONFIGS
from .loaders import LOADERS, load
from .preprocess import preprocess_t1
from .search import explain
from .stats_day1 import doc_text

# PII variants rank exactly like II and also support phrase queries.
CODES = {"E5": "T1 + TF-IDF", "E6": "T1 + BM25", "E7": "T2 + TF-IDF", "E8": "T2 + BM25"}
BEST, BASELINE = "E6", "E5"
PHRASES = {
    "cranfield": ("boundary layer", "layer boundary"),
    "litsearch": ("knowledge distillation", "distillation knowledge"),
}


def clean(text, limit=None):
    text = " ".join((text or "").split()).replace("|", "\\|")
    return text if limit is None or len(text) <= limit else text[: limit - 1].rstrip() + "…"


def run_dataset(dataset, index_dir):
    docs, queries, qrels = load(dataset)
    relevant = relevant_docs_by_query(qrels, dataset)
    data = {
        "docs": {d.doc_id: d for d in docs},
        "queries": {q.query_id: q.text for q in queries},
        "relevant": relevant,
        "terms": {}, "hits": {}, "ap": {}, "index": {}, "ranker": {},
    }
    loaded = {}
    for code in CODES:
        config = CONFIGS[code]
        if config.use_t2 not in loaded:
            loaded[config.use_t2] = config.load_index(index_dir, dataset)[1]
        index = loaded[config.use_t2]
        if index.doc_lengths.keys() != data["docs"].keys():
            raise ValueError(f"{dataset} {code}: index and dataset document IDs differ")
        terms = {q.query_id: config.query_terms(q.text, index) for q in queries}
        ranker = config.ranker(index, (t for ts in terms.values() for t in ts))
        hits = {qid: ranker.rank(ts) for qid, ts in terms.items()}
        data["terms"][code], data["hits"][code] = terms, hits
        data["index"][code], data["ranker"][code] = index, ranker
        data["ap"][code] = {
            qid: average_precision([d for d, _ in h], relevant.get(qid, set())) for qid, h in hits.items()
        }
        print(f"{dataset} {code} MAP@100={sum(data['ap'][code].values()) / len(queries):.6f}", flush=True)
    return data


def select_queries(data, n):
    """Highest/lowest AP of BEST; ties prefer the larger gap to BASELINE, then the smaller ID."""
    best, base = data["ap"][BEST], data["ap"][BASELINE]
    usable = [qid for qid in best if data["relevant"].get(qid)]
    good = sorted(usable, key=lambda q: (-best[q], base[q] - best[q], int(q)))[:n]
    bad = [q for q in sorted(usable, key=lambda q: (best[q], best[q] - base[q], int(q))) if q not in good][:n]
    return good, bad


def query_section(dataset, data, qid):
    index, ranker = data["index"][BEST], data["ranker"][BEST]
    terms = data["terms"][BEST][qid]
    unique = list(dict.fromkeys(terms))
    t2_df = data["index"]["E8"].df
    dropped = [t for t in unique if t in index.df and t not in t2_df]
    unseen = [t for t in unique if t not in index.df]
    gold = data["relevant"][qid]
    top = data["hits"][BEST][qid][:5]
    scores = explain(index, ranker, CONFIGS[BEST].model, terms, top)

    lines = [
        f"#### Query {qid}",
        "",
        f"> {clean(data['queries'][qid])}",
        "",
        "- **AP@100:** " + ", ".join(f"{name} = {data['ap'][code][qid]:.4f}" for code, name in CODES.items()),
        "- **Term T1 (DF):** " + ", ".join(f"`{t}` ({index.df.get(t, 0)})" for t in unique),
        "- **T2 bỏ thêm:** " + (", ".join(f"`{t}` (DF {index.df[t]})" for t in dropped) or "không có"),
    ]
    if unseen:
        lines.append("- **Không có trong corpus:** " + ", ".join(f"`{t}`" for t in unseen))
    lines += ["", f"Top 5 của {CODES[BEST]}:", "", "| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |", "|---:|---|---|---|---:|---|"]
    for rank, (doc_id, score) in enumerate(top, start=1):
        parts = sorted(scores[doc_id].items(), key=lambda item: -item[1])[:3]
        detail = ", ".join(f"`{t}` {v:.2f}" for t, v in parts if v > 0)
        lines.append(
            f"| {rank} | {doc_id} | {clean(data['docs'][doc_id].title, 90)} | "
            f"{'có' if doc_id in gold else 'không'} | {score:.3f} | {detail} |"
        )

    ranks = {
        code: {d: r for r, (d, _) in enumerate(data["hits"][code][qid], start=1)} for code in (BASELINE, BEST)
    }
    shown = sorted(gold, key=lambda d: (ranks[BEST].get(d, 101), d))
    lines += [
        "", f"Tài liệu liên quan ({len(gold)} bài, hiện tối đa 5):", "",
        "| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for doc_id in shown[:5]:
        words = set(preprocess_t1(doc_text(data["docs"][doc_id], dataset)))
        present = ", ".join(f"`{t}`" for t in unique if t in words) or "—"
        missing = ", ".join(f"`{t}`" for t in unique if t not in words) or "—"
        lines.append(
            f"| {doc_id} | {clean(data['docs'][doc_id].title, 90)} | {ranks[BEST].get(doc_id, '>100')} | "
            f"{ranks[BASELINE].get(doc_id, '>100')} | {index.doc_lengths[doc_id]} | {present} | {missing} |"
        )
    lines += ["", "**Nhận xét:** _(điền sau khi đọc nội dung query và tài liệu)_", ""]
    return lines


def term_selection_section(data):
    t1, t2 = data["index"][BEST], data["index"]["E8"]
    rare = sum(df < 2 for df in t1.df.values())
    common = sorted((t for t, df in t1.df.items() if df / t1.n_docs > 0.85), key=lambda t: -t1.df[t])
    used = {t for terms in data["terms"][BEST].values() for t in terms}
    affected = sum(
        any(t in t1.df and t not in t2.df for t in terms) for terms in data["terms"][BEST].values()
    )
    return [
        "### Chọn term: T1 và T2",
        "",
        "| Thống kê | Giá trị |",
        "|---|---:|",
        f"| Số term T1 | {len(t1.df)} |",
        f"| Số term T2 | {len(t2.df)} |",
        f"| Term bị bỏ vì DF = 1 | {rare} |",
        f"| Term bị bỏ vì DF/N > 0,85 | {len(common)} |",
        f"| Term của query bị T2 bỏ | {len([t for t in used if t in t1.df and t not in t2.df])} |",
        f"| Query có ít nhất một term bị T2 bỏ | {affected} |",
        "",
        *(["Term quá phổ biến bị bỏ: " + ", ".join(f"`{t}`" for t in common[:10]), ""] if common else []),
    ]


def model_section(data):
    best, base = data["ap"][BEST], data["ap"][BASELINE]
    gaps = {q: best[q] - base[q] for q in best}
    up = min(gaps, key=lambda q: (-gaps[q], int(q)))
    down = min(gaps, key=lambda q: (gaps[q], int(q)))
    return [
        "### Xếp hạng: TF-IDF và BM25 (cùng T1)",
        "",
        f"- BM25 tốt hơn ở {sum(g > 1e-12 for g in gaps.values())} query, kém hơn ở "
        f"{sum(g < -1e-12 for g in gaps.values())} query, bằng nhau ở {sum(abs(g) <= 1e-12 for g in gaps.values())} query.",
        f"- BM25 hơn nhiều nhất: query {up}, AP {base[up]:.4f} → {best[up]:.4f}. _{clean(data['queries'][up])}_",
        f"- BM25 thua nhiều nhất: query {down}, AP {base[down]:.4f} → {best[down]:.4f}. _{clean(data['queries'][down])}_",
        "",
    ]


def phrase_section(dataset, data):
    index = data["index"][BEST]
    phrase, reverse = PHRASES[dataset]
    both = boolean_and(index, preprocess_t1(phrase))
    found, wrong = phrase_query(index, phrase), phrase_query(index, reverse)
    lines = [
        "### Phrase query bằng PII",
        "",
        "| Truy vấn | Số tài liệu |",
        "|---|---:|",
        f"| `{phrase}` dạng AND (không xét vị trí) | {len(both)} |",
        f"| \"{phrase}\" dạng cụm từ | {len(found)} |",
        f"| \"{reverse}\" (đảo thứ tự) | {len(wrong)} |",
        "",
    ]
    pattern = re.compile(r"\s+".join(map(re.escape, phrase.split())), re.IGNORECASE)
    for doc_id in found:
        text = " ".join(doc_text(data["docs"][doc_id], dataset).split())
        match = pattern.search(text)
        if match:
            start, end = max(0, match.start() - 80), min(len(text), match.end() + 80)
            lines += [f"Câu có thật trong tài liệu {doc_id}:", "", f"> …{clean(text[start:end])}…", ""]
            break
    separate = sorted(set(both) - set(found))
    if separate:
        doc_id = separate[0]
        lines += [
            f"Tài liệu {doc_id} (_{clean(data['docs'][doc_id].title, 90)}_) có đủ các từ nhưng không đứng liền nhau, "
            "nên AND trả về còn phrase query thì không.", "",
        ]
    return lines


def build_report(datasets, index_dir, n):
    lines = [
        "# Ngày 8 — Phân tích lỗi và ví dụ thực tế",
        "",
        f"- Phân tích trên cấu hình tốt nhất {CODES[BEST]} ({BEST}, thứ hạng giống E2) và so với {CODES[BASELINE]}.",
        f"- Mỗi bộ dữ liệu lấy {n} query có AP@100 cao nhất và {n} query thấp nhất. Khi bằng nhau, ưu tiên query "
        "có chênh lệch với TF-IDF lớn hơn, rồi tới ID nhỏ hơn.",
        "",
    ]
    for dataset in datasets:
        data = run_dataset(dataset, index_dir)
        good, bad = select_queries(data, n)
        lines += [f"## {'Cranfield' if dataset == 'cranfield' else 'LitSearch'}", ""]
        lines += term_selection_section(data) + model_section(data) + phrase_section(dataset, data)
        for title, chosen in (("Query tốt", good), ("Query xấu", bad)):
            lines += [f"### {title}", ""]
            for qid in chosen:
                lines += query_section(dataset, data, qid)
        del data
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", default="indexes")
    parser.add_argument("--dataset", choices=LOADERS, nargs="+", default=list(LOADERS))
    parser.add_argument("--n", type=int, default=3, help="good and bad queries per dataset (3-5)")
    parser.add_argument("--out", type=Path, default=Path("reports/day8_error_analysis.md"))
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    report = build_report(args.dataset, args.index_dir, args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
