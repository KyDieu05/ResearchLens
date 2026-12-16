import argparse
import json
import os
import time

from .loaders import load
from .preprocess import build_t2_vocabulary, preprocess_t1, preprocess_t2, tokenize_raw


def doc_text(doc, dataset):
    if dataset == "cranfield":
        # .W content already contains the title (verified: 1397/1398 docs) — index content only
        return doc.text
    return f"{doc.title} {doc.text}" if doc.title or doc.text else ""


def query_text(query):
    return query.text


def t1_docs_for(docs, dataset):
    return {d.doc_id: preprocess_t1(doc_text(d, dataset)) for d in docs}


def report(dataset, docs, queries, qrels):
    t0 = time.time()
    t1 = t1_docs_for(docs, dataset)
    t1_time = time.time() - t0

    lengths = [len(t) for t in t1.values()]
    empty = sum(1 for n in lengths if n == 0)
    raw_counts = [len(tokenize_raw(doc_text(d, dataset))) for d in docs]
    avg_raw = sum(raw_counts) / len(raw_counts)
    avg_t1 = sum(lengths) / len(lengths)

    # vocabulary at each stage: before T1 = raw chunk types; after T1 = T1 types; after T2 = filtered
    raw_types = {t for d in docs for t in tokenize_raw(doc_text(d, dataset))}
    t1_types = {t for toks in t1.values() for t in toks}
    vocab = build_t2_vocabulary(list(t1.values()))
    total_tokens = sum(lengths)
    removed_tokens = sum(t not in vocab for tokens in t1.values() for t in tokens)
    removed_ratio = removed_tokens / total_tokens if total_tokens else 0.0
    removed_types = len(t1_types) - len(vocab)
    removed_type_ratio = removed_types / len(t1_types) if t1_types else 0.0

    print(f"== {dataset} ==")
    print(f"docs={len(docs)} queries={len(queries)} qrels={len(qrels)}")
    print(f"T1 time: {t1_time:.2f}s")
    print(f"tokens/doc raw (avg): {avg_raw:.1f}, after T1 (avg): {avg_t1:.1f}")
    print(f"length after T1: min={min(lengths)}, max={max(lengths)}")
    print(f"empty docs after T1: {empty}")
    print(f"vocabulary: before T1={len(raw_types)}, after T1={len(t1_types)}, after T2={len(vocab)}")
    print(f"T2 removed: term types {removed_types}/{len(t1_types)} ({removed_type_ratio:.1%}), "
          f"token occurrences {removed_tokens}/{total_tokens} ({removed_ratio:.2%})")

    # one real example: raw -> T1 -> T2 with DF
    sample = next((d for d in docs if len(t1[d.doc_id]) >= 5), docs[0])
    print(f"\nexample doc {sample.doc_id}:")
    print(f"  text[:120]: {doc_text(sample, dataset)[:120]!r}")
    ex_raw = tokenize_raw(doc_text(sample, dataset))
    ex_t1 = preprocess_t1(doc_text(sample, dataset))
    ex_t2 = preprocess_t2(doc_text(sample, dataset), vocab)
    print(f"  raw   ({len(ex_raw)}): {ex_raw[:12]}")
    print(f"  T1    ({len(ex_t1)}): {ex_t1[:12]}")
    print(f"  T2    ({len(ex_t2)}): {ex_t2[:12]}")
    shown = 0
    for t in ex_t1:
        status = "kept" if t in vocab else "dropped"
        print(f"  {t}: DF={vocab.get(t, 0)} ({status})")
        shown += 1
        if shown >= 6:
            break

    stats = {
        "dataset": dataset,
        "docs": len(docs),
        "queries": len(queries),
        "qrels": len(qrels),
        "avg_raw_tokens": round(avg_raw, 1),
        "avg_t1_tokens": round(avg_t1, 1),
        "empty_docs_after_t1": empty,
        "vocab_before_t1": len(raw_types),
        "vocab_after_t1": len(t1_types),
        "vocab_after_t2": len(vocab),
        "t2_removed_type_pct": round(removed_type_ratio, 4),
        "t2_removed_token_pct": round(removed_ratio, 4),
    }
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cranfield", choices=["cranfield", "litsearch"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    docs, queries, qrels = load(args.dataset)
    stats = report(args.dataset, docs, queries, qrels)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print(f"saved stats to {args.out}")


if __name__ == "__main__":
    main()
