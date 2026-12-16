import argparse
import statistics
import time

from .boolean import boolean_and, boolean_or, phrase_query
from .indexing import index_documents, index_path, load_index, save_index
from .loaders import load
from .preprocess import preprocess_t1


def measure_index(dataset, use_t2, positional, reps=5, index_dir="indexes", docs=None):
    if docs is None:
        docs, _, _ = load(dataset)
    build_times = []
    save_times = []
    idx = None
    path = index_path(index_dir, dataset, use_t2, positional)
    for _ in range(reps):
        t0 = time.perf_counter()
        idx = index_documents(docs, dataset, use_t2=use_t2, positional=positional)
        build_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        save_index(idx, path)
        save_times.append(time.perf_counter() - t0)
    build_s = statistics.median(build_times[1:] or build_times)
    save_s = statistics.median(save_times[1:] or save_times)
    size_mb = path.stat().st_size / 1e6
    t0 = time.perf_counter()
    idx2 = load_index(path)
    load_s = time.perf_counter() - t0
    assert idx2.postings == idx.postings
    return {
        "dataset": dataset,
        "t2": use_t2,
        "positional": positional,
        "runs": reps,
        "warmup_runs_discarded": int(reps > 1),
        "build_s_median": round(build_s, 2),
        "save_s_median": round(save_s, 2),
        "load_s": round(load_s, 2),
        "size_mb": round(size_mb, 2),
        "n_terms": len(idx.postings),
        "n_docs": idx.n_docs,
        "avgdl": round(idx.avgdl, 1),
    }


def demo_queries():
    """Run sample AND/OR/phrase queries on both datasets, print results."""
    for dataset in ("cranfield", "litsearch"):
        docs, queries, _ = load(dataset)
        idx = index_documents(docs, dataset, use_t2=False, positional=True)
        if dataset == "cranfield":
            terms = preprocess_t1("boundary layer")
            phrase = "boundary layer"
            wrong = "layer boundary"
        else:
            terms = preprocess_t1("knowledge distillation")
            phrase = "knowledge distillation"
            wrong = "distillation knowledge"
        and_docs = boolean_and(idx, terms)
        or_docs = boolean_or(idx, terms)
        ph_docs = phrase_query(idx, phrase)
        wrong_docs = phrase_query(idx, wrong)
        print(f"\n[{dataset}] terms={terms}")
        print(f"  AND: {len(and_docs)} docs, e.g. {and_docs[:5]}")
        print(f"  OR : {len(or_docs)} docs, e.g. {or_docs[:5]}")
        print(f"  phrase '{phrase}': {len(ph_docs)} docs, e.g. {ph_docs[:5]}")
        print(f"  phrase '{wrong}' (wrong order): {len(wrong_docs)} docs")
        nonpos = index_documents(docs, dataset, use_t2=False, positional=False)
        try:
            phrase_query(nonpos, phrase)
            print("  ERROR: phrase on II should have raised")
        except TypeError as e:
            print(f"  phrase on II correctly refused: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", default="indexes")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--skip-demo", action="store_true")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    for ds in ("cranfield", "litsearch"):
        docs, _, _ = load(ds)
        for t2 in (False, True):
            for pos in (False, True):
                print(measure_index(ds, t2, pos, args.reps, args.index_dir, docs), flush=True)
    if not args.skip_demo:
        demo_queries()


if __name__ == "__main__":
    main()
