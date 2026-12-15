"""ResearchLens Streamlit Search Demo."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st

REPO_ROOT = Path(os.environ.get("RESEARCHLENS_ROOT") or Path(__file__).resolve().parent.parent)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ingestion.schema import read_queries_jsonl
from retrieval.engine import SearchEngine


def load_best_defaults() -> dict[str, dict[str, str]]:
    """Load best configuration per dataset from main_run if available."""
    fallback = {
        "cranfield": {"term_strategy": "T1", "index_type": "II", "ranker": "bm25"},
        "litsearch": {"term_strategy": "T1", "index_type": "II", "ranker": "bm25"},
    }
    for run_name in ("issue1_run", "main_run"):
        best_path = REPO_ROOT / "artifacts" / run_name / "best_configs.json"
        if best_path.exists():
            break
    else:
        return fallback
    try:
        data = json.loads(best_path.read_text(encoding="utf-8"))
        for ds, row in data.items():
            fallback[ds] = {
                "term_strategy": str(row.get("term_strategy", "T1")),
                "index_type": str(row.get("index_type", "II")),
                "ranker": str(row.get("ranker", "bm25")),
            }
    except Exception:
        pass
    return fallback


@st.cache_resource
def get_search_engine(root_dir: str) -> SearchEngine:
    root = Path(root_dir)
    return SearchEngine(
        processed_dir=root / "data" / "processed",
        indexes_dir=root / "indexes",
    )


@st.cache_data
def get_sample_queries(dataset: str, root_dir: str, limit: int = 12) -> list[tuple[str, str]]:
    q_path = Path(root_dir) / "data" / "evaluation" / dataset / "queries.jsonl"
    if not q_path.exists():
        return []
    queries = read_queries_jsonl(q_path)
    return [(q.query_id, q.text) for q in queries[:limit]]


def main() -> None:
    st.set_page_config(
        page_title="ResearchLens — Scientific IR Demo",
        page_icon="🔬",
        layout="wide",
    )

    st.title("ResearchLens — Scientific Literature Retrieval")
    st.caption(
        "Compare Term Selection (T1 vs T2), Index Structures (II vs PII), and Ranking Models (TF-IDF vs BM25, plus Boolean & Phrase)."
    )

    defaults = load_best_defaults()

    with st.sidebar:
        st.header("Configuration")
        dataset = st.selectbox("Dataset", ["cranfield", "litsearch"], index=0, key="ds_select")
        ds_def = defaults.get(dataset, {"term_strategy": "T1", "index_type": "II", "ranker": "bm25"})

        strat_options = ["T1", "T2"]
        idx_options = ["II", "PII"]
        ranker_options = ["bm25", "tfidf", "boolean", "phrase"]

        term_strategy = st.selectbox(
            "Term Selection",
            strat_options,
            index=strat_options.index(ds_def["term_strategy"]) if ds_def["term_strategy"] in strat_options else 0,
            key="strat_select",
            help="T1: Stopword removal + Porter stemming. T2: T1 + DF filtering (min_df=2, max_df_ratio=0.95).",
        )
        index_type = st.selectbox(
            "Index Structure",
            idx_options,
            index=idx_options.index(ds_def["index_type"]) if ds_def["index_type"] in idx_options else 0,
            key="idx_select",
            help="II: Inverted Index (doc_id, tf). PII: Positional Inverted Index (+ pre-filter offsets).",
        )
        ranker = st.selectbox(
            "Retrieval / Ranking Mode",
            ranker_options,
            index=ranker_options.index(ds_def["ranker"]) if ds_def["ranker"] in ranker_options else 0,
            key="ranker_select",
        )
        top_k = st.slider("Top-K Results", min_value=5, max_value=25, value=10, step=5)
        show_explain = st.checkbox("Show per-term score contributions", value=True)

        st.divider()
        st.markdown(
            f"**Default best for `{dataset}`**: `{ds_def['term_strategy']} / {ds_def['index_type']} / {ds_def['ranker']}`"
        )

    samples = get_sample_queries(dataset, str(REPO_ROOT))
    sample_labels = ["(Custom query)"] + [f"[{qid}] {qt[:85]}" for qid, qt in samples]
    chosen_sample = st.selectbox("Quick sample query (optional)", sample_labels, key=f"sample_{dataset}")
    initial_query = ""
    if chosen_sample != "(Custom query)":
        idx_s = sample_labels.index(chosen_sample) - 1
        initial_query = samples[idx_s][1]

    with st.form("search_form"):
        query_text = st.text_input(
            "Enter search query (or Boolean expression like `wing AND flow`, or phrase for PII):",
            value=initial_query,
            placeholder="e.g., neural retrieval models",
        )
        submitted = st.form_submit_button("Search", type="primary")

    if not submitted and not initial_query:
        st.info("Enter a query above or choose a sample query from the dropdown, then click **Search**.")
        return

    if not query_text.strip():
        st.warning("Please enter a non-empty query.")
        return

    engine = get_search_engine(str(REPO_ROOT))
    try:
        resp = engine.search(
            dataset=dataset,
            term_strategy=term_strategy,
            index_type=index_type,
            ranker=ranker,
            query=query_text,
            top_k=top_k,
            explain=show_explain,
        )
    except FileNotFoundError:
        st.error(
            f"Index or processed corpus for `{dataset}/{term_strategy}/{index_type}` is not built yet. "
            "Run `python scripts/download_datasets.py` and `python scripts/build_index.py` first."
        )
        return
    except Exception as exc:
        st.error(f"Search failed: {exc}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", resp.dataset)
    c2.metric("Pipeline", f"{resp.term_strategy} / {resp.index_type} / {resp.ranker.upper()}")
    c3.metric("Query Latency", f"{resp.latency_ms:.3f} ms")
    c4.metric("Results Returned", len(resp.hits))

    st.caption(f"Processed query terms: `{resp.processed_terms}`")

    if resp.phrase_info is not None and not resp.phrase_info.supported:
        st.warning(f"Phrase Search Unsupported: {resp.phrase_info.reason}")
        return

    if resp.phrase_info is not None:
        st.info(f"Phrase Match Info: {resp.phrase_info.reason}")

    if not resp.hits:
        st.warning("No matching documents found for this query and configuration.")
        return

    for hit in resp.hits:
        with st.container(border=True):
            header_cols = st.columns([6, 1.5])
            title_display = hit.title if hit.title else f"Document {hit.doc_id}"
            header_cols[0].markdown(f"**#{hit.rank} — {title_display}** (`doc_id: {hit.doc_id}`)")
            header_cols[1].markdown(f"**Score:** `{hit.score:.6f}`")
            snippet = hit.text[:500] + ("..." if len(hit.text) > 500 else "")
            if snippet:
                st.write(snippet)
            if show_explain and hit.term_contributions:
                contrib_str = ", ".join(
                    f"`{t}`: {v:.4f}"
                    for t, v in sorted(hit.term_contributions.items(), key=lambda x: -x[1])
                )
                st.caption(f"Term contributions: {contrib_str}")


if __name__ == "__main__":
    main()
