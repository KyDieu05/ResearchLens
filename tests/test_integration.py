"""End-to-end integration tests across all 8 configurations on synthetic corpus."""

import math
from pathlib import Path

from indexing.index_manager import build_and_save_index, prepare_corpus_terms
from ingestion.schema import Document, write_documents_jsonl
from retrieval.engine import SearchEngine


def test_all_eight_configurations_end_to_end(tmp_path: Path) -> None:
    docs = [
        Document("d1", "Wing Lift", "aerodynamics of wing lift and drag"),
        Document("d2", "Wing Flow", "supersonic wing flow and shock wave"),
        Document("d3", "Heat Transfer", "boundary layer heat transfer analysis"),
        Document("d4", "Rare Term", "wing xyzunique analysis"),
    ]
    processed_dir = tmp_path / "processed"
    indexes_dir = tmp_path / "indexes"
    write_documents_jsonl(docs, processed_dir / "toy" / "documents.jsonl")

    for strat, min_df in [("T1", 1), ("T2", 2)]:
        proc, sel, _ = prepare_corpus_terms(
            "toy", strat, docs, min_df=min_df, max_df_ratio=0.95, indexes_dir=indexes_dir
        )
        for idx_type in ["II", "PII"]:
            build_and_save_index(
                "toy", strat, idx_type, proc, sel, "fp-toy", {"strat": strat}, indexes_dir
            )

    engine = SearchEngine(processed_dir=processed_dir, indexes_dir=indexes_dir)

    for strat in ["T1", "T2"]:
        for ranker in ["tfidf", "bm25"]:
            res_ii = engine.search("toy", strat, "II", ranker, "wing flow", top_k=10, explain=True)
            res_pii = engine.search("toy", strat, "PII", ranker, "wing flow", top_k=10, explain=True)
            assert len(res_ii.hits) == len(res_pii.hits) > 0
            for h1, h2 in zip(res_ii.hits, res_pii.hits):
                assert h1.doc_id == h2.doc_id
                assert math.isclose(h1.score, h2.score, rel_tol=1e-12, abs_tol=1e-12)

    # Boolean and Phrase through SearchEngine
    b_res = engine.search("toy", "T1", "II", "boolean", "wing AND flow")
    assert [h.doc_id for h in b_res.hits] == ["d2"]

    p_ii = engine.search("toy", "T1", "II", "phrase", "wing flow")
    assert p_ii.phrase_info is not None and p_ii.phrase_info.supported is False

    p_pii = engine.search("toy", "T1", "PII", "phrase", "wing flow")
    assert p_pii.phrase_info is not None and p_pii.phrase_info.supported is True
    assert [h.doc_id for h in p_pii.hits] == ["d2"]
