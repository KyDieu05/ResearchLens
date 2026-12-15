"""Smoke test for Streamlit frontend using Streamlit AppTest on synthetic fixture."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from indexing.index_manager import build_and_save_index, prepare_corpus_terms
from ingestion.schema import Document, Query, write_documents_jsonl, write_queries_jsonl


def test_streamlit_app_smoke(tmp_path: Path, monkeypatch) -> None:
    docs = [
        Document("d1", "Wing Slipstream", "aerodynamics of wing slipstream"),
        Document("d2", "Heat Layer", "boundary layer heat transfer"),
    ]
    queries = [Query("q1", "wing slipstream")]
    proc_dir = tmp_path / "data" / "processed"
    eval_dir = tmp_path / "data" / "evaluation"
    idx_dir = tmp_path / "indexes"

    write_documents_jsonl(docs, proc_dir / "cranfield" / "documents.jsonl")
    write_queries_jsonl(queries, eval_dir / "cranfield" / "queries.jsonl")

    for strat in ["T1", "T2"]:
        proc, sel, _ = prepare_corpus_terms("cranfield", strat, docs, indexes_dir=idx_dir)
        for itype in ["II", "PII"]:
            build_and_save_index("cranfield", strat, itype, proc, sel, "fp", {}, idx_dir)

    monkeypatch.setenv("RESEARCHLENS_ROOT", str(tmp_path))

    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=15)
    assert not at.exception
    at.text_input[0].set_value("wing slipstream")
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert any("Wing Slipstream" in m.value for m in at.markdown)
