"""Kiểm tra giao diện demo trên Cranfield. Cần index đã tạo trong indexes/."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import app
from researchlens.experiments import CONFIGS
from researchlens.loaders import load

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "indexes" / "cranfield_t2_pii.json").is_file(), reason="chưa có index"
)


def start():
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not page.exception
    return page


def metric(page, label):
    return next(m.value for m in page.metric if m.label == label)


@pytest.mark.parametrize("code", CONFIGS)
def test_scores_match_experiment_ranker(code):
    """Ranker dựng sẵn cho mọi term phải cho đúng điểm của ranker dùng trong thí nghiệm."""
    config = CONFIGS[code]
    _, index = config.load_index(ROOT / "indexes", "cranfield")
    for query in load("cranfield")[1][:20]:
        terms = config.query_terms(query.text, index)
        expected = config.ranker(index, terms).rank(terms)
        assert app.run_search("cranfield", code, app.RANKED, query.text)[1] == expected


def test_default_page_shows_ten_results():
    page = start()
    assert metric(page, "Cấu hình") == "E2"
    assert sum(m.value.startswith("Điểm") for m in page.markdown) == 10


def test_switching_configuration():
    page = start()
    page.radio(key="term").set_value("T2: T1 + lọc theo DF")
    page.radio(key="index").set_value("PII: Positional Inverted Index")
    page.radio(key="model").set_value("TF-IDF").run()
    assert not page.exception
    assert metric(page, "Cấu hình") == "E7"


def test_phrase_needs_positions():
    page = start()
    page.radio(key="mode").set_value(app.PHRASE).run()
    assert "PII" in page.warning[0].value
    page.radio(key="index").set_value("PII: Positional Inverted Index")
    page.selectbox(key="sample_cranfield").set_value(app.CUSTOM).run()
    page.text_input[0].set_value("boundary layer").run()
    assert not page.exception
    assert metric(page, "Số kết quả") == "366"


def test_phrase_on_t2_reports_missing_term():
    page = start()
    page.radio(key="mode").set_value(app.PHRASE)
    page.radio(key="term").set_value("T2: T1 + lọc theo DF")
    page.radio(key="index").set_value("PII: Positional Inverted Index")
    page.selectbox(key="sample_cranfield").set_value(app.CUSTOM).run()
    page.text_input[0].set_value("aileron buzz").run()
    assert not page.exception
    assert "buzz" in page.warning[0].value


@pytest.mark.parametrize("query", ["", "   ", "the of and", "zzzzqqqq", "$x$ **a** [b](c)"])
def test_odd_queries_do_not_crash(query):
    page = start()
    page.selectbox(key="sample_cranfield").set_value(app.CUSTOM).run()
    page.text_input[0].set_value(query).run()
    assert not page.exception


def test_sample_queries_keep_their_words():
    page = start()
    assert "models of heated" in page.text_input[0].value
