"""Ngày 9: giao diện demo tìm kiếm.

Chạy tại thư mục gốc của dự án:
    streamlit run app.py
"""

import json
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from researchlens.boolean import boolean_and, boolean_or, phrase_query
from researchlens.evaluation import relevant_docs_by_query
from researchlens.experiments import CONFIGS
from researchlens.indexing import index_path
from researchlens.loaders import load
from researchlens.preprocess import preprocess_t1
from researchlens.ranking import BM25_B, BM25_K1
from researchlens.search import explain

ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "indexes"
REPORTS = ROOT / "reports"
DATASETS = {"Cranfield": "cranfield", "LitSearch": "litsearch"}
TERM_OPTIONS = {"T1: bỏ stopword + stemming": False, "T2: T1 + lọc theo DF": True}
INDEX_OPTIONS = {"II: Inverted Index": False, "PII: Positional Inverted Index": True}
RANKED, AND, OR, PHRASE = "Xếp hạng", "Boolean AND", "Boolean OR", "Cụm từ"
TOP_K = 10
CUSTOM = "Tự nhập truy vấn"


def config_code(use_t2, positional, model):
    """Mã E1–E8 ứng với lựa chọn trên giao diện."""
    return next(
        code for code, c in CONFIGS.items()
        if (c.use_t2, c.positional, c.model) == (use_t2, positional, model)
    )


@st.cache_resource(show_spinner="Đang đọc dữ liệu…")
def get_dataset(dataset):
    docs, queries, qrels = load(dataset)
    return {d.doc_id: d for d in docs}, queries, relevant_docs_by_query(qrels, dataset)


# Index LitSearch chiếm nhiều RAM nên chỉ giữ hai index và hai ranker gần nhất.
@st.cache_resource(show_spinner="Đang đọc index…", max_entries=2)
def get_index(dataset, use_t2, positional):
    return CONFIGS[config_code(use_t2, positional, "BM25")].load_index(INDEX_DIR, dataset)[1]


@st.cache_resource(show_spinner="Đang chuẩn bị mô hình xếp hạng…", max_entries=2)
def get_ranker(dataset, code):
    config = CONFIGS[code]
    index = get_index(dataset, config.use_t2, config.positional)
    return config.ranker(index, index.df)


def escape_markdown(text):
    """Tiêu đề là dữ liệu, không để ký tự đặc biệt biến thành định dạng."""
    return re.sub(r"([\\`*_{}\[\]()#+!|$<>~:-])", r"\\\1", text)


def run_search(dataset, code, mode, query):
    """Trả về (terms, hits, thời gian ms). Boolean và cụm từ có điểm None."""
    config = CONFIGS[code]
    index = get_index(dataset, config.use_t2, config.positional)
    ranker = get_ranker(dataset, code) if mode == RANKED else None
    start = time.perf_counter()
    terms = config.query_terms(query, index)
    if mode == RANKED:
        hits = ranker.rank(terms)
    else:
        if mode == PHRASE:
            found = phrase_query(index, query)
        else:
            found = (boolean_and if mode == AND else boolean_or)(index, terms)
        hits = [(doc_id, None) for doc_id in found]
    elapsed = (time.perf_counter() - start) * 1000
    return terms, hits, elapsed


def term_table(query, index, use_t2):
    """Term của truy vấn sau T1, DF và lý do bị bỏ nếu có."""
    rows = []
    for term in dict.fromkeys(preprocess_t1(query)):
        df = index.df.get(term, 0)
        if df:
            status = "dùng"
        else:
            status = "bị T2 lọc hoặc không có trong ngữ liệu" if use_t2 else "không có trong ngữ liệu"
        rows.append({"Term": term, "DF": df, "Trạng thái": status})
    return pd.DataFrame(rows, columns=["Term", "DF", "Trạng thái"])


def show_results(dataset, code, mode, query, relevant):
    config = CONFIGS[code]
    if mode == PHRASE and not config.positional:
        st.warning("Index II không lưu vị trí nên không xác nhận được cụm từ. Hãy chọn PII ở thanh bên.")
        return
    docs = get_dataset(dataset)[0]
    index = get_index(dataset, config.use_t2, config.positional)
    try:
        terms, hits, elapsed = run_search(dataset, code, mode, query)
    except ValueError as error:  # index T2 thiếu term của cụm từ
        st.warning(str(error))
        return

    top = hits[:TOP_K]
    columns = st.columns(4)
    columns[0].metric("Cấu hình", code if mode == RANKED else mode)
    columns[1].metric("Thời gian truy vấn", f"{elapsed:.1f} ms")
    columns[2].metric("Số kết quả", f"{len(hits)}", help="Chế độ xếp hạng trả tối đa 100 tài liệu.")
    if relevant is None:
        columns[3].metric("Liên quan trong top 10", "—", help="Chỉ có khi chọn truy vấn mẫu.")
    else:
        found = sum(doc_id in relevant for doc_id, _ in top)
        columns[3].metric("Liên quan trong top 10", f"{found} / {len(relevant)}")

    with st.expander("Term của truy vấn"):
        st.dataframe(term_table(query, index, config.use_t2), hide_index=True, width="stretch")
    if not hits:
        st.info("Không tìm thấy tài liệu phù hợp.")
        return

    parts = explain(index, get_ranker(dataset, code), config.model, terms, top) if mode == RANKED else {}
    for rank, (doc_id, score) in enumerate(top, start=1):
        doc = docs[doc_id]
        title = " ".join((doc.title or "").split()) or "(không có tiêu đề)"
        abstract = " ".join((doc.text or "").split()) or "(không có tóm tắt)"
        with st.container(border=True):
            left, right = st.columns([6, 1])
            left.markdown(f"**{rank}. {escape_markdown(title)}**")
            if score is not None:
                value = f"{score:.2f}" if config.model == "BM25" else f"{score:.4f}"
                right.markdown(f"Điểm  \n**{value}**")
            note = f"ID {doc_id}"
            if relevant is not None:
                note += " · liên quan theo đáp án" if doc_id in relevant else " · không có trong đáp án"
            left.caption(note)
            left.text(abstract if len(abstract) <= 350 else abstract[:350].rstrip() + "…")
            if len(abstract) > 350 or score is not None:
                with st.expander("Chi tiết"):
                    if score is not None:
                        used = sorted(((t, v) for t, v in parts[doc_id].items() if v > 0), key=lambda x: -x[1])
                        st.dataframe(
                            pd.DataFrame(used, columns=["Term", "Đóng góp vào điểm"]),
                            hide_index=True, width="stretch",
                        )
                    st.text(abstract)


def search_tab(dataset, code, mode):
    _, queries, qrels = get_dataset(dataset)
    # Truy vấn Cranfield có ký tự xuống dòng, ô nhập một dòng sẽ làm dính chữ.
    texts = {q.query_id: " ".join(q.text.split()) for q in queries}
    choice = st.selectbox(
        "Truy vấn mẫu", [CUSTOM, *texts],
        index=1, key=f"sample_{dataset}",
        format_func=lambda qid: qid if qid == CUSTOM else f"{qid}. {texts[qid]}",
    )
    query = st.text_input("Truy vấn", value=texts.get(choice, ""), key=f"query_{dataset}_{choice}")
    if not query.strip():
        st.info("Nhập truy vấn rồi nhấn Enter.")
        return
    # Sửa nội dung truy vấn mẫu thì đáp án không còn áp dụng.
    relevant = qrels.get(choice, set()) if query == texts.get(choice) else None
    show_results(dataset, code, mode, query, relevant)


def metrics_table(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    names = {"map_at_100": "MAP@100", "mrr": "MRR@100", "ndcg_at_10": "nDCG@10",
             "p_at_10": "P@10", "r_at_10": "R@10", "f1_at_10": "F1@10"}
    rows = [
        {"Mã": code, "Term": c["preprocessing"], "Index": c["index_type"], "Mô hình": c["model"],
         **{label: c["metrics"][key] for key, label in names.items()}}
        for code, c in data["configurations"].items()
    ]
    return pd.DataFrame(rows)


def results_tab(dataset, code):
    path = REPORTS / {"cranfield": "day6_cranfield.json", "litsearch": "day7_litsearch.json"}[dataset]
    if not path.is_file():
        st.info(f"Chưa có {path.name}.")
        return
    table = metrics_table(path)
    st.dataframe(
        table.style.format(precision=4)
        .highlight_max(subset=table.columns[4:], props="background-color: #cfe3d4; color: #1b2733")
        .apply(lambda row: ["font-weight: bold" if row["Mã"] == code else ""] * len(row), axis=1),
        hide_index=True, width="stretch",
    )
    st.caption(f"Ô tô màu là giá trị cao nhất mỗi cột. Dòng in đậm là cấu hình đang chọn ({code}).")
    chart = table[table["Index"] == "II"].assign(**{"Cấu hình": lambda t: t["Term"] + " + " + t["Mô hình"]})
    st.bar_chart(chart, x="Cấu hình", y="MAP@100", horizontal=True)
    st.caption("PII cho cùng thứ hạng với II nên biểu đồ chỉ vẽ II.")


def main():
    st.set_page_config(page_title="ResearchLens", layout="wide")
    st.title("ResearchLens")
    st.caption("Tìm kiếm tài liệu khoa học bằng TF-IDF và BM25")

    with st.sidebar:
        st.header("Cấu hình")
        dataset = DATASETS[st.selectbox("Bộ dữ liệu", DATASETS, key="dataset")]
        use_t2 = TERM_OPTIONS[st.radio("Chọn term", TERM_OPTIONS, key="term")]
        positional = INDEX_OPTIONS[st.radio("Chỉ mục", INDEX_OPTIONS, key="index")]
        mode = st.radio("Kiểu truy vấn", [RANKED, AND, OR, PHRASE], key="mode")
        model = st.radio("Mô hình", ["BM25", "TF-IDF"], key="model", disabled=mode != RANKED)
        code = config_code(use_t2, positional, model)
        if mode == RANKED:
            detail = f" · k1 = {BM25_K1}, b = {BM25_B}" if model == "BM25" else ""
            st.info(f"Đang dùng **{code}**: {'T2' if use_t2 else 'T1'} · {'PII' if positional else 'II'} · {model}{detail}")

    path = index_path(INDEX_DIR, dataset, use_t2, positional)
    if not path.is_file():
        st.error(f"Chưa có {path.name}. Tạo index bằng lệnh: "
                 "`python -m researchlens.index_stats --reps 1 --skip-demo`")
        st.stop()

    search, results = st.tabs(["Tìm kiếm", "Kết quả thực nghiệm"])
    with search:
        search_tab(dataset, code, mode)
    with results:
        results_tab(dataset, code)


if __name__ == "__main__":
    main()
