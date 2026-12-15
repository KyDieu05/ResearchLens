# ResearchLens

Hệ thống truy xuất tài liệu khoa học (Information Retrieval) so sánh chiến lược chọn term (**T1 vs. T2**), cấu trúc chỉ mục (**Inverted Index — II vs. Positional Inverted Index — PII**), và mô hình xếp hạng (**TF-IDF + Cosine vs. Okapi BM25**, kèm **Boolean AND/OR** và **Phrase Search**) trên hai bộ ngữ liệu **Cranfield** và **LitSearch**.

## Cấu trúc Thư mục

- `ingestion/` — Schema chuẩn (`Document`, `Query`, `Qrel`), loader Cranfield (`ir_datasets`) & LitSearch (`HuggingFace`), bộ kiểm tra dữ liệu và tạo manifest SHA-256.
- `preprocessing/` — Tokenizer `[a-z0-9]+` (giữ `field_boundary_gap = 1`), stopword tiếng Anh NLTK, `PorterStemmer`, bộ chọn term `T1` & `T2` (`min_df=2, max_df_ratio=0.95`).
- `indexing/` — Giao diện chung `BaseIndex`, `InvertedIndex` (`II`) và `PositionalIndex` (`PII`), lưu/tải chỉ mục kèm kiểm tra fingerprint.
- `retrieval/` — Boolean AND/OR parser & retriever, Phrase search trên PII, `TfidfRetriever`, `BM25Retriever`, `SearchEngine`.
- `evaluation/` — `Precision`, `Recall`, `F1`, `AP@100`, `MAP@100`, `MRR@100`, `nDCG@10`, `P@10`, `R@10`, đo độ trễ/RSS/phrase accuracy và phân tích lỗi.
- `scripts/` — CLI chạy pipeline (`download_datasets.py`, `build_index.py`, `run_experiments.py`, `generate_report.py`).
- `frontend/` — Giao diện demo tương tác Streamlit (`frontend/app.py`).
- `notebooks/` — Notebook khám phá dữ liệu (`dataset_exploration.ipynb`) và phân tích kết quả (`result_analysis.ipynb`).
- `docs/` — [architecture.md](docs/architecture.md), [methodology.md](docs/methodology.md), [experiments.md](docs/experiments.md), [audit_report.md](docs/audit_report.md), [references.md](docs/references.md), [implementation_status.md](docs/implementation_status.md).

## Hướng dẫn Chạy nhanh

### 1. Cài đặt môi trường (Python 3.11+)

```bash
cp .env.example .env  # tùy chọn
uv venv --python 3.11 .venv
# Cài đúng phiên bản đã khóa (reproducible) hoặc cài từ requirements.txt:
uv pip install --python .venv/bin/python -r requirements-lock.txt
.venv/bin/python -c "import nltk; nltk.download('stopwords')"
```

### 2. Tải & Chuẩn hóa Dữ liệu

```bash
.venv/bin/python scripts/download_datasets.py
```

Sinh dữ liệu chuẩn hóa tại `data/processed/` và `data/evaluation/` (`cranfield`: 1.400 docs / 225 queries / 1.837 qrels; `litsearch`: 64.183 docs / 597 queries / 639 qrels).

### 3. Xây dựng 8 Chỉ mục (`{cranfield, litsearch} x {T1, T2} x {II, PII}`)

```bash
.venv/bin/python scripts/build_index.py
```

### 4. Chạy Unit & Integration Tests

```bash
.venv/bin/pytest -v
```

### 5. Chạy đủ 16 Thí nghiệm, Tái tạo Rankings & Xuất Báo cáo / Biểu đồ

```bash
.venv/bin/python scripts/run_experiments.py --run-id issue1_review_run --force
.venv/bin/python scripts/generate_report.py --run-id issue1_review_run
```

Kết quả chuẩn mới nhất được lưu tại `artifacts/issue1_review_run/` (cùng các bản đối chứng trước đó tại `artifacts/main_run/` và `artifacts/issue1_run/`), gồm `summary.csv`, `baseline_summary.csv`, `per_query_metrics.csv`, `index_metrics.csv`, `vocabulary_stats.csv`, `phrase_evaluation.json`, `best_configs.json`, `error_analysis.md`, `figures/*.png` (các file `artifacts/*/rankings/` sinh cục bộ không commit lên git).

### 6. Chạy Demo Streamlit

```bash
PYTHONPATH=. .venv/bin/streamlit run frontend/app.py
```

## Kết quả Tiêu biểu (`issue1_review_run`)

| Ngữ liệu | Cấu hình khuyến nghị | MAP@100 | nDCG@10 | P@10 | Độ trễ TB |
|---|---|---:|---:|---:|---:|
| **Cranfield** | `E4` (`T2 / II / BM25`) / `E8` (`T2 / PII / BM25`) | `0,3013` | `0,3057` | `0,2364` | `0,066 ms` / `0,065 ms` |
| **LitSearch** | `E4` (`T2 / II / BM25`) / `E8` (`T2 / PII / BM25`) | `0,3879` | `0,4231` | `0,0578` | `0,472 ms` / `0,492 ms` |

Xem chi tiết phân biệt *best measured* vs *practical recommendation*, cận trên `P@10` LitSearch (`0,1070`), và đối chiếu trước/sau tại [docs/experiments.md](docs/experiments.md) và [docs/audit_report.md](docs/audit_report.md).
