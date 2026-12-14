# ResearchLens

## Current Research Scope: Classical Information Retrieval

The initial ResearchLens research milestone focuses on reproducible retrieval
experiments over the Cranfield and LitSearch collections. It compares two term
selection methods, TF-IDF and BM25 ranking, and inverted versus positional
inverted indexes. Evaluation is planned with Precision, Recall, F1, AP, MAP,
MRR, and nDCG. The existing assistant-oriented components below are retained,
but are outside this milestone.

### Project setup

Use Python 3.11 or newer in a virtual environment, then install the current
IR dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

Download the NLTK resources used by tokenization and stopword removal:

```powershell
python scripts/setup_nltk.py
```

The setup is safe to rerun. It does not download resources during preprocessing calls.

Build T1 and T2 vocabularies for the processed Cranfield and LitSearch bundles:

```powershell
python scripts/preprocess_datasets.py
```

The generated artifacts are written below `data/processed/<dataset>/vocabulary/T1`
and `data/processed/<dataset>/vocabulary/T2`. T1 keeps every processed Porter
stem; T2 applies `min_df=2` and `max_df_ratio=0.85`. The preprocessed T1 token
stream is also written to
`data/processed/<dataset>/document_tokens/T1.jsonl` for index construction; it
has one `{"doc_id": "...", "tokens": [...]}` record per document, including
documents with no tokens.

### Index construction and results

Build all four index configurations for both datasets:

```powershell
python scripts/build_index.py
```

Build one dataset/configuration independently:

```powershell
python scripts/build_index.py --dataset litsearch --configuration T2-PII
```

Index artifacts are saved under `data/indexes/<dataset>/<configuration>/` using
`postings.jsonl`, `term_stats.json`, `document_stats.json`, and `metadata.json`.
The following full-corpus builds passed round-trip and source-derived
validation, including T2 filtering and original-position checks for PII.

| Dataset/configuration | Documents | Vocabulary | Total terms | Total postings | Avg. doc length | Empty docs | Build (s) | Save (s) | Load (s) | Artifact size (bytes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cranfield T1-II | 1,400 | 4,292 | 128,876 | 83,873 | 92.054286 | 2 | 0.249 | 1.128 | 0.468 | 4,164,824 |
| Cranfield T1-PII | 1,400 | 4,292 | 128,876 | 83,873 | 92.054286 | 2 | 0.485 | 1.465 | 0.678 | 5,946,663 |
| Cranfield T2-II | 1,400 | 2,734 | 127,054 | 82,315 | 90.752857 | 2 | 0.216 | 1.289 | 0.768 | 3,983,574 |
| Cranfield T2-PII | 1,400 | 2,734 | 127,054 | 82,315 | 90.752857 | 2 | 0.464 | 1.376 | 0.674 | 5,734,582 |
| LitSearch T1-II | 64,183 | 91,248 | 5,571,324 | 3,684,452 | 86.803733 | 6,213 | 17.276 | 53.253 | 23.056 | 194,975,940 |
| LitSearch T1-PII | 64,183 | 91,248 | 5,571,324 | 3,684,452 | 86.803733 | 6,213 | 61.282 | 93.975 | 32.703 | 272,883,918 |
| LitSearch T2-II | 64,183 | 30,908 | 5,489,764 | 3,624,112 | 85.532992 | 6,225 | 13.251 | 40.694 | 20.217 | 187,155,915 |
| LitSearch T2-PII | 64,183 | 30,908 | 5,489,764 | 3,624,112 | 85.532992 | 6,225 | 22.853 | 63.425 | 32.656 | 263,812,067 |

Dataset files and experiment outputs are not included. Place authorized
Cranfield and LitSearch source data under `data/raw/`; do not commit large
datasets or generated indexes.

## Existing Assistant Components (Retained, Outside This Milestone)

**A Trustworthy Academic Research Assistant Powered by Hybrid Information Retrieval and RAG.**

ResearchLens is an AI-powered academic research assistant designed to help users
discover, retrieve, understand, and verify information from scientific literature
in Computer Science, Artificial Intelligence, and Information Technology.

The system combines traditional Information Retrieval methods, semantic search,
Retrieval-Augmented Generation (RAG), and claim-level verification to provide
evidence-grounded answers with traceable academic citations.

## Key Features

- Academic paper collection and processing.
- Boolean Retrieval, TF-IDF, and BM25.
- Dense Semantic Retrieval.
- Hybrid Retrieval with Reciprocal Rank Fusion.
- Cross-Encoder Reranking.
- Retrieval-Augmented Generation.
- Evidence-grounded citations.
- Claim-level verification inspired by Truth Reader.
- Retrieval and RAG evaluation.

## System Architecture

```text
Academic Papers
      |
      v
Data Ingestion & Processing
      |
      v
Information Retrieval
  |       |       |
 BM25   Dense   Hybrid
      |
      v
    Reranking
      |
      v
  RAG Generation
      |
      v
 Truth Verification
      |
      v
 Evidence-Grounded Answer
```

Inverted Index được lựa chọn vì truy vấn thông tin trong hệ thống IR thường bắt đầu từ các term trong query và cần tìm những document chứa các term đó. Việc ánh xạ term sang danh sách document cho phép truy cập trực tiếp vào các document liên quan, thay vì quét toàn bộ corpus cho mỗi truy vấn. Cấu trúc này cũng cung cấp nền tảng để tính TF, DF, IDF và triển khai các mô hình xếp hạng như TF-IDF và BM25.

PII lưu thêm thông tin vị trí nhằm hỗ trợ truy vấn cụm từ và truy vấn phụ thuộc thứ tự. Đổi lại, nó cần thêm bộ nhớ và chi phí xây dựng index. Vì vậy, so sánh II và PII không chỉ dựa trên MAP mà còn cần xem xét kích thước index, thời gian xây dựng và khả năng xử lý phrase query.