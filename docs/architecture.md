# Kiến trúc Hệ thống ResearchLens

## 1. Tổng quan

ResearchLens là hệ thống truy xuất thông tin (Information Retrieval — IR) cho tài liệu khoa học, được thiết kế theo kiến trúc mô-đun để đánh giá có kiểm soát các chiến lược chọn thuật ngữ (`T1` vs `T2`), cấu trúc chỉ mục (`Inverted Index — II` vs `Positional Inverted Index — PII`), và mô hình xếp hạng (`TF-IDF + Cosine Similarity` vs `Okapi BM25`, kèm `Boolean AND/OR` baseline và tìm kiếm cụm từ `Phrase`) trên hai ngữ liệu **Cranfield** và **LitSearch**.

## 2. Luồng xử lý (Pipeline)

```text
Ngữ liệu gốc (ir_datasets / HuggingFace)
   │
   ▼
[ingestion/] ──► schema.py (Document, Query, Qrel)
   │             dataset_loader.py (Cranfield + LitSearch loaders)
   │             data_validator.py (kiểm tra ID trùng, orphan qrels, manifest + hashlib.file_digest)
   ▼
Dữ liệu chuẩn hóa: data/processed/<ds>/documents.jsonl, data/evaluation/<ds>/{queries.jsonl, qrels.tsv}
   │
   ▼
[preprocessing/] ──► tokenizer.py (lowercase, [a-z0-9]+, field_boundary_gap = 1)
   │                 stopwords.py (danh sách stopword tiếng Anh cố định từ NLTK)
   │                 stemmer.py (NLTK PorterStemmer)
   │                 term_selector.py (T1: stopword + stem; T2: T1 + lọc DF trên corpus)
   ▼
[indexing/] ──► base.py (BaseIndex dùng chung state & truy vấn postings/length)
   │            ├── inverted_index.py (II: build -> np.ndarray uint32 doc_idxs, tfs)
   │            ├── positional_index.py (PII: build CSR flat uint32 arrays + bisect.bisect_left)
   │            └── index_manager.py (build, lưu pickle/JSON v2.0, kiểm tra fingerprint, đo RSS/dung lượng)
   ▼
[retrieval/] ──► query_processor.py (tiền xử lý query nhất quán + parser AST Boolean)
   │             ├── boolean_retriever.py (np.intersect1d / np.union1d + PII phrase search)
   │             ├── tfidf_retriever.py (sklearn.TfidfTransformer + scipy.sparse.csc_matrix)
   │             ├── bm25_retriever.py (Okapi BM25 vectorized trên scipy.sparse.csc_matrix)
   │             ├── _ranking.py (build_tf_csc + top-k np.partition + giải thích đóng góp term)
   │             └── engine.py (SearchEngine thống nhất hỗ trợ cache)
   ▼
[evaluation/] ──► precision_recall.py, map.py, ranking_metrics.py (NumPy vectorized)
   │              index_metrics.py (latency warmup+3 lượt đo, RSS, độ chính xác phrase query)
   │              evaluator.py (tích hợp ir-measures / pytrec_eval + pandas), error_analysis.py
   ▼
[scripts/ & frontend/] ──► download_datasets.py, build_index.py, run_experiments.py,
                           generate_report.py, frontend/app.py (Streamlit)
```

## 3. Giao diện Chỉ mục & Tối ưu Bộ nhớ (`indexing/`)

Cả `InvertedIndex` và `PositionalIndex` kế thừa `BaseIndex`, cung cấp chung:
- `corpus_size`, `avg_doc_length`, `vocabulary_size`, `doc_ids`, `doc_lengths_array()`
- `doc_length(doc_id)`, `doc_length_at(doc_idx)`, `df(term)`, `postings(term)`, `postings_arrays(term)`

Để tránh phình RAM do hàng triệu object Python nhỏ lẻ, `PositionalIndex` nén danh sách vị trí theo dạng CSR (`doc_idxs`, `tfs`, `pos_indptr`, `flat_positions` đều là `np.ndarray[uint32]`) và tra cứu vị trí qua `bisect.bisect_left`. Nhờ vậy trên LitSearch (64.183 tài liệu), dung lượng đĩa của `T2/PII` giảm từ `183,7 MB` xuống `92,3 MB` và tốc độ truy vấn TF-IDF/BM25 qua `scipy.sparse.csc_matrix` đạt `~0,5 ms/query`.

## 4. Ranh giới Trường dữ liệu & Bảo toàn Vị trí (Offsets)

Hai trường `title` và `text` của tài liệu được ghép nhất quán qua mọi cấu hình:
1. Các token trong `title` nhận vị trí `0, 1, ..., len(title_tokens) - 1`.
2. Nếu `title` không rỗng, chèn khoảng trống `field_boundary_gap = 1` trước khi đánh số tiếp các token của `text`.
3. Các token bị loại bởi stopword hoặc lọc DF trong T2 được bỏ đi **nhưng không đánh số lại** vị trí của các token còn lại.

Nhờ vậy, một cụm hai từ nối giữa cuối `title` và đầu `text` sẽ có `pos2 - pos1 = 2 ≠ 1`, ngăn chặn khớp cụm từ giả xuyên qua ranh giới hai trường, đồng thời vẫn giữ nguyên khoảng cách thực tế khi có stopword ở giữa.

## 5. Lưu trữ & Kiểm tra Tính hợp lệ của Cache

Mỗi cặp `(dataset, term_strategy)` lưu chung một file `term_selector.pkl`, còn `II` và `PII` lưu riêng `meta.json` (`schema_version = "2.0"`) và `index.pkl` (`pickle` protocol 5) tại `indexes/<dataset>/<strategy>/<index_type>/`. Hàm `index_manager.load_index` luôn kiểm tra `schema_version`, `corpus_fingerprint` (SHA-256 của `documents.jsonl`) và `config` trước khi tải.
