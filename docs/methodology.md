# Phương pháp luận & Các Quyết định Thiết kế

## 1. Dữ liệu, Chính sách Trường văn bản và Sai khác so với Đặc tả Ban đầu

| Bộ dữ liệu | Nguồn & Phiên bản cố định | Số tài liệu | Số truy vấn | Số qrels | Quy tắc nhãn nhị phân | Nhãn đa mức (nDCG) |
|---|---|---:|---:|---:|---|---|
| **Cranfield** | `ir_datasets==0.6.3` (`cranfield`) | 1.400 | 225 | 1.837 | `relevance > 0` (1..4 liên quan; -1 không liên quan) | `max(0, relevance)` (`0..4`) |
| **LitSearch** | `princeton-nlp/LitSearch` (`9573fb284a1026c998df47024b888a163f0f0e25`) | 64.183 | 597 | 639 | `relevance > 0` (`1`) | `1` |

Cranfield dùng nội dung `.W` và giữ tiêu đề cho giao diện. Các ID truy vấn và qrels theo bản `ir_datasets`, trong đó grade dương biểu thị mức liên quan từ thấp đến cao. LitSearch ghép tiêu đề với abstract, bỏ qua các trường thiếu và giữ ID của mọi tài liệu. Những tài liệu thiếu abstract dùng tiêu đề có sẵn.

## 2. Tiền xử lý và chọn term

1. Dùng `casefold` và `nltk.word_tokenize`. Tách và giữ các đoạn chỉ gồm chữ cái trong từng token NLTK. Ví dụ, `Brown-fox 42` thành `brown, fox`.
2. Loại stopword tiếng Anh từ `nltk.corpus.stopwords` và stem bằng `PorterStemmer`. Đây là chuỗi T1. Cả tài liệu và truy vấn dùng các bước này. Cài `punkt_tab` và `stopwords` bằng `scripts/setup_nltk.py`.
3. T2 giữ stem có `DF ≥ 2` và `DF / N ≤ 0.85`. DF đếm các tài liệu riêng biệt có stem, còn `N` tính cả tài liệu rỗng. Ngưỡng mặc định nằm trong `preprocessing/term_selector.py`. T2 áp dụng cùng từ vựng đã fit cho truy vấn.

Vị trí bắt đầu từ 0 trong chuỗi T1, sau khi loại stopword và stem. Ví dụ, `methods of neural retrieval` cho `method@0, neural@1, retriev@2`. Nếu T2 bỏ `neural`, hai vị trí còn lại là 0 và 2. Với LitSearch, tiêu đề và abstract dùng chung một chuỗi T1.

## 3. II và PII

II lưu danh sách `Posting(doc_id, tf)` theo term. PII thêm vị trí đã sắp xếp. Tần suất trong tài liệu, DF, độ dài tài liệu và độ dài trung bình dùng chung cho cả hai kiểu chỉ mục. Mỗi chỉ mục lưu `postings.jsonl`, `term_stats.json`, `document_stats.json` và `metadata.json`. Xem [kiến trúc](architecture.md).

## 4. Công thức Xếp hạng, Lựa chọn Thư viện & Truy vấn

### Vector Space Model — TF-IDF + Cosine Similarity (`sklearn.TfidfTransformer` + SciPy CSC)
- Ma trận TF thô `tf_csc` (`N x V`, xây từ danh sách `Posting`) được biến đổi trực tiếp bằng `sklearn.feature_extraction.text.TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)`:
  - $\text{idf}(t) = \ln\!\left(\frac{N + 1}{\text{df}(t) + 1}\right) + 1$
  - Trọng số tài liệu chuẩn hóa L2 toàn văn bản: $\hat{w}(t, d) = \frac{\text{tf}(t, d)\cdot \text{idf}(t)}{\sqrt{\sum_{u \in d} (\text{tf}(u, d)\cdot \text{idf}(u))^2}}$
  - Trọng số truy vấn chuẩn hóa L2: dựng vector thưa `csr_matrix` cho các term truy vấn thuộc từ điển và gọi trực tiếp `self._transformer.transform(q_row)` (tái sử dụng IDF & L2 norm đã fit của `TfidfTransformer`, bỏ qua term OOV nhất quán).
  - Điểm Cosine: $\text{sim}(d, q) = \sum_{t \in d \cap q} \hat{w}(t, d) \hat{w}(t, q)$ tính bằng tích ma trận-vector thưa trên `scipy.sparse.csc_matrix`.

### Okapi BM25 (SciPy CSC)
- Tham số cố định: $k_1 = 1.2$, $b = 0.75$, `unique_query_terms = True`, RSJ IDF dương $\text{idf}(t) = \ln\!\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$:
  $$\text{BM25}(d, q) = \sum_{t \in \text{unique}(q)} \text{idf}(t) \cdot \frac{\text{tf}(t, d) \cdot (k_1 + 1)}{\text{tf}(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
- Ma trận trọng số BM25 được chuẩn bị trực tiếp trên `tf_csc.data` theo từng khối cột giới hạn (`chunk_cols = 4096`) để tránh cấp phát bản sao tạm toàn bộ `nnz`.

### Quy tắc Sắp xếp, Boolean Baseline & Phrase Query
- **Xếp hạng**: Chọn top-k bằng `np.partition` (bảo toàn các tài liệu hòa điểm tại biên), sắp xếp tất định theo `(-score, doc_id)`, trả về tối đa `top_k = 100` tài liệu có `score > 0`.
- **Boolean**: AND ưu tiên cao hơn OR. AND giao các tập ID, OR hợp chúng. Kết quả có score 1 và sắp xếp tăng dần theo ID.
- **Phrase**: PII tìm các tài liệu chứa term truy vấn và giao các vị trí đã dịch theo offset T1. Khi truy vấn có token bị loại và có văn bản gốc, hệ thống kiểm chứng thêm chuỗi token NLTK để phân biệt từ đã bị loại có cùng khoảng cách. II báo không hỗ trợ xác nhận cụm từ.


## 5. Quy ước Đánh giá (Evaluation)

- `AP@top_k`, `MRR@top_k`, `nDCG@10` (gain hàm mũ), `P@10` và `R@10` được tính hợp nhất trong một lượt qua thư viện chuẩn **`ir-measures`** (`pytrec_eval`):
  - Truyền điểm giảm dần nhân tạo để giữ nguyên thứ tự tie-break tất định của hệ thống.
  - Để tính đúng gain hàm mũ $\frac{2^{\text{grade}} - 1}{\log_2(i + 1)}$ của `nDCG@10`, qrels đầu vào được ánh xạ `max(0, 2^rel - 1)` khi `rel > relevance_threshold` (khớp `<= 1e-12` với `sklearn.metrics.ndcg_score` trên full ranking và `<= 1.11e-16` trên 225 truy vấn Cranfield `E4`).
- **Precision, Recall, F1** trên danh sách trả về độ dài thay đổi (`<= 100`): dùng hàm ngắn `precision_recall_f1` theo mẫu số biến thiên $|A_q|$ đúng chuẩn `ĐỒ ÁN MÔN IR.md`, sau đó macro-average bằng `pandas.DataFrame.mean()`.
- **Phrase Evaluation**: tách riêng `supported_cases`, `unsupported_cases`, `accuracy_on_supported` (`None` nếu `supported_cases == 0`), `support_mismatch_cases` (bắt lệch hỗ trợ theo cả hai chiều), và `overall_pass_rate`.
- **Độ trễ (Latency)**: `1` lượt warmup + `3` lượt đo tách biệt khỏi I/O đĩa và xuất báo cáo (`mean`, `median`, `p95` tính bằng ms).

## 6. Giới hạn

- LitSearch thiếu abstract nên một số bài chỉ có tín hiệu từ tiêu đề hoặc không có term để xếp hạng. Qrels LitSearch thưa nên P@10 bị giới hạn bởi số tài liệu liên quan đã biết.
- PII xác nhận khoảng cách trên chuỗi T1. Hai term kề nhau trong chỉ mục có thể cách nhau bởi stopword trong văn bản. Cụm từ có thể đi qua ranh giới tiêu đề và abstract của LitSearch. Xác nhận từ bị lọc cần văn bản gốc.
- RSS là ảnh chụp bộ nhớ của tiến trình Python và phụ thuộc vào bộ nhớ đã cấp phát trước đó. Độ trễ truy vấn đo sau khi tải chỉ mục và khởi tạo ranker.
