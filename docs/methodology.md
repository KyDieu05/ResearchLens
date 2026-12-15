# Phương pháp luận & Các Quyết định Thiết kế

## 1. Dữ liệu, Chính sách Trường văn bản và Sai khác so với Đặc tả Ban đầu

| Bộ dữ liệu | Nguồn & Phiên bản cố định | Số tài liệu | Số truy vấn | Số qrels | Quy tắc nhãn nhị phân | Nhãn đa mức (nDCG) |
|---|---|---:|---:|---:|---|---|
| **Cranfield** | `ir_datasets==0.6.3` (`cranfield`) | 1.400 | 225 | 1.837 | `relevance > 0` (1..4 liên quan; -1 không liên quan) | `max(0, relevance)` (`0..4`) |
| **LitSearch** | `princeton-nlp/LitSearch` (`9573fb284a1026c998df47024b888a163f0f0e25`) | 64.183 | 597 | 639 | `relevance > 0` (`1`) | `1` |

### Ghi nhận Sai khác & Phát hiện Thực tế trên Dữ liệu
1. **Nguồn tải Cranfield (`irds/cranfield` vs `ir_datasets`)**: Dataset `irds/cranfield` trên Hugging Face dùng loading script cũ không còn được hỗ trợ trên `datasets>=4`. Hệ thống tải trực tiếp từ nguồn chuẩn `ir_datasets` (`ir_datasets.load("cranfield")`) và xác nhận đúng `1.400 / 225 / 1.837`.
2. **Chiều nhãn relevance của Cranfield**: `ir_datasets` chuẩn hóa sẵn thang đo Cranfield: `-1` = không liên quan (225 cặp) và `1 → 4` = mức độ liên quan tăng dần (`4` = trả lời trọn vẹn, 363 cặp). Do đó quy tắc `relevance > 0` và công thức nDCG `2^rel - 1` hoàn toàn nhất quán mà không cần đảo chiều điểm.
3. **Tiêu đề lặp ở đầu nội dung Cranfield**: `1.396 / 1.400` tài liệu Cranfield lặp lại `title` ngay đầu trường `text`. Bước ingestion tách bỏ tiền tố `title` trùng ở đầu `text` để tránh tính trọng số tiêu đề hai lần và để `field_boundary_gap = 1` tách ranh giới hai trường sạch sẽ. Hai tài liệu `471` và `995` rỗng sẵn trong bộ gốc được giữ nguyên.
4. **Abstract bị thiếu trong LitSearch**: Trong `corpus_clean`, có `7.989 / 64.183` bài báo (gồm 6 bài gold) bị trống trường `abstract`, trong khi `full_paper` dài trung bình ~65 KB. Để giữ kích thước văn bản ở quy mô abstract mà vẫn bảo toàn thông tin cho các bài thiếu abstract, bước ingestion lấy `title + abstract` cho `56.194` bài có abstract và fallback sang `2.500` ký tự đầu của `full_paper` (đã loại trùng title) khi `abstract` trống (`10` bài trống cả `full_paper`).
5. **Checksum SHA-256**: Dùng trực tiếp `hashlib.file_digest(f, "sha256")` của thư viện chuẩn Python 3.11.

## 2. Tiền xử lý & Chiến lược Chọn Term (`T1` vs `T2`)

Cả hai chiến lược áp dụng quy trình đồng nhất cho tài liệu corpus và câu truy vấn:
1. **Chuyển chữ thường & Tách từ**: Biểu thức chính quy `[a-z0-9]+` lần lượt trên `title` rồi `text`, chèn `field_boundary_gap = 1` giữa hai trường.
2. **Loại bỏ Stopword**: Danh sách stopword tiếng Anh cố định từ NLTK (`nltk==3.10.4`, 198 từ).
3. **Stemming**: `PorterStemmer` của NLTK.
4. **Bảo toàn vị trí gốc**: Vị trí ban đầu (`0, 1, 2, ...`) được giữ nguyên **không đánh số lại** sau khi loại stopword hoặc lọc DF.

- **T1 (Stopword Filtering)**: Áp dụng các bước 1–3 (`min_df = 1`, `max_df_ratio = 1.0`).
- **T2 (Statistical Term Filtering)**: Áp dụng T1 rồi lọc theo ngưỡng DF trên toàn corpus (không dùng queries/qrels) với biên đóng `min_df = 2` và `max_df_ratio = 0.95` (`floor(0.95 * N)`). Truy vấn dưới cấu hình T2 loại bỏ nhất quán các từ ngoài từ điển corpus sau lọc.

## 3. Cấu trúc Chỉ mục (`II` vs `PII`, Schema `2.0`)

Cả `InvertedIndex` và `PositionalIndex` kế thừa lớp cơ sở `BaseIndex` (lưu `doc_ids`, `doc_lengths: np.ndarray[uint32]`, `corpus_size`, `avg_doc_length`):
- **Inverted Index (`II`)**: `term -> (doc_idxs: np.ndarray[uint32], tfs: np.ndarray[uint32])`.
- **Positional Inverted Index (`PII`)**: nén danh sách vị trí theo chuẩn CSR phẳng `term -> (doc_idxs: np.ndarray[uint32], tfs: np.ndarray[uint32], pos_indptr: np.ndarray[uint32], flat_positions: np.ndarray[uint32])`; tra cứu vị trí theo `doc_id` bằng `bisect.bisect_left`.
- Cả hai dùng chung cách tuần tự hóa `meta.json` (`schema_version = "2.0"`) + `index.pkl` (`pickle` protocol 5) và cùng một `term_selector.pkl` theo `(dataset, term_strategy)`.

## 4. Công thức Xếp hạng, Lựa chọn Thư viện & Truy vấn

### Vector Space Model — TF-IDF + Cosine Similarity (`sklearn.TfidfTransformer` + SciPy CSC)
- Ma trận TF thô `tf_csc` (`N x V`, xây từ `BaseIndex.postings_arrays`) được biến đổi trực tiếp bằng `sklearn.feature_extraction.text.TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)`:
  - $\text{idf}(t) = \ln\!\left(\frac{N + 1}{\text{df}(t) + 1}\right) + 1$
  - Trọng số tài liệu chuẩn hóa L2 toàn văn bản: $\hat{w}(t, d) = \frac{\text{tf}(t, d)\cdot \text{idf}(t)}{\sqrt{\sum_{u \in d} (\text{tf}(u, d)\cdot \text{idf}(u))^2}}$
  - Trọng số truy vấn chuẩn hóa L2: dựng vector thưa `csr_matrix` cho các term truy vấn thuộc từ điển và gọi trực tiếp `self._transformer.transform(q_row)` (tái sử dụng IDF & L2 norm đã fit của `TfidfTransformer`, bỏ qua term OOV nhất quán).
  - Điểm Cosine: $\text{sim}(d, q) = \sum_{t \in d \cap q} \hat{w}(t, d) \hat{w}(t, q)$ tính bằng tích ma trận-vector thưa trên `scipy.sparse.csc_matrix`.

### Okapi BM25 (Vectorized SciPy CSC & Lý do không thay bằng `bm25s`)
- Tham số cố định: $k_1 = 1.2$, $b = 0.75$, `unique_query_terms = True`, RSJ IDF dương $\text{idf}(t) = \ln\!\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$:
  $$\text{BM25}(d, q) = \sum_{t \in \text{unique}(q)} \text{idf}(t) \cdot \frac{\text{tf}(t, d) \cdot (k_1 + 1)}{\text{tf}(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
- Ma trận trọng số BM25 được chuẩn bị trực tiếp trên `tf_csc.data` theo từng khối cột giới hạn (`chunk_cols = 4096`) để tránh cấp phát bản sao tạm toàn bộ `nnz`.
- **Đánh giá `bm25s`**: Đã xem xét `bm25s` nhưng không thay thế vì: (1) `bm25s` tự tokenize/lập chỉ mục riêng, phá vỡ yêu cầu dùng chung postings giữa `II` và `PII` (`BaseIndex`); (2) không cung cấp trực tiếp `term_contributions` phục vụ giải thích điểm và error analysis; (3) cài đặt vectorized trên `tf_csc` của `scipy.sparse` hiện tại đã đạt `~0,47–0,49 ms/query` trên 64.183 tài liệu mà không cần thêm dependency ngoài.

### Quy tắc Sắp xếp, Boolean Baseline & Phrase Query
- **Xếp hạng**: Chọn top-k bằng `np.partition` (bảo toàn các tài liệu hòa điểm tại biên), sắp xếp tất định theo `(-score, doc_id)`, trả về tối đa `top_k = 100` tài liệu có `score > 0`.
- **Boolean Baseline**: `AND` ưu tiên cao hơn `OR`, dùng `np.intersect1d` / `np.union1d` và `heapq.nsmallest(..., doc_id)` cho top-100. Parser đệ quy `query_processor.py` (~55 dòng thực thi) được giữ tường minh thay cho `pyparsing`.
- **Phrase Query**: `PII` giao mảng tài liệu bằng `np.intersect1d` + `np.searchsorted`, đồng nhất kiểm tra vị trí cho mọi cụm 2+ term qua giao tập vị trí tịnh tiến (`set.intersection_update` theo `offset_k - offset_0`), và kiểm chứng lại chuỗi token chuẩn hóa gốc khi cụm chứa stopword hoặc term bị T2 lọc. `II` trả về `supported = False` (tách bạch rõ với `accuracy_on_supported`).

## 5. Quy ước Đánh giá (Evaluation)

- `AP@top_k`, `MRR@top_k`, `nDCG@10` (gain hàm mũ), `P@10` và `R@10` được tính hợp nhất trong một lượt qua thư viện chuẩn **`ir-measures`** (`pytrec_eval`):
  - Truyền điểm giảm dần nhân tạo để giữ nguyên thứ tự tie-break tất định của hệ thống.
  - Để tính đúng gain hàm mũ $\frac{2^{\text{grade}} - 1}{\log_2(i + 1)}$ của `nDCG@10`, qrels đầu vào được ánh xạ `max(0, 2^rel - 1)` khi `rel > relevance_threshold` (khớp `<= 1e-12` với `sklearn.metrics.ndcg_score` trên full ranking và `<= 1.11e-16` trên 225 truy vấn Cranfield `E4`).
- **Precision, Recall, F1** trên danh sách trả về độ dài thay đổi (`<= 100`): dùng hàm ngắn `precision_recall_f1` theo mẫu số biến thiên $|A_q|$ đúng chuẩn `ĐỒ ÁN MÔN IR.md`, sau đó macro-average bằng `pandas.DataFrame.mean()`.
- **Phrase Evaluation**: tách riêng `supported_cases`, `unsupported_cases`, `accuracy_on_supported` (`None` nếu `supported_cases == 0`), `support_mismatch_cases` (bắt lệch hỗ trợ theo cả hai chiều), và `overall_pass_rate`.
- **Độ trễ (Latency)**: `1` lượt warmup + `3` lượt đo tách biệt khỏi I/O đĩa và xuất báo cáo (`mean`, `median`, `p95` tính bằng ms).
