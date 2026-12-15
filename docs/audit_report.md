# Báo cáo Kiểm toán Tuân thủ & Tối ưu Package-First (Issue #1)

Tài liệu này tổng hợp kết quả kiểm toán toàn diện kho mã nguồn theo [ĐỒ ÁN MÔN IR.md](../ĐỒ%20ÁN%20MÔN%20IR.md) và [IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md), đồng thời đối chiếu trước/sau cho GitLab Issue #1.

## 1. Ma trận Truy xuất Nguồn gốc Yêu cầu (Requirement Traceability Matrix)

| Hạng mục từ `ĐỒ ÁN MÔN IR.md` & `IMPLEMENTATION_PLAN.md` | Module / File triển khai | Kiểm thử liên quan | Minh chứng Artifacts | Trạng thái & Khoảng trống còn lại |
|---|---|---|---|---|
| **A. Data Ingestion** (Cranfield & LitSearch, schema chuẩn, validate ID/orphan/lỗi, manifest SHA-256) | `ingestion/{schema,dataset_loader,data_validator}.py`, `scripts/download_datasets.py` | `tests/test_ingestion.py` | `data/processed/{cranfield,litsearch}/manifest.json` (`1400/225/1837` và `64183/597/639`, 0 lỗi) | **Đạt 100%** |
| **B. Preprocessing & T1/T2** (lowercase, tokenize, NLTK stopword, PorterStemmer, DF filter `min_df=2`, `max_df_ratio=0.95`, ví dụ thật) | `preprocessing/{tokenizer,stopwords,stemmer,term_selector}.py` | `tests/test_preprocessing.py` | `artifacts/issue1_review_run/vocabulary_stats.csv`, `artifacts/issue1_review_run/error_analysis.md` (Doc `311`+Q `13`, Doc `252815403`+Q `99`) | **Đạt 100%** |
| **C. Indexing Engine (II & PII)** (TF, DF, doc length, vị trí không đánh số lại, ranh giới field, so sánh build time/size/RSS) | `indexing/{base,inverted_index,positional_index,index_manager}.py`, `scripts/build_index.py` | `tests/test_inverted_index.py`, `tests/test_positional_index.py` | `artifacts/issue1_review_run/index_metrics.csv`, `artifacts/issue1_review_run/phrase_evaluation.json` | **Đạt 100%** |
| **D. Retrieval & Ranking** (Boolean AND/OR baseline, TF-IDF + Cosine, BM25, PII Phrase, dùng chung II/PII, deterministic sort top-100) | `retrieval/{query_processor,boolean_retriever,_ranking,tfidf_retriever,bm25_retriever,engine}.py` | `tests/test_tfidf.py`, `tests/test_bm25.py`, `tests/test_integration.py` | `artifacts/issue1_review_run/rankings/`, `manifest.json` (`equivalence_checks`: `max_score_diff=0.0`) | **Đạt 100%** |
| **E. Evaluation & 16 Thực nghiệm** (`MAP@100`, `P/R/F1`, `MRR`, `nDCG@10`, `P@10`, `R@10`, latency, 5 câu hỏi nghiên cứu, error analysis, biểu đồ) | `evaluation/{precision_recall,map,ranking_metrics,index_metrics,evaluator,error_analysis}.py`, `scripts/{run_experiments,generate_report}.py` | `tests/test_evaluation.py` (gồm đối chiếu `sklearn` và `ir_measures`) | `artifacts/issue1_review_run/{summary,baseline_summary,per_query_metrics}.csv`, `figures/*.png`, `docs/experiments.md` | **Đạt 100%** |
| **Demo Streamlit** (chọn dataset, T1/T2, II/PII, mô hình, Top 10, latency, cảnh báo II phrase) | `frontend/app.py` | `tests/test_frontend.py` + smoke check trên index thật | — | **Đạt 100%** |
| **Notebooks & Tài liệu** (`dataset_exploration`, `result_analysis`, `architecture`, `methodology`, `experiments`, `references`, `README`) | `notebooks/*.ipynb`, `docs/*.md`, `README.md` | Thực thi kiểm tra toàn bộ code cells trong cả 2 notebooks | `docs/{architecture,methodology,experiments,references,implementation_status,audit_report}.md` | **Đạt**; còn 1 điểm ngoài phạm vi tự động: **Slide & báo cáo nộp theo 5 mục riêng của giảng viên** (chờ người dùng tự biên tập theo rubric lớp). |
| **Phần mở rộng** (`RAG / QASPER`, `Truth Reader / SciFact`, `arXiv API`) | Không triển khai | — | — | **Hoãn đúng theo yêu cầu** ("No optional RAG expansion"). |

## 2. Kiểm toán Sử dụng Thư viện (Package-First Audit)

| Thành phần | Thư viện / Stdlib áp dụng | Lý do thay thế hoặc giữ lại cài đặt tường minh |
|---|---|---|
| Hashing tập tin (`ingestion/data_validator.py`) | Python 3.11 `hashlib.file_digest` | Thay vòng lặp đọc chunk thủ công bằng C-level digest chuẩn. |
| Tokenization & Stemming (`preprocessing/`) | `re`, `nltk` (`stopwords`, `PorterStemmer`) | Chuẩn học thuật, danh sách stopword và stemmer cố định theo yêu cầu. |
| Kế thừa Chỉ mục (`indexing/base.py`) | `numpy` (`uint32`), `bisect.bisect_left` | Gom ~65 dòng trùng lặp giữa `InvertedIndex` và `PositionalIndex` vào `BaseIndex`; lưu mảng phẳng CSR thay `list[array('I')]`, tra vị trí bằng `bisect.bisect_left`. |
| Boolean Parser (`retrieval/query_processor.py`) | Python stdlib (`re`, đệ quy ~55 dòng thực thi) | **Đã đánh giá `pyparsing.infix_notation` và giữ cài đặt tường minh**: ngữ pháp `AND > OR`, ngoặc đơn và implicit adjacency rất nhỏ gọn; không cần thêm dependency `pyparsing`. |
| Boolean & Phrase (`retrieval/boolean_retriever.py`) | `numpy` (`intersect1d`, `union1d`, `searchsorted`), `heapq.nsmallest`, Python `set.intersection_update` | Hợp nhất nhánh 2-term và đa-term thành một vòng lặp giao tập vị trí tịnh tiến duy nhất (`set.intersection_update`); giữ logic kiểm tra token chuẩn hóa gốc khi cụm chứa stopword/T2-filtered vì `field_boundary_gap`. |
| TF-IDF (`retrieval/tfidf_retriever.py`) | `sklearn.feature_extraction.text.TfidfTransformer` + `scipy.sparse.csc_matrix` / `csr_matrix` | Dùng trực tiếp `TfidfTransformer.fit_transform` cho tài liệu và `self._transformer.transform(q_row)` cho vector truy vấn (bảo toàn bỏ qua OOV & chuẩn L2), đọc chung `BaseIndex` để bảo đảm II == PII. |
| BM25 (`retrieval/bm25_retriever.py`) | `scipy.sparse.csc_matrix` + `numpy` vectorized chunked (`chunk_cols = 4096`) | **Đã đánh giá `bm25s` và giữ cài đặt CSC chunked**: `bm25s` tự tokenize/index riêng nên phá vỡ yêu cầu dùng chung `BaseIndex` giữa `II`/`PII` và thiếu `term_contributions`; xử lý theo khối cột trên `tf_csc.data` tránh spike cấp phát toàn bộ `nnz` mà vẫn đạt `~0,47–0,49 ms/query` trên 64K tài liệu. |
| Evaluation (`evaluation/`) | `ir-measures` (`pytrec_eval`), `pandas`, `sklearn.metrics.ndcg_score` (test) | Hợp nhất cả `AP@100`, `RR@100`, `P@10`, `R@10` và exponential `nDCG@10` (qua ánh xạ qrels `2^rel - 1`) về một backend `ir-measures` duy nhất; chỉ giữ `precision_recall_f1` (~10 dòng) do mẫu số biến thiên `|A_q| <= 100` theo `ĐỒ ÁN MÔN IR.md`. |

## 3. So sánh Trước (`main_run`) vs. Sau (`issue1_review_run`)

| Chỉ tiêu | Trước Issue #1 (`main_run`, `6ba34f6`) | Sau Issue #1 & MR !1 Review (`issue1_review_run`) | Thay đổi / Nhận xét |
|---|---:|---:|---|
| **Tổng số dòng Python (`wc -l`)** | 5.239 dòng (core: 3.050, test: 724) | **5.164 dòng** (**core: 2.894**, test: 787) | **-156 dòng core (-5,1%)** (`indexing` `-25,9%`), dù tăng `+63` dòng test & mở rộng `phrase_evaluation` |
| **Dependencies** | `requirements.txt` (13 gói) | Giữ nguyên `requirements.txt` + khóa đầy đủ trong `requirements-lock.txt` | Không thêm dependency (`pyparsing`/`bm25s` không cần thiết) |
| **Số test pass (`pytest -v`)** | 22 / 22 | **22 / 22** (`0,85 s`) | Mở rộng regression mismatch 2 chiều & đối chiếu `ir-measures` / `sklearn` |
| **Cranfield `MAP@100` (`E1` / `E4`)** | `0,288186` / `0,301329` | `0,288186` / `0,301329` | Khớp tuyệt đối (`<= 1e-6`) |
| **LitSearch `MAP@100` (`E1` / `E4`)** | `0,249944` / `0,387936` | `0,249944` / `0,387936` | Khớp tuyệt đối (`<= 1e-6`) |
| **II vs PII Parity (`max_score_diff`)** | `0,0` (8/8 cặp) | `0,0` (8/8 cặp) | Bảo toàn tuyệt đối |
| **BM25 Peak RSS (process cô lập, LitSearch `II`)** | `T1: 719,7 MB` (`0,082s`) / `T2: 558,8 MB` (`0,040s`) | `T1: 737,7 MB` (`0,085s`) / `T2: 579,8 MB` (`0,044s`) | Xử lý chunked (`chunk_cols=4096`) loại bỏ bản sao full-`nnz` (chênh ~20 MB do object `BM25Retriever` đầy đủ) |
| **Độ trễ Phrase LitSearch `T1/PII`** | `38,94` / `5,82` / `8,79 ms` | **`4,99` / `4,27` / `8,72 ms`** | Nhanh hơn **7,8x** ở `"neural networks"` (`4.861` hits) nhờ shifted-position `set.intersection_update` |
| **Độ trễ TB BM25 LitSearch (`E2,E4,E6,E8`)** | `~0,48–0,52 ms` | **`0,469–0,492 ms`** | Nhanh hơn; `TF-IDF` (`TfidfTransformer.transform`) giữ mức `0,669–0,691 ms` |
| **Dung lượng đĩa (`litsearch/T2/PII`)** | `92,29 MB` | `92,29 MB` | Giữ nguyên (schema `2.0`) |
| **Phrase Suite (`II` vs `PII`)** | gộp `accuracy=0.0` cho II | `II: acc_on_supported=None, overall_pass=100%, mismatch=0` vs `PII: 100% (T1 6/6, T2 1/1), mismatch=0` | Kiểm tra support mismatch theo cả 2 chiều |
