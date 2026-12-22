# ResearchLens

ResearchLens lập chỉ mục và xếp hạng tài liệu trên hai bộ dữ liệu truy xuất thông tin.

| Dataset | Tài liệu | Query | Qrel | Văn bản được index |
|---|---:|---:|---:|---|
| Cranfield | 1.400 | 225 | 1.837 | Nội dung |
| LitSearch | 64.183 | 597 | 639 | Tiêu đề và tóm tắt |

## Cài đặt và chạy

Chạy các lệnh tại thư mục gốc của dự án. Ví dụ dùng PowerShell với Python 3.11. Lần đầu cần kết nối mạng để cài thư viện và tải dữ liệu, hoặc có sẵn các cache tương ứng với cấu hình đang dùng.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader stopwords
```

Build tám tệp index, chạy test, đánh giá tám cấu hình trên cả hai dataset và tìm thử.

```powershell
.\.venv\Scripts\python.exe -m researchlens.index_stats --reps 1 --skip-demo
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m researchlens.experiments
.\.venv\Scripts\python.exe -m researchlens.search --dataset cranfield --config E6 --query "boundary layer"
```

Lệnh đánh giá đọc `indexes/`, chạy từng cấu hình và lưu [reports/day4.json](reports/day4.json). Lệnh tìm thử in tối đa 10 kết quả có điểm dương, gồm hạng, ID, tiêu đề, điểm và đóng góp theo term đã tiền xử lý. Bỏ tùy chọn `--query` để nhập query theo lời nhắc. Cả ba lệnh thao tác với index đều nhận `--index-dir` nếu cần dùng thư mục khác.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `researchlens/` | Nạp dữ liệu, tiền xử lý, index, Boolean/phrase, xếp hạng, đánh giá và tìm thử |
| `tests/` | Kiểm tra dữ liệu, index, công thức xếp hạng, chia fold và giải thích điểm |
| `indexes/` | Tệp JSON của II và PII theo dataset và T1/T2 |
| `reports/` | Thống kê dữ liệu, thời gian lập chỉ mục và kết quả thực nghiệm |
| `data/` | Thư mục dành cho dữ liệu cục bộ. Loader hiện đọc cache của thư viện |

## Tiền xử lý và cấu trúc index

- **T1** dùng `casefold`, regex `[^\W\d_]+`, bộ stopword tiếng Anh của NLTK và Porter stemming. Quy trình chuẩn hóa chữ hoa/thường và gộp các biến thể từ về cùng stem.
- **T2** áp dụng T1 rồi giữ các term có `DF ≥ 2` và `DF/N ≤ 0.85`. Điều này loại term quá hiếm hoặc xuất hiện trên phần lớn corpus. Query đi qua cùng quy trình và dùng từ vựng của index T2.
- Tính theo tổng số lần xuất hiện của token sau T1, T2 loại 1.821/128.892 token (1,41%) trên Cranfield và 81.733/5.572.802 token (1,47%) trên LitSearch.
- **II** lưu `term → [(doc_id, tf)]`. **PII** lưu `term → [(doc_id, positions)]` và lấy `tf = len(positions)` khi xếp hạng. Vị trí tính trên chuỗi T1 trước khi lọc T2 để truy vấn phrase giữ đúng khoảng cách. Cả hai lưu DF và độ dài tính theo số token được giữ.

Với truy vấn cụm từ, `phrase_query(index, text)` nhận văn bản gốc và chỉ áp dụng T1. Nếu PII T2 thiếu term, hàm báo `ValueError` kèm term bị thiếu vì không thể xác nhận cụm từ. Nếu đủ term nhưng chúng không đứng liền nhau theo đúng thứ tự, hàm trả danh sách rỗng.

## Xếp hạng và đánh giá

- **TF-IDF** dùng `idf = ln(N/df)` và `w = (1 + ln(tf)) × idf` cho tài liệu và query. Điểm cosine là `Σ(w_doc × w_query) / (‖w_doc‖₂ × ‖w_query‖₂)`. Log TF giảm ảnh hưởng của số lần lặp cao, IDF tăng trọng số cho term ít gặp và cosine chuẩn hóa độ lớn vector. Đóng góp của mỗi term là tích hai trọng số chia cho tích hai chuẩn.
- **BM25** dùng `idf = ln(1 + (N − df + 0.5)/(df + 0.5))`. Mỗi term phân biệt trong query đóng góp `idf × tf × (k1 + 1) / (tf + k1 × (1 − b + b × dl/avgdl))`. BM25 cho TF bão hòa và điều chỉnh ảnh hưởng của độ dài tài liệu. Mọi cấu hình BM25 ngày 4 dùng `k1=1.2, b=0.75`.
- **MAP@100** là trung bình AP@100 trên toàn bộ query. AP cộng precision tại các hạng tìm thấy tài liệu liên quan trong 100 kết quả đầu rồi chia cho tổng số tài liệu liên quan của query, kể cả tài liệu chưa truy xuất. Điểm dương xếp giảm dần và điểm bằng nhau xếp theo `doc_id` tăng dần.

`map_at_100(runs, qrels, query_ids, dataset)` nhận đầy đủ ID truy vấn. Truy vấn thiếu kết quả có AP bằng 0. AP và precision@k báo lỗi nếu một tài liệu xuất hiện nhiều lần trong cùng bảng xếp hạng.

### Nhãn Cranfield

`cranqrel.readme` trong gói Cranfield gốc mô tả nhãn **1** là liên quan nhất. Bảng `QREL_DEFS` của `ir_datasets` mô tả thứ tự ngược lại, với **4** là liên quan nhất. Tệp `cranqrel` có **225 dòng mang nhãn −1** và `cranqrel.readme` không giải thích các dòng đó. Dự án giữ nhãn gốc trong `Qrel.relevance` và dùng đánh giá nhị phân, trong đó 1–4 là liên quan và −1 là không liên quan.

## Kết quả ngày 4

| Mã | Tiền xử lý | Index | Mô hình | MAP@100 Cranfield | MAP@100 LitSearch |
|---|---|---|---|---:|---:|
| E1 | T1 | II | TF-IDF | 0.284756 | 0.236883 |
| E2 | T1 | II | BM25 | 0.301599 | 0.393590 |
| E3 | T2 | II | TF-IDF | 0.282951 | 0.254236 |
| E4 | T2 | II | BM25 | 0.301231 | 0.391433 |
| E5 | T1 | PII | TF-IDF | 0.284756 | 0.236883 |
| E6 | T1 | PII | BM25 | 0.301599 | 0.393590 |
| E7 | T2 | PII | TF-IDF | 0.282951 | 0.254236 |
| E8 | T2 | PII | BM25 | 0.301231 | 0.391433 |

E1/E5, E2/E6, E3/E7 và E4/E8 có thứ hạng giống hệt nhau trên toàn bộ 225 query Cranfield và 597 query LitSearch. Sai lệch điểm tuyệt đối lớn nhất là 0 ở mỗi cặp. Tệp kết quả ghi đường dẫn index mà từng cấu hình đã đọc và số kết quả đã so sánh. [Kết quả đầy đủ](reports/day4.json)

## Thời gian lập chỉ mục

Build gồm tiền xử lý tài liệu và tạo index trong bộ nhớ. Save ghi index thành JSON. Bảng ghi trung vị tính bằng giây từ phép đo ngày 2, với 5 lần chạy và bỏ lần đầu. Bỏ tùy chọn `--reps 1` để dùng quy trình đo 5 lần. [Số đo gốc](reports/day2_day3_partial.json)

| Tiền xử lý và index | Cranfield build | Cranfield save | LitSearch build | LitSearch save |
|---|---:|---:|---:|---:|
| T1 / II | 0.44 | 0.64 | 21.12 | 26.76 |
| T1 / PII | 1.01 | 1.14 | 62.86 | 49.00 |
| T2 / II | 0.53 | 0.62 | 24.35 | 26.90 |
| T2 / PII | 1.21 | 1.03 | 57.68 | 45.32 |

## Kết quả thử k1/b

Thử 16 cặp từ `k1 ∈ {0.9, 1.2, 1.5, 2.0}` và `b ∈ {0.3, 0.5, 0.75, 0.9}` trên T1/II, chia 5 fold theo query với seed 42. Chọn cặp có MAP train cao nhất cho mỗi fold và so sánh trên đúng tập test của fold. Kết quả là trung bình cho mỗi fold trọng số bằng nhau. [Bảng đủ 16 cặp và các fold](reports/day3.md)

| Dataset | MAP test mặc định | MAP test với cặp chọn trên train |
|---|---:|---:|
| Cranfield | 0.3016 | 0.3032 |
| LitSearch | 0.3935 | 0.3842 |

Trên Cranfield, cả 5 fold đều chọn `k1=2.0`, mức cao nhất ở biên lưới đã thử. Cần mở rộng lưới để kiểm tra các giá trị lớn hơn. Chưa có cơ sở kết luận cặp mặc định `k1=1.2, b=0.75` là tối ưu.

Có thể chạy lại kiểm tra LitSearch và in từng fold bằng lệnh sau.

```powershell
.\.venv\Scripts\python.exe -m researchlens.tune_bm25 --dataset litsearch
```

## Đánh giá Ngày 5–6 (Evaluation Engine & Cranfield)

Bộ đánh giá trong `researchlens/evaluation.py` hỗ trợ đầy đủ `Precision@k`, `Recall@k`, `F1@k`, `AP@100`, `MAP@100`, `MRR@100` và `nDCG@10` (chuẩn TREC linear discount `gain / log2(rank + 1)`, đối chiếu khớp `pytrec_eval`). Query vắng mặt hoặc không có kết quả tính `0.0`; ranking trùng `doc_id` báo `ValueError`.

Chạy đánh giá đầy đủ 8 cấu hình trên 225 queries Cranfield (lưu kết quả tổng hợp và từng query vào [reports/day6_cranfield.json](reports/day6_cranfield.json) và [reports/day6_cranfield.md](reports/day6_cranfield.md)):

```powershell
.\.venv\Scripts\python.exe -m researchlens.eval_day6_cranfield
```

| Mã | Cấu hình | MAP@100 | MRR@100 | nDCG@10 (readme) | nDCG@10 (ir_datasets) | P@10 | R@10 | F1@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 / E5 | T1 / (II, PII) / TF-IDF | 0.284756 | 0.508754 | 0.353173 | 0.324261 | 0.228889 | 0.392648 | 0.260669 |
| E2 / E6 | T1 / (II, PII) / BM25 | 0.301599 | 0.544493 | 0.367560 | 0.340321 | 0.234667 | 0.394612 | 0.265910 |
| E3 / E7 | T2 / (II, PII) / TF-IDF | 0.282951 | 0.508296 | 0.350961 | 0.323742 | 0.229778 | 0.393685 | 0.261152 |
| E4 / E8 | T2 / (II, PII) / BM25 | 0.301231 | 0.549215 | 0.369202 | 0.339936 | 0.235556 | 0.395847 | 0.266933 |

Trên Cranfield, E2/E6 cao nhất theo MAP@100, còn E4/E8 nhỉnh hơn ở MRR@100, nDCG@10 (readme) và P@10. Hai nhóm gần như ngang nhau.

## Đánh giá Ngày 7 (LitSearch)

Chạy 8 cấu hình trên 597 query LitSearch, đối chiếu MAP@100 với ngày 4 và so sánh với kết quả Cranfield của ngày 6. Kết quả lưu vào [reports/day7_litsearch.json](reports/day7_litsearch.json) và [reports/day7_litsearch.md](reports/day7_litsearch.md).

```powershell
.\.venv\Scripts\python.exe -m researchlens.eval_day7_litsearch
```

| Mã | Cấu hình | MAP@100 | MRR@100 | nDCG@10 | P@10 | R@10 | F1@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| E1 / E5 | T1 / (II, PII) / TF-IDF | 0.236883 | 0.242208 | 0.270228 | 0.042379 | 0.404355 | 0.076343 |
| E2 / E6 | T1 / (II, PII) / BM25 | 0.393590 | 0.399177 | 0.427523 | 0.058124 | 0.557342 | 0.104822 |
| E3 / E7 | T2 / (II, PII) / TF-IDF | 0.254236 | 0.259422 | 0.286359 | 0.043719 | 0.416639 | 0.078732 |
| E4 / E8 | T2 / (II, PII) / BM25 | 0.391433 | 0.396867 | 0.425860 | 0.058124 | 0.557342 | 0.104822 |

- Với T1, BM25 cao hơn TF-IDF 66,2% về MAP@100 trên LitSearch và 5,9% trên Cranfield.
- P@10 thấp vì mỗi query có rất ít tài liệu liên quan. Mức tối đa có thể đạt là 0.107035.

## Phân tích lỗi Ngày 8

[reports/day8_error_analysis.md](reports/day8_error_analysis.md) phân tích 3 query tốt và 3 query xấu trên mỗi dataset, tác động của T1/T2, khác biệt giữa TF-IDF và BM25, và ví dụ phrase query bằng PII.

Phần nhận xét trong báo cáo được viết riêng, script không tự sinh. Khi chạy lại, dùng `--out` để ghi ra tệp khác và tránh ghi đè.

```powershell
.\.venv\Scripts\python.exe -m researchlens.error_analysis_day8 --out reports/day8_rerun.md
```
