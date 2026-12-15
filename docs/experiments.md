# Kết quả thực nghiệm ResearchLens

Kết quả dùng run ID `aligned_pipeline`, tokenizer và index format mới. Manifest lưu phiên bản mã nguồn, cấu hình, checksums, trạng thái các run và kiểm tra II/PII. Kết quả cũ vẫn được giữ trong `artifacts/main_run`, `artifacts/issue1_run` và `artifacts/issue1_review_run`, không gộp vào bảng dưới đây.

## Thiết lập

Chạy E1–E8 trên toàn bộ truy vấn Cranfield và LitSearch, cùng Boolean AND/OR baseline. Một truy vấn được xếp hạng tối đa 100 tài liệu có score dương. Báo cáo MAP@100, macro Precision/Recall/F1, MRR@100, nDCG@10, P@10 và R@10. Độ trễ dùng một lần warm-up và ba lần đo. Đo riêng thời gian xây dựng index, dung lượng JSONL và RSS tiến trình. Tập tin `summary.csv`, `per_query_metrics.csv`, `baseline_summary.csv`, `index_metrics.csv`, rankings, manifest và biểu đồ nằm trong thư mục run.

## Bảng kết quả

| Corpus | E | Term | Index | Ranker | MAP@100 | P@10 | R@10 | MRR@100 | nDCG@10 | Latency ms |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Cranfield | E1 | T1 | II | TF-IDF | 0.287376 | 0.232889 | 0.388272 | 0.527059 | 0.294110 | 0.3356 |
| Cranfield | E2 | T1 | II | BM25 | **0.301605** | 0.235111 | 0.395247 | 0.544493 | 0.306741 | 0.1342 |
| Cranfield | E3 | T2 | II | TF-IDF | 0.287196 | 0.231111 | 0.390959 | 0.527989 | 0.294307 | 0.3090 |
| Cranfield | E4 | T2 | II | BM25 | 0.301241 | **0.236000** | **0.396482** | **0.549215** | 0.305809 | 0.1347 |
| Cranfield | E5 | T1 | PII | TF-IDF | 0.287376 | 0.232889 | 0.388272 | 0.527059 | 0.294110 | 0.3080 |
| Cranfield | E6 | T1 | PII | BM25 | **0.301605** | 0.235111 | 0.395247 | 0.544493 | 0.306741 | 0.1344 |
| Cranfield | E7 | T2 | PII | TF-IDF | 0.287196 | 0.231111 | 0.390959 | 0.527989 | 0.294307 | 0.3076 |
| Cranfield | E8 | T2 | PII | BM25 | 0.301241 | **0.236000** | **0.396482** | **0.549215** | 0.305809 | 0.1338 |
| LitSearch | E1 | T1 | II | TF-IDF | 0.253783 | 0.041374 | 0.391513 | 0.260952 | 0.278710 | 0.7161 |
| LitSearch | E2 | T1 | II | BM25 | **0.393417** | 0.058124 | 0.557342 | **0.399004** | **0.427450** | 0.5320 |
| LitSearch | E3 | T2 | II | TF-IDF | 0.267186 | 0.042714 | 0.404913 | 0.274336 | 0.292129 | 0.7742 |
| LitSearch | E4 | T2 | II | BM25 | 0.391353 | **0.058124** | **0.557342** | 0.396786 | 0.425860 | 0.5257 |
| LitSearch | E5 | T1 | PII | TF-IDF | 0.253783 | 0.041374 | 0.391513 | 0.260952 | 0.278710 | 0.7385 |
| LitSearch | E6 | T1 | PII | BM25 | **0.393417** | 0.058124 | 0.557342 | **0.399004** | **0.427450** | 0.5377 |
| LitSearch | E7 | T2 | PII | TF-IDF | 0.267186 | 0.042714 | 0.404913 | 0.274336 | 0.292129 | 0.6887 |
| LitSearch | E8 | T2 | PII | BM25 | 0.391353 | **0.058124** | **0.557342** | 0.396786 | 0.425860 | 0.5306 |

BM25 đạt MAP@100 cao nhất với T1 trên cả hai corpus. E2 và E6 cùng kết quả keyword retrieval; PII cung cấp positions để hỗ trợ phrase. Các paired runs II/PII có 0 ID mismatch và score difference bằng 0. T2 giảm MAP nhẹ với BM25, trong khi tăng MAP TF-IDF, nổi bật hơn ở LitSearch.

Precision/Recall/F1 ở bảng đầy đủ được tính trên danh sách trả về và macro-average theo truy vấn. Cranfield có 225 truy vấn không có kết quả Boolean AND; LitSearch có 597 truy vấn như vậy. Boolean OR không có zero-hit query.

## Build time và dung lượng

| Corpus | Term | II build s | II MB | PII build s | PII MB |
|---|---|---:|---:|---:|---:|
| Cranfield | T1 | 0.0614 | 3.7729 | 0.1154 | 5.2693 |
| Cranfield | T2 | 0.0629 | 3.6074 | 0.1203 | 5.0777 |
| LitSearch | T1 | 3.1130 | 172.3718 | 4.7428 | 237.8437 |
| LitSearch | T2 | 2.7907 | 165.2018 | 5.6982 | 229.6151 |

RSS sau khi dựng LitSearch PII xấp xỉ 1.15 GB với T1 và T2. Giá trị RSS ghi theo tiến trình tích lũy nên bị ảnh hưởng bởi các cấu hình đã chạy trước trong cùng process. Độ trễ ranker được đo với index đã nạp và ranker đã dựng ma trận.

## Phrase và phân tích lỗi

Các fixture controlled đều đạt expected support và kết quả. Phrase trên hai ví dụ thật được PII tìm thấy, còn II thông báo không có positions để xác nhận. Ví dụ Cranfield là `boundary layer`. Ví dụ LitSearch là `neural networks`, trong abstract có stem `neural` tại vị trí 6 và `network` tại vị trí 7.

Báo cáo tự động chọn ba truy vấn tốt và ba truy vấn kém trên mỗi corpus, kèm term DF, score contribution và các tài liệu liên quan bị bỏ lỡ. Năm biểu đồ và phân tích phrase được tạo bằng:

```bash
python scripts/run_experiments.py --run-id aligned_pipeline
python scripts/generate_report.py --run-id aligned_pipeline
```

Xem [bảng CSV và rankings cục bộ](../artifacts/aligned_pipeline), [notebook phân tích](../notebooks/result_analysis.ipynb), [phương pháp](methodology.md) và [đối chiếu implementation](audit_report.md).
