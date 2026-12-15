# Tiến độ theo yêu cầu đồ án

Nguồn yêu cầu là [ĐỒ ÁN MÔN IR.md](<../ĐỒ ÁN MÔN IR.md>). Giai đoạn này hoàn thành pipeline IR và các kiểm tra có thể tái lập từ mã nguồn.

| Yêu cầu | Bằng chứng |
|---|---|
| Ingestion Cranfield và LitSearch | Schema chung, kiểm tra số lượng và ID, báo cáo dữ liệu thiếu, manifest có checksum |
| T1, T2 và thống kê term | Hai bộ từ vựng, bảng giảm vocabulary và ví dụ tài liệu/truy vấn thật với DF trong phân tích lỗi |
| II, PII, Boolean AND/OR và phrase | Posting JSONL, kiểm thử tải/lưu và vị trí, đối chiếu chỉ mục của Diệu, ví dụ phrase trên hai corpus |
| TF-IDF + Cosine và BM25 | Hai ranker dùng chung postings, kiểm thử điểm tính tay và giải thích theo term |
| E1–E8 trên mỗi corpus | 16 cấu hình và các Boolean baseline, bảng metric, biểu đồ, build time, dung lượng, RSS và latency |
| Phân tích lỗi | Ví dụ T1/T2, ba truy vấn tốt và ba truy vấn kém cho mỗi corpus, gold docs và đóng góp theo term |
| Demo Streamlit | Bộ chọn dataset, term selection, index và ranker, kết quả có score, đoạn văn và thời gian |

[Benchmark và biểu đồ](../artifacts/aligned_pipeline) · [Phương pháp](methodology.md) · [Kiểm chứng](audit_report.md)

## Phần còn lại

- Hoàn thiện báo cáo và slide theo mẫu của giảng viên. Chạy thử trên máy trình chiếu và luyện phần giải thích công thức, ví dụ term và phrase.
- RAG/QASPER, Truth Reader/SciFact và thu thập paper từ arXiv thuộc phạm vi mở rộng tùy chọn.
