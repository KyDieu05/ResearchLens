# Kiến trúc ResearchLens

```mermaid
flowchart TD
    A["Cranfield và LitSearch"] --> B["ingestion · tài liệu, truy vấn, qrels"]
    B --> C["preprocessing · chuỗi T1 và từ vựng T2"]
    C --> D["indexing · II và PII"]
    D --> E["JSONL postings, thống kê và metadata"]
    E --> F["retrieval · Boolean và Phrase"]
    E --> G["retrieval · ma trận SciPy, TF-IDF, BM25"]
    B --> H["evaluation · qrels và truy vấn"]
    F --> H
    G --> H
    F --> I["Streamlit"]
    G --> I
    H --> J["CSV, biểu đồ và phân tích lỗi"]
```

## Luồng dữ liệu

`ingestion/dataset_loader.py` chuẩn hóa trường văn bản theo từng corpus. `ingestion/data_validator.py` kiểm tra ID, bản ghi trùng, qrel mồ côi và ghi checksum. Trường `Document.text` là nội dung đưa vào chỉ mục. LitSearch giữ abstract riêng trong metadata để UI hiển thị cạnh tiêu đề.

`TermSelector.fit_transform` tạo một chuỗi stem T1 cho mỗi tài liệu và đếm DF qua tập term duy nhất của từng tài liệu. API query dùng cùng tokenizer, stopword và stemmer. Từ vựng T2 được áp dụng khi tạo postings và khi xử lý query. Nhờ đó PII lấy vị trí từ chuỗi T1 trước khi bỏ term T2.

## Chỉ mục

`InvertedIndex` ánh xạ mỗi term sang danh sách `Posting(doc_id, tf)` xếp theo ID. `PositionalIndex` dùng chung luồng xây dựng và thêm danh sách `positions` vào posting. DF là độ dài danh sách posting. Độ dài tài liệu là tổng TF đã lưu, và độ dài trung bình tính trên mọi tài liệu, kể cả tài liệu rỗng.

| Tập tin | Nội dung |
|---|---|
| `postings.jsonl` | Mỗi dòng là một posting gồm term, ID tài liệu, TF và vị trí với PII |
| `term_stats.json` | DF, tổng TF và smoothed IDF theo term |
| `document_stats.json` | ID, độ dài đã chọn term và cờ rỗng |
| `metadata.json` | Phiên bản định dạng, corpus fingerprint, tham số T2, thống kê corpus, DF cho giải thích |

`index_storage.py` đọc tuần tự các postings theo thứ tự term và ID. Trình đọc kiểm tra phiên bản định dạng, thứ tự và tính duy nhất của postings, ID, TF, vị trí, thống kê term và độ dài của từng tài liệu. `index_manager.py` kiểm tra nhận dạng chỉ mục, đối chiếu corpus fingerprint khi caller cung cấp và khôi phục từ vựng truy vấn từ các term đã lưu.

## Truy xuất và đánh giá

Boolean dùng các tập ID trong postings. PII dùng giao các tập vị trí sau khi dịch theo offset truy vấn. Hai ranker dùng chung hàm tạo ma trận CSC từ postings. TF-IDF chuẩn hóa ma trận bằng scikit-learn. BM25 biến đổi TF bằng IDF và độ dài tài liệu. Sparse matrix tồn tại trong ranker để tính điểm.

`SearchEngine` cung cấp kết quả cho Streamlit và phân tích lỗi. `run_experiments.py` đọc E1–E8 từ YAML, đo thời gian truy vấn và tính các metric trên qrels qua evaluator. `generate_report.py` xuất biểu đồ và các ví dụ term, score, kết quả tốt/xấu và phrase.
