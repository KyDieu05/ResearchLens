# Đối chiếu với baseline indexing của Diệu

Đối chiếu với `baseline/indexing-complete` tại commit `a577c70e7ea1413006e5cf65b34048e5328d6dff`. Đọc mã của Diệu từ đối tượng Git và chạy đối chiếu trên cùng dữ liệu cache, với cùng bộ tài nguyên NLTK.

| Kiểm tra | Cranfield | LitSearch |
|---|---:|---:|
| Tài liệu / truy vấn / qrels hợp lệ | 1.400 / 225 / 1.837 | 64.183 / 597 / 639 |
| Văn bản khác do khoảng trắng sau chuẩn hóa | 1.398 | 55.645 |
| Sai khác chuỗi T1 của tài liệu | 0 | 0 |
| Sai khác term truy vấn sau T1 hoặc T2 | 0 | 0 |
| Chỉ mục logic khớp | 4/4 | 4/4 |

So sánh tài liệu theo ID. So sánh truy vấn theo thứ tự nguồn để xử lý cách đặt ID LitSearch khác nhau. Với mỗi cấu hình, so sánh toàn bộ danh sách `(term, doc_id, TF, positions)` theo thứ tự tất định, tổng TF theo term, độ dài từng tài liệu và độ dài trung bình. Các posting list trùng nhau nên DF cũng trùng. Tải lại chỉ mục từ JSONL trước bước so sánh.

## Tái sử dụng và khác biệt

- Dùng cách chọn văn bản, chuẩn hóa token, stopword NLTK, Porter stemming, công thức DF và ngưỡng T2 của Diệu. Dùng mô hình `Posting`, hai kiểu chỉ mục cùng các tập tin và bộ kiểm tra lưu/tải JSONL của Diệu. Giữ các kiểm tra đó, thêm đối chiếu tổng TF theo từng tài liệu và đơn giản hóa tra cứu posting với `bisect_left`.
- Giữ loader `ir_datasets` và bản Hugging Face được ghim để dùng cache cục bộ. Hoang giữ ID truy vấn LitSearch từ 0 và dùng grade Cranfield theo chiều relevance của `ir_datasets`. Diệu dùng loader Medline và qrels gốc cho Cranfield, ID dạng `litsearch_0001` cho LitSearch và các bước trung gian cho token/vocabulary.
- Giữ TF-IDF, BM25, evaluator, cấu hình E1–E8, giải thích score và Streamlit của Hoang. Thay tầng đọc chỉ mục của retrieval bằng postings và ma trận SciPy trong bộ nhớ. Loại bỏ `BaseIndex`, artifact pickle, lớp tokenizer có khoảng trống giữa các trường và cơ chế thay thế dữ liệu khi thiếu abstract.
- Đồ án yêu cầu đánh giá cả hai bộ dữ liệu và phân biệt phrase với keyword. Nhãn Cranfield đã chuẩn hóa và ngưỡng `relevance > 0` được giữ để tái lập cách tính metric. Chuỗi T1 là mốc vị trí dùng cho phrase. Xác nhận chuỗi gốc được dùng thêm khi truy vấn chứa token bị lọc và văn bản gốc sẵn có.

Xem [kết quả đã tái tạo](experiments.md) và [tiến độ đồ án](implementation_status.md).
