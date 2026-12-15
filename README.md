# ResearchLens

Hệ thống tìm kiếm tài liệu khoa học trên Cranfield và LitSearch. Demo so sánh hai chiến lược chọn term (T1, T2), hai cấu trúc chỉ mục (II, PII) và hai mô hình xếp hạng (TF-IDF + Cosine, Okapi BM25), với Boolean AND/OR làm baseline và tìm kiếm cụm từ bằng PII.

## Cài đặt và chạy

Từ thư mục gốc của repo, dùng Python 3.11 và cài các gói theo phiên bản đã khóa.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/setup_nltk.py
python scripts/download_datasets.py
python scripts/build_index.py
python -m pytest
```

`download_datasets.py` dùng cache hiện có của `ir_datasets` và Hugging Face. Để chạy với bản LitSearch đã cache, đặt `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` khi chuẩn hóa. Chạy lại bước chuẩn hóa và lập chỉ mục sau khi cập nhật từ phiên bản trước. Tập tin chuẩn hóa nằm trong `data/processed/` và `data/evaluation/`. Chỉ mục JSONL nằm tại `indexes/<dataset>/<T1|T2>/<II|PII>/`.

```bash
python scripts/run_experiments.py --run-id aligned_pipeline
python scripts/generate_report.py --run-id aligned_pipeline
streamlit run frontend/app.py
```

Streamlit cho phép chọn corpus, T1/T2, II/PII và TF-IDF, BM25, Boolean hoặc Phrase. Giao diện hiển thị tiêu đề, đoạn văn, score, đóng góp của từng term và độ trễ.

## Pipeline

- Cranfield lập chỉ mục nội dung `.W`. LitSearch dùng tiêu đề và abstract. Bài thiếu abstract dùng tiêu đề còn lại. Tài liệu rỗng giữ nguyên ID.
- T1 dùng tokenizer NLTK, lọc đoạn chữ cái, stopword tiếng Anh NLTK và Porter stemming. T2 giữ stem có `DF ≥ 2` và `DF / N ≤ 0.85`, tính trên corpus. Truy vấn dùng cùng tiền xử lý và từ vựng T2.
- II lưu TF theo term và tài liệu. PII thêm vị trí trong chuỗi T1, gồm các khoảng trống do T2 loại term. Hai ranker dùng cùng TF và DF cho cả hai chỉ mục.
- Evaluation dùng tất cả truy vấn, tối đa 100 kết quả theo score, macro Precision/Recall/F1, MAP@100, MRR@100, nDCG@10, P@10 và R@10.

[Phương pháp và công thức](docs/methodology.md) · [Kiến trúc](docs/architecture.md) · [Tiến độ đồ án](docs/implementation_status.md)

## Kết quả

Cả hai corpus đạt MAP@100 tốt nhất với T1 + BM25. Cranfield đạt **0.301605**, LitSearch đạt **0.393417**. T1 + BM25 (E2/E6) có MAP tốt nhất trên cả hai corpus. T2 + BM25 đạt P@10 cao nhất trên Cranfield. Xem toàn bộ 16 cấu hình trong tài liệu kết quả.

Bảng, biểu đồ và phân tích lỗi của lần chạy này nằm tại [artifacts/aligned_pipeline](artifacts/aligned_pipeline). Kết quả trước đây vẫn nằm trong `artifacts/main_run/`, `artifacts/issue1_run/` và `artifacts/issue1_review_run/`. Hai notebook trong `notebooks/` dùng dữ liệu chuẩn hóa và kết quả `aligned_pipeline`.

[Kết quả chi tiết và đối chiếu](docs/experiments.md) · [Kiểm chứng với triển khai của Diệu](docs/audit_report.md)
