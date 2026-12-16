# Ngày 3 — Xếp hạng và đánh giá truy xuất

Đánh giá trên toàn bộ Cranfield (1.400 tài liệu, 225 query, 1.837 qrel) và LitSearch (64.183 tài liệu, 597 query, 639 qrel). Cranfield index nội dung. LitSearch index tiêu đề và tóm tắt. Các lượt xếp hạng sử dụng II.

TF-IDF dùng trọng số `(1 + ln(tf)) × ln(N/df)` cho cả tài liệu và query, với độ tương đồng cosine. BM25 cộng đóng góp của từng term phân biệt trong query. Mỗi lượt trả tối đa 100 tài liệu có điểm dương, theo điểm giảm dần và theo `doc_id` tăng dần khi bằng điểm. AP@100 chia cho tổng số tài liệu liên quan của query. Nhãn Cranfield 1–4 được tính là liên quan, nhãn −1 được giữ trong qrel gốc và không tính là liên quan.

## Kiểm tra bàn giao

- Toàn bộ 30 test đạt. Các test kiểm tra khoảng trống vị trí khi T2 loại term có DF=1, sự trùng khớp DF và độ dài tài liệu giữa II và PII, công thức tính tay, giới hạn top 100 và thứ tự khi bằng điểm.
- Mã đo chạy 5 lần cho mỗi cấu hình, bỏ lần đầu rồi lấy trung vị của 4 lần còn lại. Build và save được đo riêng. Lần này kiểm tra mã đo và các giá trị trung vị đã lưu cho cả 8 cấu hình trong báo cáo bàn giao. [Số liệu build và save](day2_day3_partial.json)
- BM25 mặc định với T1 trên index lưu sẵn cho MAP@100 lần lượt là 0,301599 trên Cranfield và 0,393590 trên LitSearch. Độ lệch tuyệt đối so với mốc 0,302 và 0,393 lần lượt là 0,000401 và 0,000590.

## MAP@100 trên toàn bộ query

| Dataset | Tiền xử lý | TF-IDF | BM25 (k1=1.2, b=0.75) |
|---|---|---:|---:|
| Cranfield | T1 | 0.2848 | 0.3016 |
| Cranfield | T2 | 0.2830 | 0.3012 |
| LitSearch | T1 | 0.2369 | 0.3936 |
| LitSearch | T2 | 0.2542 | 0.3914 |

## BM25 với 5-fold theo query

Xáo trộn ID query theo thứ tự đọc của dataset bằng seed 42 rồi chia luân phiên vào 5 fold. Mỗi fold chọn cặp có MAP@100 train cao nhất. Nếu MAP train bằng nhau, chọn cặp xuất hiện trước trong bảng. Cả hai cấu hình dùng cùng tập test của fold. Dòng trung bình cho mỗi fold trọng số bằng nhau.

| Dataset | Fold | Số query test | k1 | b | MAP train | MAP test đã chọn | MAP test mặc định |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cranfield | 1 | 45 | 2.0 | 0.75 | 0.3214 | 0.2538 | 0.2519 |
| Cranfield | 2 | 45 | 2.0 | 0.90 | 0.3161 | 0.2708 | 0.2751 |
| Cranfield | 3 | 45 | 2.0 | 0.75 | 0.3072 | 0.3104 | 0.3144 |
| Cranfield | 4 | 45 | 2.0 | 0.90 | 0.2920 | 0.3672 | 0.3590 |
| Cranfield | 5 | 45 | 2.0 | 0.75 | 0.3064 | 0.3136 | 0.3076 |
| **Cranfield trung bình** | | | | | | **0.3032** | **0.3016** |
| LitSearch | 1 | 120 | 1.2 | 0.75 | 0.3961 | 0.3838 | 0.3838 |
| LitSearch | 2 | 120 | 1.2 | 0.75 | 0.3837 | 0.4330 | 0.4330 |
| LitSearch | 3 | 119 | 1.2 | 0.50 | 0.3869 | 0.4158 | 0.4296 |
| LitSearch | 4 | 119 | 1.2 | 0.30 | 0.4024 | 0.3418 | 0.3641 |
| LitSearch | 5 | 119 | 1.2 | 0.50 | 0.4042 | 0.3465 | 0.3572 |
| **LitSearch trung bình** | | | | | | **0.3842** | **0.3935** |

### MAP@100 của 16 cặp trên toàn bộ query, T1 + II

| k1 | b | Cranfield | LitSearch |
|---:|---:|---:|---:|
| 0.9 | 0.30 | 0.2836 | 0.3810 |
| 0.9 | 0.50 | 0.2891 | 0.3875 |
| 0.9 | 0.75 | 0.2954 | 0.3862 |
| 0.9 | 0.90 | 0.2941 | 0.3823 |
| 1.2 | 0.30 | 0.2860 | 0.3903 |
| 1.2 | 0.50 | 0.2946 | 0.3927 |
| 1.2 | 0.75 | 0.3016 | 0.3936 |
| 1.2 | 0.90 | 0.3011 | 0.3860 |
| 1.5 | 0.30 | 0.2879 | 0.3879 |
| 1.5 | 0.50 | 0.2981 | 0.3889 |
| 1.5 | 0.75 | 0.3056 | 0.3839 |
| 1.5 | 0.90 | 0.3027 | 0.3853 |
| 2.0 | 0.30 | 0.2934 | 0.3835 |
| 2.0 | 0.50 | 0.3034 | 0.3875 |
| 2.0 | 0.75 | 0.3079 | 0.3815 |
| 2.0 | 0.90 | 0.3071 | 0.3711 |

## Top 5 trên query thật

Ví dụ dùng hai query đầu tiên theo thứ tự đọc của mỗi dataset, với T1 + II. Mỗi ô ghi `doc_id` và điểm của mô hình tương ứng.

### Cranfield, query 1

> what similarity laws must be obeyed when constructing aeroelastic models of heated high speed aircraft .

| Hạng | TF-IDF | BM25 |
|---:|---|---|
| 1 | 51 (0.226962) | 51 (21.478703) |
| 2 | 184 (0.208937) | 486 (20.266324) |
| 3 | 573 (0.204725) | 12 (18.194221) |
| 4 | 12 (0.193713) | 184 (16.955143) |
| 5 | 944 (0.184913) | 573 (16.457067) |

Cả hai xếp tài liệu 51 đầu tiên và có 4 tài liệu chung trong top 5.

### Cranfield, query 2

> what are the structural and aeroelastic problems associated with flight of high speed aircraft .

| Hạng | TF-IDF | BM25 |
|---:|---|---|
| 1 | 12 (0.394100) | 12 (26.672845) |
| 2 | 746 (0.247305) | 746 (15.843326) |
| 3 | 184 (0.236989) | 51 (15.529764) |
| 4 | 51 (0.231439) | 1089 (13.433439) |
| 5 | 884 (0.179702) | 1169 (13.044607) |

Hai hạng đầu giống nhau. Tài liệu 51 từ hạng 4 với TF-IDF lên hạng 3 với BM25, là tài liệu chung thứ ba.

### LitSearch, query 0

> Are there any research papers on methods to compress large-scale language models using task-agnostic knowledge distillation techniques?

| Hạng | TF-IDF | BM25 |
|---:|---|---|
| 1 | 33742593 (0.382601) | 258212842 (31.515115) |
| 2 | 258212842 (0.348384) | 221995575 (30.128595) |
| 3 | 257219883 (0.330363) | 248227350 (29.545540) |
| 4 | 235258277 (0.329195) | 257038997 (29.376317) |
| 5 | 221995575 (0.326944) | 256900817 (28.611030) |

Hai tài liệu chung, 258212842 và 221995575, lần lượt lên hạng 1 và 2 với BM25.

### LitSearch, query 1

> Are there any resources available for translating Tunisian Arabic dialect that contain both manually translated comments by native speakers and additional data augmented through methods like segmentation at stop words level?

| Hạng | TF-IDF | BM25 |
|---:|---|---|
| 1 | 227231792 (0.495456) | 233365022 (43.120098) |
| 2 | 6825507 (0.435839) | 6825507 (41.598296) |
| 3 | 233365022 (0.407786) | 227231792 (40.222386) |
| 4 | 252432736 (0.402393) | 252432736 (37.070128) |
| 5 | 9517956 (0.380441) | 199379793 (34.605744) |

Hai mô hình có cùng bốn tài liệu đầu. Tài liệu ở hạng 1 và hạng 3 đổi chỗ.

## Cách tái lập

```text
python -m pytest -q
python -m researchlens.eval_ranking
python -m researchlens.tune_bm25
```

Lần chạy này dùng cache LitSearch sẵn có ở chế độ offline. Do Hugging Face cần ghi tệp khóa, cache dataset được sao sang thư mục tạm có quyền ghi và trỏ đến bằng `HF_DATASETS_CACHE`.
