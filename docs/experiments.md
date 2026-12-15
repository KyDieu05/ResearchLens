# Kết quả Thực nghiệm & Phân tích (`issue1_review_run` & Đối chiếu `main_run`)

Môi trường thực nghiệm: `macOS-26.7.3-arm64-arm-64bit`, Python `3.11.15`, 10 CPU logic, 32.0 GB RAM. Lượt chạy chuẩn mới nhất là `issue1_review_run` (sau rà soát MR `!1`: hợp nhất backend `ir-measures` gồm exponential `nDCG@10`, chuẩn hóa truy vấn qua `TfidfTransformer.transform`, BM25 chunked có chặn bộ nhớ, phrase shifted-position set intersection và kiểm tra `support_mismatch_cases`), toàn bộ 16/16 cấu hình đạt `status=completed`, `0` lỗi và khớp chất lượng (`abs_diff <= 1e-9` với `issue1_run`, `<= 1e-6` với `main_run`).

## 1. Thống kê Ngữ liệu & Giảm kích thước Từ điển

| Bộ dữ liệu | Số tài liệu | Số truy vấn | Số qrels | Vocab gốc | Vocab T1 | Vocab T2 | Term bị loại (DF < 2) | Tỷ lệ giảm T2 vs T1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cranfield** | 1.400 | 225 | 1.837 | 7.471 | 4.709 | 2.904 | 1.805 | 38,33% |
| **LitSearch** | 64.183 | 597 | 639 | 171.826 | 143.493 | 50.475 | 93.018 | 64,82% |

Lưu ý: Không có term nào vượt ngưỡng trên `max_df_ratio = 0.95` (`1.330` tài liệu trên Cranfield; `60.973` trên LitSearch) sau khi đã loại stopword ở bước T1.

![Biểu đồ giảm kích thước Vocabulary](../artifacts/issue1_review_run/figures/vocabulary_reduction.png)

### Ví dụ thật từ Corpus (T1 vs T2)
- **Cranfield (Doc `311` & Query `13`)**: `"what is the basic mechanism of the transonic aileron buzz ."`
  - T1 loại 5 stopword: `what` (DF=16), `is` (DF=1.151), `the` (DF=1.391), `of` (DF=1.394) → còn `['basic', 'mechan', 'transon', 'aileron', 'buzz']`.
  - T2 loại thêm `buzz` (`t1_df = 1 < 2`) → còn `['basic', 'mechan', 'transon', 'aileron']`. Trong tài liệu `311`, T2 cũng loại từ hiếm `warning` -> `warn` (`t1_df = 1`).
- **LitSearch (Doc `252815403` & Query `99`)**: `"Are there any papers on training video-language models with contrastive approahes and evaluation on temporal localization tasks?"`
  - T1 loại stopword (`are` DF=33.567, `there` DF=6.003, `any` DF=4.703, `on` DF=47.515, `with` DF=40.874, `and` DF=60.869).
  - T2 loại từ lỗi chính tả `approahes` (`t1_df = 0 < 2`) trong truy vấn và 3 lần xuất hiện của token hiếm `fineco` (`t1_df = 1`) trong tài liệu `252815403`. Chi tiết đầy đủ xem tại [error_analysis.md](../artifacts/issue1_review_run/error_analysis.md).

## 2. Chi phí Lưu trữ & Thời gian Lập chỉ mục (`II` vs `PII`, Schema v2.0)

| Dữ liệu | Chọn term | Chỉ mục | Vocab | Tổng postings | Độ dài TB | Thời gian build (s) | Dung lượng đĩa (MB) | Build RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Cranfield | T1 | II | 4.709 | 86.725 | 94,82 | 0,029 | 1,04 | 218,6 |
| Cranfield | T1 | PII | 4.709 | 86.725 | 94,82 | 0,027 | 2,21 | 228,8 |
| Cranfield | T2 | II | 2.904 | 84.920 | 93,33 | 0,012 | 0,89 | 230,4 |
| Cranfield | T2 | PII | 2.904 | 84.920 | 93,33 | 0,044 | 1,92 | 230,8 |
| LitSearch | T1 | II | 143.493 | 4.866.424 | 119,95 | 0,956 | 49,56 | 1474,9 |
| LitSearch | T1 | PII | 143.493 | 4.866.424 | 119,95 | 2,615 | 107,49 | 1822,8 |
| LitSearch | T2 | II | 50.475 | 4.773.406 | 118,02 | 0,692 | 41,66 | 1781,6 |
| LitSearch | T2 | PII | 50.475 | 4.773.406 | 118,02 | 2,253 | 92,29 | 1849,1 |

![Kích thước Index và Thời gian Build](../artifacts/issue1_review_run/figures/index_size_and_build_time.png)

## 3. Kết quả Truy xuất trên 16 Cấu hình (`issue1_review_run`)

### Cranfield (225 truy vấn, top-100)

| Mã | Term | Index | Ranker | MAP@100 | Macro P | Macro R | Macro F1 | MRR@100 | nDCG@10 | P@10 | R@10 | Lat TB (ms) | P95 (ms) | Run RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | T1 | II | TF-IDF | 0,288186 | 0,050444 | 0,743399 | 0,091734 | 0,526777 | 0,293514 | 0,231111 | 0,384284 | 0,2317 | 0,2416 | 225,6 |
| E2 | T1 | II | BM25 | 0,300430 | 0,050133 | 0,744118 | 0,091260 | 0,540948 | **0,305756** | 0,235556 | 0,396022 | 0,0651 | 0,0718 | 230,4 |
| E3 | T2 | II | TF-IDF | 0,287891 | 0,050400 | 0,742292 | 0,091657 | 0,525519 | 0,293227 | 0,228889 | 0,387245 | 0,2315 | 0,2424 | 232,7 |
| E4 | T2 | II | BM25 | **0,301329** | 0,050178 | **0,745000** | 0,091346 | **0,545838** | 0,305654 | **0,236444** | **0,397151** | 0,0660 | 0,0725 | 234,3 |
| E5 | T1 | PII | TF-IDF | 0,288186 | 0,050444 | 0,743399 | 0,091734 | 0,526777 | 0,293514 | 0,231111 | 0,384284 | 0,2301 | 0,2405 | 246,3 |
| E6 | T1 | PII | BM25 | 0,300430 | 0,050133 | 0,744118 | 0,091260 | 0,540948 | **0,305756** | 0,235556 | 0,396022 | 0,0652 | 0,0710 | 249,5 |
| E7 | T2 | PII | TF-IDF | 0,287891 | 0,050400 | 0,742292 | 0,091657 | 0,525519 | 0,293227 | 0,228889 | 0,387245 | 0,2321 | 0,2426 | 255,9 |
| E8 | T2 | PII | BM25 | **0,301329** | 0,050178 | **0,745000** | 0,091346 | **0,545838** | 0,305654 | **0,236444** | **0,397151** | 0,0654 | 0,0721 | 256,2 |

### LitSearch (597 truy vấn, top-100)

| Mã | Term | Index | Ranker | MAP@100 | Macro P | Macro R | Macro F1 | MRR@100 | nDCG@10 | P@10 | R@10 | Lat TB (ms) | P95 (ms) | Run RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | T1 | II | TF-IDF | 0,249944 | 0,007136 | 0,672753 | 0,014110 | 0,257371 | 0,272995 | 0,040201 | 0,380625 | 0,6816 | 0,8306 | 894,0 |
| E2 | T1 | II | BM25 | 0,386582 | **0,008224** | **0,780514** | **0,016266** | 0,392524 | 0,422323 | **0,057956** | **0,556226** | 0,4688 | 0,6330 | 1001,3 |
| E3 | T2 | II | TF-IDF | 0,259251 | 0,007387 | 0,697041 | 0,014608 | 0,266662 | 0,284755 | 0,042044 | 0,399051 | 0,6685 | 0,8280 | 934,7 |
| E4 | T2 | II | BM25 | **0,387936** | **0,008224** | **0,780514** | **0,016266** | **0,393930** | **0,423091** | 0,057789 | 0,555388 | 0,4715 | 0,6389 | 1076,3 |
| E5 | T1 | PII | TF-IDF | 0,249944 | 0,007136 | 0,672753 | 0,014110 | 0,257371 | 0,272995 | 0,040201 | 0,380625 | 0,6912 | 0,8480 | 1426,6 |
| E6 | T1 | PII | BM25 | 0,386582 | **0,008224** | **0,780514** | **0,016266** | 0,392524 | 0,422323 | **0,057956** | **0,556226** | 0,4760 | 0,6410 | 1431,3 |
| E7 | T2 | PII | TF-IDF | 0,259251 | 0,007387 | 0,697041 | 0,014608 | 0,266662 | 0,284755 | 0,042044 | 0,399051 | 0,6762 | 0,8404 | 1314,4 |
| E8 | T2 | PII | BM25 | **0,387936** | **0,008224** | **0,780514** | **0,016266** | **0,393930** | **0,423091** | 0,057789 | 0,555388 | 0,4918 | 0,6614 | 1456,0 |

![So sánh MAP@100 và nDCG@10](../artifacts/issue1_review_run/figures/retrieval_map_ndcg.png)
![So sánh Precision Recall F1](../artifacts/issue1_review_run/figures/precision_recall_f1.png)
![So sánh Độ trễ Truy vấn](../artifacts/issue1_review_run/figures/query_latency.png)

## 4. Đánh giá Riêng Boolean Baseline & Phrase Query

### Boolean Baselines (sắp xếp `doc_id` tăng dần, top-100)

| Dữ liệu | Mã Baseline | Term | Chế độ | MAP@100 | Macro P | Macro R | nDCG@10 | Truy vấn 0 kết quả | Lat TB (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Cranfield | `B0_AND_T1` | T1 | `boolean_AND` | 0,000000 | 0,000000 | 0,000000 | 0,000000 | 225 / 225 | 0,0138 |
| Cranfield | `B0_OR_T1` | T1 | `boolean_OR` | 0,011859 | 0,009022 | 0,136686 | 0,004680 | 0 / 225 | 0,2771 |
| LitSearch | `B0_AND_T1` | T1 | `boolean_AND` | 0,000000 | 0,000000 | 0,000000 | 0,000000 | 597 / 597 | 0,0149 |
| LitSearch | `B0_OR_T1` | T1 | `boolean_OR` | 0,000000 | 0,000000 | 0,000000 | 0,000000 | 0 / 597 | 17,5959 |

Các câu truy vấn trong cả hai benchmark là câu hỏi ngôn ngữ tự nhiên dài 10–20 từ, nên phép `AND` chặt chẽ cho tập giao rỗng ở 100% truy vấn, còn `OR` không xếp hạng theo độ phù hợp chỉ cắt top-100 theo thứ tự `doc_id` nên bỏ sót tài liệu liên quan trên LitSearch.

### Kiểm thử Chức năng Phrase Query (Tách biệt `Unsupported` vs `Accuracy on Supported`)

| Bộ kiểm thử | Chỉ mục | Tổng case | Supported | Unsupported | Lệch hỗ trợ (`support_mismatch`) | `accuracy_on_supported` | `overall_pass_rate` |
|---|---|---:|---:|---:|---:|---|---:|
| Controlled T1 (7 tình huống) | `II` | 7 | 0 | 7 | 0 | `None` (không hỗ trợ vị trí) | **100,0%** (`7/7`) |
| Controlled T1 (7 tình huống) | `PII` | 7 | 6 | 1 (`of the and`) | 0 | **100,0%** (`6/6`) | **100,0%** (`7/7`) |
| Controlled T2 (2 tình huống) | `T2_II` | 2 | 0 | 2 | 0 | `None` (không hỗ trợ vị trí) | **100,0%** (`2/2`) |
| Controlled T2 (2 tình huống) | `T2_PII` | 2 | 1 | 1 (`rareword` bị lọc) | 0 | **100,0%** (`1/1`) | **100,0%** (`2/2`) |

- 7 tình huống T1 kiểm thử đầy đủ: khớp liền kề, có stopword ở giữa + loại bỏ dương tính giả (`methods for` vs `methods of`), từ lặp (`deep deep learning`), đảo ngược thứ tự (`retrieval neural`), chặn khớp qua ranh giới `title -> text`, từ OOV (`quantum retrieval`), và toàn stopword (`of the and` -> `unsupported`).
- **Ví dụ thực tế trên LitSearch**: Bài báo `263605472` (*MULTI-TASK LEARNING WITH 3D-AWARE REGULARIZATION*), cụm `"neural networks"` (`['neural', 'network']` tại vị trí `[9]` và `[10]` trong abstract):
  - `II`: không hỗ trợ xác minh cụm từ (`supported = False`; `boolean_AND` trả về `5.291` bài, lẫn `430` bài chứa hai từ tách rời hoặc đảo thứ tự).
  - `PII`: `supported = True`, trả về chính xác `4.861` bài chứa cụm từ kề nhau trong `5,16 ms` (giảm từ `38,94 ms` trước đây sau khi hợp nhất shifted-position set intersection; bao gồm `263605472`).

## 5. Cấu hình Tốt nhất Đo được vs. Khuyến nghị Thực tế & 5 Câu hỏi Nghiên cứu

### Tách biệt Best Measured vs. Practical Recommendation
- **Tiêu chí đo tự động** (`MAP@100` cao nhất, tie-break `nDCG@10` desc, rồi `latency_mean_ms` asc):
  - Trên `issue1_review_run`, **Cranfield** chọn `E8` (`0,0654 ms` vs `E4` `0,0660 ms`), còn **LitSearch** chọn `E4` (`0,4715 ms` vs `E8` `0,4918 ms`). Trong khi đó ở `main_run`, Cranfield lại chọn `E4` (`0,0674 ms` vs `E8` `0,0675 ms`) và LitSearch chọn `E8` (`0,5183 ms` vs `E4` `0,5202 ms`).
  - **Giải thích nhiễu đo thời gian (Timing Noise)**: Do `E4` (`T2/II/BM25`) và `E8` (`T2/PII/BM25`) dùng chung hoàn toàn ma trận `scipy.sparse.csc_matrix` khi truy vấn từ khóa, hiệu năng truy vấn lý thuyết là tương đương; sự đảo vị trí giữa `E4` và `E8` nằm hoàn toàn trong biên nhiễu OS/CPU cache. Còn độ trễ TF-IDF trên LitSearch (`~0,67–0,69 ms`) giữ ở mức dưới 1 ms khi tái sử dụng `self._transformer.transform(q_row)`.
- **Khuyến nghị Thực tế**:
  - **Tìm kiếm từ khóa chuẩn (Default)**: chọn **`E4` (`T2 / II / BM25`)** vì đạt đỉnh chất lượng (`MAP@100 = 0,301329` trên Cranfield; `0,387936` trên LitSearch) với **dung lượng đĩa nhỏ hơn 2,2 lần** (`41,66 MB` vs `92,29 MB` trên LitSearch) và **tiết kiệm ~380 MB RAM** (`1.076,3 MB` vs `1.456,0 MB` RSS).
  - **Khi cần Phrase Search**: chọn **`E8` (`T2 / PII / BM25`)** để có độ chính xác phrase `100%` trên các truy vấn hỗ trợ mà vẫn giữ nguyên `MAP@100` và `nDCG@10`.

### Trả lời 5 Câu hỏi Nghiên cứu (Phân biệt Quan sát vs. Giả thuyết)
1. **T2 có giúp tăng MAP so với T1 không?**
   - *Quan sát*: Trên **LitSearch**, T2 giảm `64,82%` từ điển (`143.493 → 50.475` term, loại `93.018` token `df < 2`), đi kèm với mức tăng `MAP@100` ở TF-IDF (`0,249944 → 0,259251`, `+0,0093`) và BM25 (`0,386582 → 0,387936`, `+0,0014`). Trên **Cranfield**, chênh lệch rất nhỏ (`BM25: +0,0009`, `TF-IDF: -0,0003`).
   - *Giả thuyết giải thích*: Trên ngữ liệu lớn nhiều lỗi OCR/từ viết tắt như LitSearch, việc loại bỏ singleton có thể giúp giảm nhiễu trong chuẩn hóa độ dài L2 của TF-IDF; ngược lại trên ngữ liệu nhỏ sạch như Cranfield, một số từ kỹ thuật hiếm (`df=1`) có thể vẫn mang tín hiệu khớp chính xác.
2. **BM25 có vượt TF-IDF trên cả hai corpus không?**
   - *Quan sát*: **Có trên mọi cấu hình tương ứng.** Trên Cranfield: `MAP@100` `0,3013` vs `0,2882` (`+4,5%` tương đối). Trên LitSearch: `0,3879` vs `0,2593` (`+49,6%` tương đối) và `nDCG@10` `0,4231` vs `0,2848`.
   - *Giả thuyết giải thích*: Cơ chế bão hòa TF phi tuyến (`k1 = 1,2`) và chuẩn hóa theo `dl/avgdl` (`b = 0,75`) của BM25 phù hợp với dữ liệu thực tế hơn trọng số TF tuyến tính và chuẩn cosine L2 vốn dễ bị từ lặp và độ dài abstract chi phối.
3. **PII có làm tăng chất lượng retrieval không, hay chỉ tăng khả năng phrase search?**
   - *Quan sát*: `II` và `PII` cho bảng xếp hạng và điểm số **giống hệt nhau tuyệt đối** (`id_mismatches = 0`, `max_score_diff = 0,0` ở cả 8 cặp `E1=E5`, `E2=E6`, `E3=E7`, `E4=E8`). Lợi ích của PII hoàn toàn nằm ở khả năng truy vấn cụm từ (`100%` trên truy vấn hỗ trợ vs `unsupported` trên II), đổi lại tốn `2,17x–2,21x` dung lượng đĩa và `2,8x–3,3x` thời gian build trên LitSearch.
4. **Cấu hình nào có độ chính xác cao nhưng chi phí tài nguyên/thời gian lớn?**
   - *Quan sát*: Với triển khai `scipy.sparse.csc_matrix`, độ trễ truy vấn từ khóa đều dưới `0,70 ms/query` trên LitSearch (`BM25 ~0,47–0,49 ms`, `TF-IDF ~0,67–0,69 ms`). Sự đánh đổi tài nguyên rõ nhất nằm ở bộ nhớ và lưu trữ của `E8` (`T2/PII/BM25`: `1.456,0 MB` RSS, `92,3 MB` đĩa, `2,25 s` build) so với `E4` (`T2/II/BM25`: `1.076,3 MB` RSS, `41,7 MB` đĩa, `0,69 s` build).
5. **Sự khác biệt giữa Cranfield (hàng không) và LitSearch (ML/NLP)?**
   - *Mật độ qrels & cận trên của `P@10`*: Cranfield trung bình `~8,16` qrels/truy vấn (`1.837 / 225`, phân bậc `-1..4`), đạt `P@10 = 0,2364`. Ngược lại LitSearch chỉ có `639` cặp liên quan trên `597` truy vấn (`~1,07` tài liệu gold/truy vấn). Vì mỗi trang top-10 chứa 10 kết quả, **cận trên lý thuyết của `P@10` trên LitSearch theo bộ qrels hiện có là `639 / (597 × 10) ≈ 0,1070`** (còn phần lớn truy vấn chỉ có 1 bài gold nên `P@10` tối đa là `0,10`). Mức đạt được của BM25 (`0,0580`) tương đương **~54,2% cận trên** đó (cùng `R@10 = 0,5562` và `MRR@100 = 0,3939`), phụ thuộc vào độ phủ qrels của tập test.
   - *Khoảng cách từ vựng (Lexical Gap)*: Như phân tích tại [error_analysis.md](../artifacts/issue1_review_run/error_analysis.md), các truy vấn `AP = 0` (Cranfield Query `13`, LitSearch Query `150`) gắn liền với hiện tượng đồng nghĩa/paraphrase không khớp mặt chữ và tính chưa đầy đủ của qrels (nhiều bài xếp hạng 1–3 sát chủ đề nhưng chưa được đánh nhãn).

## 6. Giới hạn Hệ thống
- Truy xuất từ khóa theo stem không xử lý đồng nghĩa ngữ nghĩa nếu không có mở rộng truy vấn hoặc mô hình ngữ nghĩa.
- Qrels LitSearch thưa (`639` cặp / `597` query), khiến bài liên quan chưa được đánh nhãn trong top-10 bị tính thành false positive.
- `7.989` bài LitSearch thiếu `abstract` chỉ được index `2.500` ký tự đầu của `full_paper`.
