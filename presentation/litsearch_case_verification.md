# Xác minh phân tích truy vấn LitSearch (Q108, Q116, Q18, Q150)

Tài liệu này lưu lại kết quả chạy xác minh cho 4 truy vấn minh họa trên **slide 21–22** của [presentation/main.tex](main.tex), đối chiếu trực tiếp bằng implementation trên branch `baseline/independent-day1-4(Dong)` (commit `6f70601`).

## 1. Cấu hình thực nghiệm và kiểm chứng tái tạo

- **Dataset:** LitSearch (`princeton-nlp/LitSearch`, revision `9573fb284a1026c998df47024b888a163f0f0e25`)
  - Văn bản lập chỉ mục: `f"{title} {abstract}"` (rỗng nếu cả hai đều trống)
  - Số tài liệu ($N$): `64.183`
  - Số truy vấn: `597`
  - Số qrels dương: `639`
- **Cấu hình:** **E2 — T1 / II / Okapi BM25**
  - Tiền xử lý T1 (`preprocess_t1`): `casefold` → tách chuỗi chữ cái Unicode (`[^\W\d_]+`) → loại English stopwords (NLTK) → `PorterStemmer`
  - Chỉ mục: Inverted Index (`II`), tính `|d|` theo số term T1, `avgdl` tính cả tài liệu rỗng
  - Tham số BM25: `k1 = 1.2`, `b = 0.75`, mỗi term phân biệt trong truy vấn tính 1 lần
  - Công thức IDF: `ln(1 + (N - DF(t) + 0.5) / (DF(t) + 0.5))`
  - Xếp hạng: tối đa 100 tài liệu có điểm dương; tie-break tăng dần theo `doc_id`
- **Kiểm chứng khớp báo cáo nhánh Đông (`day7_litsearch.md`, `day9_methodology.md`):**
  - `vocab_t1 = 91.445` (khớp `91.445`)
  - `empty_docs = 6.213` (khớp `6.213`)
  - `avgdl = 86.826761` (khớp `86,8`)
  - `E2 MAP@100 = 0.393590` (khớp 6/6 chữ số thập phân với `0.393590`)

---

## 2. Trường hợp truy xuất tốt (Slide 21)

### Q108 — dialogue summarization
- **Query:** *Can you recommend a dialogue summarization dataset mined from broadcast interviews on the TV or radio?*
- **Gold:** `232185439` — *MEDIASUM: A Large-scale Media Interview Dataset for Dialogue Summarization*
- **Số tài liệu liên quan:** `1/1` trong top 100
- **Thứ hạng gold:** `1`
- **Điểm BM25 (Top 1 / Gold):** `31.295492`
- **AP@100:** `1.000000`
- **Term khớp (5/9 term truy vấn):**

| Term | Đóng góp BM25 |
|---|---:|
| `interview` | 10.5694 |
| `radio` | 7.1815 |
| `summar` | 5.4126 |
| `dialogu` | 5.1523 |
| `dataset` | 2.9798 |

- **Term truy vấn không có trong gold:** `broadcast`, `mine`, `recommend`, `tv`

### Q116 — writing assistant
- **Query:** *Could you recommend a paper that builds a writing assistant with autocomplete capabilities conditioned on user intent?*
- **Gold:** `233231544` — *IGA: An Intent-Guided Authoring Assistant*
- **Số tài liệu liên quan:** `1/1` trong top 100
- **Thứ hạng gold:** `1`
- **Điểm BM25 (Top 1 / Gold):** `34.808811`
- **AP@100:** `1.000000`
- **Term khớp (6/11 term truy vấn):**

| Term | Đóng góp BM25 |
|---|---:|
| `autocomplet` | 7.8600 |
| `assist` | 7.2056 |
| `write` | 6.9463 |
| `intent` | 6.6147 |
| `user` | 3.8107 |
| `build` | 2.3715 |

- **Term truy vấn không có trong gold:** `capabl`, `condit`, `could`, `paper`, `recommend`

---

## 3. Trường hợp truy xuất chưa tốt (Slide 22)

### Q18 — dependency relation extraction
- **Query:** *Can you recommend some literature that focuses on dependency-based models for relation extraction, especially those that utilize dependency parsing to capture non-local syntactic relations?*
- **Số tài liệu liên quan:** `0/4` trong top 100
- **AP@100:** `0.000000`
- **Top 1 (không có nhãn dương trong qrels):** `184487889` — *Inter-sentence Relation Extraction with Document-level Graph Convolutional Neural Network*
  - **Điểm BM25:** `26.604581`
  - **Term khớp (8/15 term truy vấn):**

| Term | Đóng góp BM25 |
|---|---:|
| `local` | 5.6650 |
| `depend` | 3.9770 |
| `non` | 3.5241 |
| `relat` | 3.4799 |
| `extract` | 3.3779 |
| `captur` | 2.7734 |
| `syntact` | 2.4441 |
| `model` | 1.3632 |

- **Tài liệu liên quan (4 gold):**

| Gold ID | Tiêu đề | Hạng BM25 | Điểm BM25 | Term khớp |
|---|---|---:|---:|---|
| `2476229` | End-to-End Relation Extraction using LSTMs on Sequences and Tree Structures | 383 | 14.788199 | 6/15 (`relat`, `extract`, `captur`, `depend`, `model`, `base`) |
| `52115592` | N -ary Relation Extraction using Graph State LSTM | 866 | 12.967628 | 5/15 (`literatur`, `relat`, `extract`, `depend`, `model`) |
| `5403702` | Classifying Relations via Long Short Term Memory Networks along Shortest Dependency Paths | 1.395 | 11.861707 | 4/15 (`depend`, `relat`, `literatur`, `model`) |
| `1774259` | Bidirectional Recurrent Convolutional Neural Network for Relation Classification | 5.954 | 7.989288 | 3/15 (`relat`, `depend`, `model`) |

- **Chi tiết đóng góp gold `1774259` (nêu trên slide 22):** `relat` (`3.6375`), `depend` (`3.2409`), `model` (`1.1109`).

### Q150 — prompt tuning
- **Query:** *Could you recommend research that analyses prompt tuning as a method to improve the generalizability of pre-trained models while avoiding catastrophic forgetting?*
- **Số tài liệu liên quan:** `0/2` trong top 100
- **AP@100:** `0.000000`
- **Top 1 (không có nhãn dương trong qrels):** `247446604` — *Continual Prompt Tuning for Dialog State Tracking*
  - **Điểm BM25:** `38.165459`
  - **Term khớp (9/15 term truy vấn):**

| Term | Đóng góp BM25 |
|---|---:|
| `forget` | 9.3214 |
| `prompt` | 7.3108 |
| `catastroph` | 5.4487 |
| `avoid` | 5.4181 |
| `tune` | 4.1177 |
| `pre` | 2.5608 |
| `train` | 1.7628 |
| `method` | 1.1582 |
| `model` | 1.0670 |

- **Tài liệu liên quan (2 gold):**

| Gold ID | Tiêu đề | Hạng BM25 | Điểm BM25 | Term khớp |
|---|---|---:|---:|---|
| `233296808` | The Power of Scale for Parameter-Efficient Prompt Tuning | 244 | 15.964649 | 4/15 (`prompt`, `tune`, `model`, `method`) |
| `230433941` | Prefix-Tuning: Optimizing Continuous Prompts for Generation | 413 | 14.230363 | 4/15 (`tune`, `prompt`, `model`, `train`) |

- **Chi tiết đóng góp gold `230433941` (nêu trên slide 22):** `tune` (`6.0693`), `prompt` (`5.5469`), `model` (`1.4425`), `train` (`1.1716`).

---

## 4. Tóm tắt đối chiếu với slide 21–22

| Query | AP@100 | Gold trong top 100 | Top 1 BM25 | Khớp slide 21–22 |
|---|---:|---:|---:|---|
| Q108 | `1.0` | `1/1` (hạng 1) | `31.295492` | Khớp |
| Q116 | `1.0` | `1/1` (hạng 1) | `34.808811` | Khớp |
| Q18 | `0.0` | `0/4` | `26.604581` | Khớp |
| Q150 | `0.0` | `0/2` | `38.165459` | Khớp |

*Lưu ý: các giá trị tổng hợp AP@100 và MAP@100 của E2 cũng trùng khớp với `independent_ir/reports/day7_litsearch.json` trên branch `baseline/independent-day1-4(Dong)`.*
