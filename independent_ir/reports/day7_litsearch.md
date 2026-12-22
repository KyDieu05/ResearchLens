# Kết quả đánh giá Ngày 7 — LitSearch (597 queries)

- **Dataset:** 64183 docs, 597 queries, 639 qrels
- **BM25:** `k1=1.2`, `b=0.75`
- **Nhãn:** nhị phân, mọi bài trong danh sách đáp án có gain 1.
- **P@10 tối đa có thể đạt:** 0.107035, vì mỗi query có rất ít bài liên quan.
- **Đối chiếu MAP@100 với ngày 4:** khớp cả 8 cấu hình.

## Bảng kết quả 8 cấu hình

| Mã | Tiền xử lý | Index | Mô hình | MAP@100 | MRR@100 | nDCG@10 | P@10 | R@10 | F1@10 | P@100 | R@100 | F1@100 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | T1 | II | TF-IDF | 0.236883 | 0.242208 | 0.270228 | 0.042379 | 0.404355 | 0.076343 | 0.007286 | 0.688107 | 0.014409 |
| E2 | T1 | II | BM25 | 0.393590 | 0.399177 | 0.427523 | 0.058124 | 0.557342 | 0.104822 | 0.008224 | 0.779397 | 0.016265 |
| E3 | T2 | II | TF-IDF | 0.254236 | 0.259422 | 0.286359 | 0.043719 | 0.416639 | 0.078732 | 0.007504 | 0.708543 | 0.014839 |
| E4 | T2 | II | BM25 | 0.391433 | 0.396867 | 0.425860 | 0.058124 | 0.557342 | 0.104822 | 0.008241 | 0.781072 | 0.016298 |
| E5 | T1 | PII | TF-IDF | 0.236883 | 0.242208 | 0.270228 | 0.042379 | 0.404355 | 0.076343 | 0.007286 | 0.688107 | 0.014409 |
| E6 | T1 | PII | BM25 | 0.393590 | 0.399177 | 0.427523 | 0.058124 | 0.557342 | 0.104822 | 0.008224 | 0.779397 | 0.016265 |
| E7 | T2 | PII | TF-IDF | 0.254236 | 0.259422 | 0.286359 | 0.043719 | 0.416639 | 0.078732 | 0.007504 | 0.708543 | 0.014839 |
| E8 | T2 | PII | BM25 | 0.391433 | 0.396867 | 0.425860 | 0.058124 | 0.557342 | 0.104822 | 0.008241 | 0.781072 | 0.016298 |

## Cấu hình tốt nhất và kém nhất (theo MAP@100)

- **Tốt nhất:** E2, E6 (`0.393590`, T1 + BM25).
- **Kém nhất:** E1, E5 (`0.236883`, T1 + TF-IDF).
- **II và PII:** E1=E5, E2=E6, E3=E7, E4=E8 có thứ hạng giống hệt nhau trên mọi query.

## Phân bố theo query (E2 so với E1)

| Nhóm query | Số query | Tỷ lệ |
|---|---:|---:|
| E2 có đủ mọi bài liên quan ở đầu danh sách (AP = 1) | 179 | 30.0% |
| E2 có ít nhất một bài liên quan trong top 10 | 337 | 56.4% |
| E2 không có bài liên quan nào trong top 100 (AP = 0) | 125 | 20.9% |
| E2 tốt hơn E1 | 328 | 54.9% |
| E2 bằng E1 | 202 | 33.8% |
| E2 kém hơn E1 | 67 | 11.2% |

## Query tốt và xấu của E2

Xếp theo AP@100. Khi bằng nhau, ưu tiên query có chênh lệch với E1 lớn hơn, rồi tới ID nhỏ hơn.

### Tốt

| Query ID | Nội dung | AP@100 E2 | AP@100 E1 | R@100 E2 |
|---|---|---:|---:|---:|
| 385 | Is there any paper about style transfer for stories? | 1.0000 | 0.0000 | 1.0000 |
| 432 | Which family of model generally perform the best for the event conceptualization task | 1.0000 | 0.0110 | 1.0000 |
| 424 | What is a large event-coverage general-domain event argument extraction dataset? | 1.0000 | 0.0132 | 1.0000 |
| 434 | Which knowledge graph completion method focuses on reducing memory usage by pruning features? | 1.0000 | 0.0147 | 1.0000 |
| 415 | Is there any work that allows large numbers of model outputs to be encoded and compared by causal language models in a single forward pass? | 1.0000 | 0.0152 | 1.0000 |

### Xấu

| Query ID | Nội dung | AP@100 E2 | AP@100 E1 | R@100 E2 |
|---|---|---:|---:|---:|
| 246 | Could you suggest research that offers an in-depth examination of the shortcomings associated with pretraining evaluation measures such as BERTScore, particularly regarding their alignment with human evaluative assessments? | 0.0000 | 0.2500 | 0.0000 |
| 36 | Could you suggest studies that employ novel methods for capturing data, specifically in the context of sarcasm detection on social media platforms like Twitter? | 0.0000 | 0.0588 | 0.0000 |
| 169 | Could you recommend research that investigates generative modeling approaches for event extraction, specifically focusing on leveraging large pre-trained language models to reduce the complexity of template engineering? | 0.0000 | 0.0250 | 0.0000 |
| 30 | Could you point me to studies that have investigated dialectal variations and normalized text in non-Latin scripts, such as Arabic or Japanese? | 0.0000 | 0.0238 | 0.0000 |
| 71 | What are the recent developments in evaluating the flow or 'streaming degree' of the translation processes in simultaneous machine translation (SiMT), and which metric has proven useful for this purpose? | 0.0000 | 0.0233 | 0.0000 |

## Đối chiếu Cranfield và LitSearch

| Mã | MAP@100 Cranfield | MAP@100 LitSearch | R@100 Cranfield | R@100 LitSearch |
|---|---:|---:|---:|---:|
| E1 | 0.284756 | 0.236883 | 0.736916 | 0.688107 |
| E2 | 0.301599 | 0.393590 | 0.744081 | 0.779397 |
| E3 | 0.282951 | 0.254236 | 0.738300 | 0.708543 |
| E4 | 0.301231 | 0.391433 | 0.743843 | 0.781072 |
| E5 | 0.284756 | 0.236883 | 0.736916 | 0.688107 |
| E6 | 0.301599 | 0.393590 | 0.744081 | 0.779397 |
| E7 | 0.282951 | 0.254236 | 0.738300 | 0.708543 |
| E8 | 0.301231 | 0.391433 | 0.743843 | 0.781072 |

| Thay đổi MAP@100 | Cranfield | LitSearch |
|---|---:|---:|
| T1: TF-IDF → BM25 (E1 → E2) | +5.9% | +66.2% |
| T2: TF-IDF → BM25 (E3 → E4) | +6.5% | +54.0% |
| TF-IDF: T1 → T2 (E1 → E3) | -0.6% | +7.3% |
| BM25: T1 → T2 (E2 → E4) | -0.1% | -0.5% |

Không so trực tiếp P@10 giữa hai bộ, vì số tài liệu liên quan trung bình mỗi query khác nhau.
