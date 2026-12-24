# Ngày 9: Phương pháp

## 1. Dữ liệu

Bài toán của đồ án là truy xuất tài liệu khoa học. Đầu vào là một truy vấn viết bằng tiếng Anh, đầu ra là danh sách tối đa 100 tài liệu xếp theo mức độ phù hợp giảm dần. Đồ án tự cài đặt các bước chọn term, lập chỉ mục, xếp hạng và đánh giá, sau đó so sánh ảnh hưởng của từng lựa chọn trên cùng dữ liệu.

Hai bộ dữ liệu có tính chất khác nhau. Cranfield là bộ kiểm thử kinh điển về khí động học, ít tài liệu nhưng mỗi truy vấn có trung bình khoảng 7 tài liệu liên quan. LitSearch gồm các câu hỏi tìm bài báo về học máy và xử lý ngôn ngữ tự nhiên, nhiều tài liệu hơn hẳn nhưng gần như mỗi truy vấn chỉ có một đáp án.

**Thống kê hai bộ dữ liệu**

| Đại lượng | Cranfield | LitSearch |
|:-------------------------------|-------:|-------:|
| Số tài liệu | 1.400 | 64.183 |
| Số truy vấn | 225 | 597 |
| Số dòng nhãn (qrel) | 1.837 | 639 |
| Token trung bình mỗi tài liệu, trước xử lý | 159,1 | 135,4 |
| Token trung bình mỗi tài liệu, sau T1 | 92,1 | 86,8 |
| Tài liệu rỗng sau T1 | 2 | 6.213 |

Cranfield được lập chỉ mục trên phần nội dung, vì nội dung đã chứa sẵn tiêu đề. LitSearch được lập chỉ mục trên tiêu đề ghép với tóm tắt.

**Nhãn của Cranfield.** Tệp `cranqrel.readme` đi kèm bộ gốc mô tả nhãn 1 là liên quan nhất, trong khi thư viện `ir_datasets` mô tả ngược lại, nhãn 4 là liên quan nhất. Ngoài ra có 225 dòng mang nhãn −1 không được giải thích. Đồ án dùng đánh giá nhị phân cho hầu hết độ đo: nhãn 1 đến 4 là liên quan, nhãn −1 là không liên quan. Riêng nDCG cần thang điểm, đồ án theo tệp readme gốc.

## 2. Chọn term

Đồ án so sánh hai cách chọn term, gọi là T1 và T2.

**T1** gồm bốn bước: chuyển về chữ thường, tách chuỗi chữ cái liên tiếp (bỏ số và dấu câu), bỏ stopword tiếng Anh theo danh sách của NLTK, và lấy gốc từ bằng thuật toán Porter [3]. Ví dụ:

- Câu gốc: *Structural and aeroelastic problems associated with the flight of high-speed aircraft (1958).*
- Sau T1: `structur`, `aeroelast`, `problem`, `associ`, `flight`, `high`, `speed`, `aircraft`

**T2** lấy kết quả của T1 rồi chỉ giữ các term có tần suất tài liệu (DF) thỏa mãn

$$ DF(t) \ge 2 \quad \text{và} \quad \frac{DF(t)}{N} \le 0{,}85 $$

với $N$ là số tài liệu. Điều kiện thứ nhất bỏ các term chỉ xuất hiện trong một tài liệu, trong đó có nhiều lỗi chính tả và tên riêng. Điều kiện thứ hai bỏ các term có ở hầu hết tài liệu. Trên cả hai bộ dữ liệu, không có term nào vượt ngưỡng 0,85, nên T2 thực chất chỉ bỏ term hiếm.

**Ảnh hưởng của T2 lên từ vựng**

| Đại lượng | Cranfield | LitSearch |
|:-------------------------------|-------:|-------:|
| Số term sau T1 | 4.292 | 91.445 |
| Số term sau T2 | 2.735 | 30.965 |
| Tỷ lệ term bị bỏ | 36,3% | 66,1% |
| Tỷ lệ token bị bỏ | 1,41% | 1,47% |

T2 bỏ rất nhiều term nhưng rất ít token, vì các term bị bỏ hầu hết chỉ xuất hiện một lần. Truy vấn luôn đi qua đúng quy trình đã dùng cho tài liệu.

## 3. Mô hình xếp hạng

Gọi $tf_{t,d}$ là số lần term $t$ xuất hiện trong tài liệu $d$, $df_t$ là số tài liệu chứa $t$, $N$ là số tài liệu.

**TF-IDF với độ tương đồng cosine** [4]. Trọng số của term trong tài liệu và trong truy vấn cùng một công thức:

$$ w_{t,d} = (1 + \ln tf_{t,d}) \cdot \ln\frac{N}{df_t} $$

$$ score(q,d) = \frac{\sum_{t \in q \cap d} w_{t,q}\, w_{t,d}}{\lVert w_q \rVert \cdot \lVert w_d \rVert} $$

Logarit làm giảm ảnh hưởng của việc lặp từ nhiều lần, IDF tăng trọng số cho term hiếm, còn phép chia cho độ dài vector giúp tài liệu dài không mặc nhiên có lợi.

**BM25** [5]:

$$ score(q,d) = \sum_{t \in q} \ln\left(1 + \frac{N - df_t + 0{,}5}{df_t + 0{,}5}\right) \cdot \frac{tf_{t,d}\,(k_1 + 1)}{tf_{t,d} + k_1\left(1 - b + b\,\frac{|d|}{avgdl}\right)} $$

Đồ án dùng $k_1 = 1{,}2$ và $b = 0{,}75$ cho mọi thí nghiệm. Tham số $k_1$ quyết định tốc độ bão hòa của tf, còn $b$ quyết định mức phạt tài liệu dài so với độ dài trung bình $avgdl$. Mỗi term phân biệt trong truy vấn được tính một lần.

Cả hai mô hình trả tối đa 100 tài liệu có điểm dương. Nếu điểm bằng nhau, tài liệu có mã nhỏ hơn đứng trước, nhờ đó kết quả luôn lặp lại được.

## 4. Lập chỉ mục

**Inverted Index (II)** lưu, với mỗi term, danh sách tài liệu chứa term đó kèm số lần xuất hiện. **Positional Inverted Index (PII)** lưu thêm vị trí của từng lần xuất hiện. Ví dụ với term `flutter` trong Cranfield (56 tài liệu):

```text
II:   flutter -> (14, 4), (52, 3), ...
PII:  flutter -> (14, [75, 93, 130, 147]), (52, [2, 21, 82]), ...
```

Vị trí được đánh số trên chuỗi T1, trước khi lọc T2. Nếu đánh số sau khi lọc, hai từ vốn cách nhau có thể trở thành liền nhau và truy vấn cụm từ sẽ sai.

Từ hai chỉ mục này, hệ thống hỗ trợ:

- **Boolean AND, OR:** giao hoặc hợp các danh sách tài liệu, dùng được với cả II và PII.
- **Truy vấn cụm từ:** các term phải đứng liền nhau theo đúng thứ tự, chỉ PII làm được.
- **Xếp hạng:** với PII, tf bằng số vị trí, nên II và PII cho cùng một kết quả xếp hạng.

## 5. Phương pháp đánh giá

Ba lựa chọn, mỗi lựa chọn có hai mức, tạo thành 8 cấu hình.

**Tám cấu hình thí nghiệm**

| Chỉ mục | T1, TF-IDF | T1, BM25 | T2, TF-IDF | T2, BM25 |
|:---------------|:------:|:------:|:------:|:------:|
| II | E1 | E2 | E3 | E4 |
| PII | E5 | E6 | E7 | E8 |

Các độ đo được tính cho từng truy vấn rồi lấy trung bình trên toàn bộ truy vấn. Truy vấn không có kết quả nhận điểm 0.

- **Precision@k, Recall@k, F1@k:** tỷ lệ tài liệu đúng trong k kết quả đầu, tỷ lệ tài liệu liên quan tìm được, và trung bình điều hòa của hai giá trị này.
- **MAP@100**, độ đo chính. Với $R$ là số tài liệu liên quan của truy vấn và $rel_i = 1$ khi kết quả hạng $i$ là liên quan:

$$ AP@100 = \frac{1}{R}\sum_{i=1}^{100} P@i \cdot rel_i $$

- **MRR@100:** nghịch đảo thứ hạng của tài liệu liên quan đầu tiên.
- **nDCG@10** [6]: xét cả mức độ liên quan $g_i$ và vị trí, chia cho giá trị của thứ tự lý tưởng:

$$ DCG@10 = \sum_{i=1}^{10} \frac{g_i}{\log_2(i+1)}, \qquad nDCG@10 = \frac{DCG@10}{IDCG@10} $$

Với Cranfield, $g = 5 - \text{nhãn}$, nhãn −1 có $g = 0$. Với LitSearch, mọi đáp án có $g = 1$. Bộ đánh giá tự cài đặt đã được đối chiếu với thư viện `pytrec_eval`.

Để biết một chênh lệch có đáng tin hay không, đồ án dùng kiểm định t ghép cặp trên AP@100 của từng truy vấn, kèm khoảng tin cậy 95% theo bootstrap (10.000 lần lấy mẫu lại truy vấn, seed 42).

## Tài liệu tham khảo

[1] C. W. Cleverdon, "The Cranfield tests on index language devices," *Aslib Proceedings*, 19(6), 173–194, 1967.

[2] A. Ajith và cộng sự, "LitSearch: A Retrieval Benchmark for Scientific Literature Search," *EMNLP*, 2024.

[3] M. F. Porter, "An algorithm for suffix stripping," *Program*, 14(3), 130–137, 1980.

[4] G. Salton, A. Wong, C. S. Yang, "A vector space model for automatic indexing," *Communications of the ACM*, 18(11), 613–620, 1975.

[5] S. Robertson, H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," *Foundations and Trends in Information Retrieval*, 3(4), 333–389, 2009.

[6] K. Järvelin, J. Kekäläinen, "Cumulated gain-based evaluation of IR techniques," *ACM Transactions on Information Systems*, 20(4), 422–446, 2002.
