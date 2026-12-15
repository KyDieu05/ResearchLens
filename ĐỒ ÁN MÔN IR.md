**KẾ HOẠCH DỰ ÁN CHATBOT CHO MÔN INFORMATION RETRIEVAL**

*ResearchLens: Xây dựng hệ thống truy xuất tài liệu khoa học sử dụng mô hình TF-IDF và BM25 với chiến lược chọn term và cấu trúc chỉ mục khác nhau.* 

# **1\. Định hình sản phẩm**

**Sản phẩm chính cần hoàn thành**

* Hệ thống tìm kiếm tài liệu khoa học chạy được.  
* So sánh hai cách chọn term.  
* So sánh hai mô hình xếp hạng: TF-IDF và BM25.  
* So sánh Inverted Index và Positional Inverted Index.  
* Đánh giá trên cả Cranfield và ngữ liệu khoa học riêng.  
* Có giao diện demo tìm kiếm, hiển thị kết quả và điểm số.  
  **Phần mở rộng có kiểm soát**  
* Một pipeline RAG đơn giản để trả lời câu hỏi dựa trên paper.  
* Một bước kiểm tra câu trả lời có bằng chứng hay không.

# **2\. Kiến trúc tổng thể đề xuất**

Mình sẽ chia hệ thống thành 5 module chính.

![][image1]

(Giờ sẽ tập trung vào phần từ thứ 2 thôi. Phần từ module thứ 3 trở đi sẽ làm thêm nếu có thời gian).

**2.1. Chọn term — so sánh hai chiến lược** 

| Phương pháp | Các bước | Mục đích |
| ----- | ----- | ----- |
| T1 — Stopword Filtering | Lowercase → Tokenization → Stopword Removal → Stemming | Loại bỏ từ ít mang ý nghĩa phân biệt như “the”, “is”, “of” |
| T2 — Statistical Term Filtering | Các bước T1 → lọc theo Document Frequency | Loại bỏ term xuất hiện quá ít hoặc xuất hiện trong gần như mọi tài liệu |

**Ví dụ minh họa phải lấy từ corpus thật:** Chọn một tài liệu và một truy vấn thực tế, hiển thị danh sách term trước/sau T1 và T2. Với mỗi term bị loại, chỉ ra DF của nó. Như vậy sẽ giải thích được vì sao một thuật ngữ bị loại và tác động đến kết quả tìm kiếm. 

**2.2. Mô hình và công thức xếp hạng — TF-IDF vs BM25** 

**Mô hình 1 — Vector Space Model với TF-IDF** 

**Mô hình 2 — BM25**

Ai làm mô hình nào thì cần nghiên cứu kỹ các công thức xếp hạng và các công thức khác liên quan trong mô hình đó và giải thích được tại sao lại chọn công thức đó một cách thuyết phục.

**2.3. Lập chỉ mục — Inverted Index vs Positional Inverted Index** 

**Ví dụ minh họa thực tế:** Lấy một câu trong abstract của paper thuộc LitSearch, hiển thị vị trí xuất hiện của hai term liên tiếp. Sau đó chạy truy vấn cụm từ trên hai chỉ mục, chỉ ra vì sao PII tìm được kết quả còn II không thể xác nhận thứ tự và khoảng cách giữa các từ.

Lưu ý: PII là phần mở rộng của inverted index, không phải một mô hình xếp hạng mới. Cả hai chỉ mục có thể cung cấp postings cho TF-IDF và BM25. Điều này giúp so sánh cấu trúc dữ liệu mà không phải viết lại toàn bộ mô hình.

# **3\. Các module cụ thể và dataset cho từng module** 

**3.1. Các module bắt buộc** 

**A. Data Ingestion & Dataset Loader**

Bắt buộc

**Nhiệm vụ**

* Đọc tài liệu, truy vấn và relevance judgments.  
* Chuẩn hóa dữ liệu về schema thống nhất.  
* Xử lý trùng lặp, thiếu trường và văn bản lỗi.  
* Hỗ trợ hai định dạng corpus Cranfield và LitSearch.

**Dataset**

* Cranfield: 1.400 documents, 225 queries, 1.837 relevance judgments.  
   Datasets at Hugging Face  
* LitSearch: 64.183 papers, 597 queries và 639 cặp query-document liên quan trong cấu hình MTEB.  
   Datasets at Hugging Face+1

**Đầu ra:** documents, queries, qrels theo schema chuẩn.

**B. Text Processing & Term Selection**

Bắt buộc

**Nhiệm vụ**

* Tokenization, lowercase, stopword removal.  
* Stemming bằng Porter Stemmer.  
* Thực hiện T1 và T2.  
* Thống kê vocabulary size, term frequency và document frequency.

**Dataset:** Cranfield và LitSearch.

**Metric / chỉ số:** Vocabulary size, số term bị loại, tỷ lệ giảm kích thước vocabulary, thời gian xử lý, MAP và các metric IR khi dùng từng phương pháp.

**C. Indexing Engine**

Bắt buộc

**Nhiệm vụ**

* Xây dựng Inverted Index.  
* Xây dựng Positional Inverted Index.  
* Lưu term frequency, document frequency, document length.  
* Hỗ trợ Boolean AND/OR và phrase query.

**Dataset:** Cranfield và LitSearch.

**Metric / chỉ số:** Thời gian lập chỉ mục, kích thước index trên đĩa, bộ nhớ sử dụng, thời gian xử lý truy vấn, độ chính xác kết quả phrase query.

**D. Retrieval & Ranking Engine**

Bắt buộc

**Nhiệm vụ**

* Boolean Retrieval làm baseline.  
* TF-IDF \+ Cosine Similarity.  
* BM25.  
* Cho phép thay đổi T1/T2 và II/PII.  
* Trả về danh sách tài liệu xếp hạng kèm score.

**Dataset:** Cranfield và LitSearch.

**Metric:** MAP, Precision, Recall, F1, MRR, nDCG@10, P@10 và R@10.

**E. Evaluation & Error Analysis**

Bắt buộc

**Nhiệm vụ**

* Chạy toàn bộ query trong hai benchmark.  
* So sánh các cấu hình.  
* Xuất bảng kết quả và biểu đồ.  
* Lưu danh sách các trường hợp tốt và xấu.  
* Hiển thị lý do một tài liệu được xếp hạng cao hoặc thấp.

**Dataset:** Cranfield là bắt buộc; LitSearch là ngữ liệu chuyên ngành.

**Metric:** MAP, P, R, F1; thêm MRR và nDCG@10 để phân tích thứ hạng.

### **3.2. Dataset cụ thể cho từng mục tiêu**

| Mục tiêu | Dataset | Có bắt buộc? |
| ----- | ----- | ----- |
| Kiểm tra thuật toán IR truyền thống | Cranfield | Bắt buộc |
| Đánh giá tìm kiếm paper khoa học | LitSearch | Bắt buộc theo hướng ngữ liệu riêng |
| Đánh giá trả lời câu hỏi trên full text | QASPER | Mở rộng |
| Đánh giá xác minh claim khoa học | SciFact | Mở rộng |
| Crawl paper mới từ arXiv | arXiv API | Chưa cần |

**3.3. Module mở rộng: RAG và Truth Reader** 

| Module | Chức năng | Dataset | Metric |
| ----- | ----- | ----- | ----- |
| RAG | Truy xuất đoạn văn và sinh câu trả lời có trích dẫn | QASPER | Answer F1, Evidence F1, Answerability |
| Truth Reader | Tách claim, tìm evidence, phân loại SUPPORT / CONTRADICT / NOT ENOUGH INFO | SciFact | Label Accuracy, Macro-F1, Evidence Precision/Recall/F1 |

- Sẽ làm nếu có thời gian.

# **4\. Metric đánh giá:**

### **4.1. Các metric bắt buộc**

Với một truy vấn $q$, gọi:

* ${A}_{q}$: tập tài liệu hệ thống trả về.  
* ${R}_{q}$: tập tài liệu liên quan theo qrels.  
* $T{P}_{q}=|{A}_{q}\cap {R}_{q}|$.  
* $F{P}_{q}=|{A}_{q}-{R}_{q}|$.  
* $F{N}_{q}=|{R}_{q}-{A}_{q}|$.

**Precision:**

${P}_{q}=\frac{T{P}_{q}}{T{P}_{q}+F{P}_{q}}$

Trong số tài liệu được trả về, có bao nhiêu tài liệu liên quan?

**Recall:**

${R}_{q}=\frac{T{P}_{q}}{T{P}_{q}+F{N}_{q}}$

Trong số tài liệu liên quan đã được đánh giá, hệ thống tìm được bao nhiêu?

**F1:**

$F{1}_{q}=\frac{2{P}_{q}{R}_{q}}{{P}_{q}+{R}_{q}}$

F1 cân bằng Precision và Recall.

**Average Precision:**

$AP(q)=\frac{1}{|{R}_{q}|}\sum\limits_{k=1}^{n}P@k\cdot rel(k)$

Trong đó $rel(k)=1$ nếu tài liệu ở vị trí $k$ là tài liệu liên quan, ngược lại bằng 0\.

**Mean Average Precision:**

$MAP=\frac{1}{|Q|}\sum\limits_{q\in Q}^{}AP(q)$

MAP đánh giá chất lượng xếp hạng trên toàn bộ tập truy vấn.

### **4.2. Quy tắc tính metric để tránh sai lệch**

Thống nhất quy trình như sau:

1. Chạy từng truy vấn và trả về tối đa 100 tài liệu có điểm khác 0, sắp xếp theo score giảm dần.  
2. Tính Precision, Recall và F1 trên toàn bộ danh sách được trả về của truy vấn đó.  
3. Tính AP theo thứ tự xếp hạng trong danh sách trả về, rồi lấy trung bình trên toàn bộ truy vấn để có MAP.  
4. Tính P, R, F1 macro-average bằng cách lấy trung bình các giá trị theo truy vấn. Nếu một truy vấn không trả về tài liệu nào, quy ước P, R, F1 bằng 0\.  
5. Giữ nguyên quy tắc relevance của qrels và nêu rõ cách chuyển thành nhãn nhị phân.

Đối với Cranfield, nên quy định trước một ngưỡng relevance để xác định tài liệu liên quan, chẳng hạn relevance \> 0, nếu qrels có nhiều mức độ liên quan. Nếu muốn phân tích sâu hơn, giữ nguyên mức relevance cho nDCG.

Có một điểm cần làm rõ trong báo cáo: MAP tiêu chuẩn và P/R/F1 phụ thuộc vào danh sách tài liệu được đánh giá. Nếu chỉ trả về top 100, hãy ghi rõ AP/MAP được tính trên danh sách top 100\. Không nên gọi đó là MAP không giới hạn mà không giải thích.

### **4.3. Metric bổ sung cho từng phần**

| Thành phần | Metric bổ sung |
| ----- | ----- |
| Term selection | Vocabulary reduction ratio, indexing time |
| Inverted vs Positional Index | Index size, build time, query latency, phrase-query accuracy |
| TF-IDF vs BM25 | MRR, nDCG@10, P@10, R@10 |
| RAG | Answer F1, Evidence F1, answerability |
| Truth Reader | Macro-F1, label accuracy, evidence F1 |

**Quan trọng:** Không dùng độ chính xác phrase query để thay thế MAP/P/R/F1. Đây là hai loại đánh giá khác nhau: một loại đánh giá chức năng của chỉ mục, một loại đánh giá chất lượng truy xuất tài liệu.

### **4.4. Ma trận thí nghiệm cần chạy**

Dùng ma trận thí nghiệm có kiểm soát sau:

| Mã | Term selection | Index | Ranking |
| :---: | :---: | :---: | :---: |
| E1 | T1 | II | TF-IDF |
| E2 | T1 | II | BM25 |
| E3 | T2 | II | TF-IDF |
| E4 | T2 | II | BM25 |
| E5 | T1 | PII | TF-IDF |
| E6 | T1 | PII | BM25 |
| E7 | T2 | PII | TF-IDF |
| E8 | T2 | PII | BM25 |

Chạy 8 cấu hình này trên cả Cranfield và LitSearch.

Nhờ vậy, có thể trả lời được các câu hỏi nghiên cứu:

* T2 có giúp tăng MAP so với T1 không?  
* BM25 có vượt TF-IDF trên cả hai corpus không?  
* PII có làm tăng chất lượng retrieval không, hay chỉ tăng khả năng phrase search?  
* Cấu hình nào có độ chính xác cao nhưng thời gian truy vấn lớn?  
* Có sự khác biệt nào giữa corpus kỹ thuật hàng không Cranfield và corpus khoa học máy tính LitSearch?

**Một lưu ý về so sánh chỉ mục:** Nếu PII chỉ bổ sung vị trí term nhưng ranking vẫn tính trên cùng postings và TF, MAP của II và PII có thể giống nhau. Điều này không phải lỗi. PII chủ yếu cải thiện khả năng xử lý phrase query, chứ không mặc nhiên cải thiện ranking. Cần trình bày đúng bản chất này để tránh đưa ra kết luận sai.

## **5\. Kiến trúc phần mềm sau khi thu hẹp phạm vi**

Không cần xóa những thư mục đã tạo. Chỉ cần điều chỉnh vai trò của chúng và bổ sung module cần thiết.

ResearchLens/  
│  
├── data/  
│   ├── raw/  
│   │   ├── cranfield/  
│   │   └── litsearch/  
│   │  
│   ├── processed/  
│   │   ├── documents/  
│   │   └── vocabulary/  
│   │  
│   └── evaluation/  
│       ├── cranfield/  
│       │   ├── queries.jsonl  
│       │   └── qrels.tsv  
│       └── litsearch/  
│           ├── queries.jsonl  
│           └── qrels.tsv  
│  
├── ingestion/  
│   ├── \_\_init\_\_.py  
│   ├── dataset\_loader.py  
│   ├── schema.py  
│   └── data\_validator.py  
│  
├── preprocessing/  
│   ├── \_\_init\_\_.py  
│   ├── tokenizer.py  
│   ├── stopwords.py  
│   ├── stemmer.py  
│   └── term\_selector.py  
│  
├── indexing/  
│   ├── \_\_init\_\_.py  
│   ├── inverted\_index.py  
│   ├── positional\_index.py  
│   └── index\_manager.py  
│  
├── retrieval/  
│   ├── \_\_init\_\_.py  
│   ├── boolean\_retriever.py  
│   ├── tfidf\_retriever.py  
│   ├── bm25\_retriever.py  
│   └── query\_processor.py  
│  
├── evaluation/  
│   ├── \_\_init\_\_.py  
│   ├── precision\_recall.py  
│   ├── map.py  
│   ├── ranking\_metrics.py  
│   ├── index\_metrics.py  
│   ├── evaluator.py  
│   └── error\_analysis.py  
│  
├── backend/  
│   ├── \_\_init\_\_.py  
│   └── main.py  
│  
├── frontend/  
│   └── ...  
│  
├── scripts/  
│   ├── download\_datasets.py  
│   ├── build\_index.py  
│   ├── run\_experiments.py  
│   └── generate\_report.py  
│  
├── configs/  
│   ├── settings.yaml  
│   └── experiments.yaml  
│  
├── notebooks/  
│   ├── dataset\_exploration.ipynb  
│   └── result\_analysis.ipynb  
│  
├── tests/  
│   ├── test\_preprocessing.py  
│   ├── test\_inverted\_index.py  
│   ├── test\_positional\_index.py  
│   ├── test\_tfidf.py  
│   ├── test\_bm25.py  
│   └── test\_evaluation.py  
│  
├── docs/  
│   ├── architecture.md  
│   ├── methodology.md  
│   ├── experiments.md  
│   └── references.md  
│  
├── .env.example  
├── .gitignore  
├── requirements.txt  
├── pyproject.toml  
└── README.md

### **Vai trò của từng module**

| Module | Trách nhiệm | Phụ thuộc chính |
| ----- | ----- | ----- |
| ingestion | Đọc và chuẩn hóa dataset | datasets, pandas |
| preprocessing | Tokenize, lọc term, stemming | NLTK hoặc tự triển khai |
| indexing | Xây dựng hai cấu trúc chỉ mục | Python collections |
| retrieval | Boolean, TF-IDF, BM25 | NumPy, indexing |
| evaluation | Tính metric, so sánh kết quả | NumPy, pandas |
| backend | Cung cấp API tìm kiếm | FastAPI |
| frontend | Giao diện demo | Streamlit hoặc giao diện web |
| scripts | Chạy pipeline và thí nghiệm | Các module trên |

Dùng **Streamlit cho giao diện demo**, thay vì đầu tư quá nhiều thời gian cho React/Vue. Có thể làm một giao diện có:

* Chọn dataset: Cranfield hoặc LitSearch.  
* Chọn cách xử lý term: T1 hoặc T2.  
* Chọn mô hình: TF-IDF hoặc BM25.  
* Chọn chỉ mục: II hoặc PII.  
* Nhập truy vấn.  
* Hiển thị Top 10 tài liệu, tiêu đề, abstract và score.  
* Hiển thị thống kê thời gian truy vấn và cấu hình đang sử dụng.

FastAPI có thể giữ lại nếu bạn muốn thể hiện kiến trúc backend riêng, nhưng không phải ưu tiên cao. Nếu giao diện Streamlit gọi trực tiếp các module Python, vẫn có một demo hoàn chỉnh.

## **Lộ trình 2 tuần**

**Phrase 1:  Xây dựng hệ thống IR**

1. **Ngày 1 — Chốt phạm vi dữ liệu,  Khám phá dữ liệu và tiền xử lý**  
   * Tải Cranfield và LitSearch.  
   * Kiểm tra cấu trúc documents, queries, qrels.  
   * Chuẩn hóa schema chung.

Đầu ra: Hai bộ dữ liệu đọc được bằng cùng một loader.

* Thống kê số document, query, qrels.  
  * Thống kê độ dài văn bản.  
  * Cài tokenizer, stopword removal, Porter Stemmer.  
  * Triển khai T1 và T2.  
  * Lưu vocabulary và các thống kê term.

Đầu ra: Pipeline preprocessing chạy được trên cả hai corpus.

2. **Ngày 2 — Inverted Index, Positional Index**  
   * Thiết kế cấu trúc postings.  
   * Lưu TF, DF, document length.  
   * Triển khai AND/OR query.  
   * Viết unit tests cho postings và Boolean retrieval.

Đầu ra: Inverted Index và Boolean Retrieval.

* Bổ sung danh sách vị trí xuất hiện.  
  * Triển khai phrase query.  
  * So sánh II và PII về thời gian xây dựng và kích thước lưu trữ.  
  * Kiểm thử các trường hợp phrase có/không có trong tài liệu.

Đầu ra: Hai loại index hoạt động và có thống kê.

3. **Ngày 3 — TF-IDF, BM25**  
   * Tính TF, IDF và vector trọng số.  
   * Triển khai cosine similarity.  
   * Tạo ranking theo score.  
   * Kiểm tra bằng tay một vài query thực tế.

Đầu ra: TF-IDF Retrieval chạy hoàn chỉnh.

* Triển khai BM25.  
  * Kiểm tra tham số ${k}_{1}$, $b$.  
  * So sánh ranking với TF-IDF trên cùng query.  
  * Viết unit tests cho công thức.

Đầu ra: Hai ranker dùng được trên cùng hệ thống.

4. **Ngày 4  — Hoàn thiện pipeline và kiểm thử**  
   * Tích hợp T1/T2, II/PII, TF-IDF/BM25.  
   * Chạy thử một số query trên Cranfield và LitSearch.  
   * Sửa lỗi chuẩn hóa ID, qrels và thứ tự ranking.  
   * Đóng băng phiên bản code thử nghiệm đầu tiên.

Đầu ra: Pipeline có thể chạy đủ 8 cấu hình.

**Phrase 2: Đánh giá, phân tích và hoàn thiện đồ án**

1. **Ngày 5  — Evaluation Engine**  
   * Cài Precision, Recall, F1, AP, MAP.  
   * Cài MRR, nDCG@10.  
   * Kiểm tra evaluator bằng các trường hợp nhỏ có thể tính tay.  
   * Thống nhất cách xử lý qrels và truy vấn không có kết quả.

Đầu ra: Bộ đánh giá được kiểm thử.

2. **Ngày 6 — Chạy Cranfield**  
   * Chạy đủ 8 cấu hình trên toàn bộ 225 queries.  
   * Lưu kết quả theo từng query và từng cấu hình.  
   * Tính MAP, P, R, F1.  
   * Xác định cấu hình tốt nhất và kém nhất.

Đầu ra: Bảng kết quả bắt buộc của Cranfield.

3. **Ngày 7 — Chạy LitSearch**  
   * Chạy 8 cấu hình trên 597 queries.  
   * Tính các metric tương ứng.  
   * Phân tích các query có kết quả tốt/xấu.  
   * Đối chiếu sự khác biệt giữa hai corpus.

Đầu ra: Bảng kết quả trên ngữ liệu khoa học

\=\> Đến đây là đã chạy được hết 8 phiên bản thực nghiệm và cần tìm ra được phiên bản tốt nhất. Các bước sau sẽ làm trên phiên bản tốt nhất.

4. **Ngày 8 \-  Error Analysis và ví dụ thực tế**  
   * Chọn 3–5 query tốt và 3–5 query xấu.  
   * Phân tích term selection.  
   * Phân tích TF-IDF và BM25 ranking.  
   * Minh họa phrase query bằng câu có thật trong corpus.  
   * Giải thích nguyên nhân truy xuất sai.

Đầu ra: Ví dụ thực tế cho nội dung 2, 3, 4 và 5\.

5. **Ngày 9  — Giao diện demo và tài liệu phương pháp**  
   * Làm giao diện Streamlit.  
   * Hiển thị Top 10 kết quả và score.  
   * Hiển thị cấu hình đang dùng.  
   * Hoàn thiện chương phương pháp, mô hình, thuật toán.

Đầu ra: Demo tìm kiếm chạy được và chương phương pháp.

6. **Ngày 10  — Viết báo cáo và slide**  
   * Hoàn thiện kiến trúc và chương cài đặt.  
   * Hoàn thiện chương thực nghiệm.  
   * Chèn bảng, biểu đồ và ví dụ truy vấn.  
   * Viết tài liệu tham khảo, kiểm tra trích dẫn.  
   * Soạn slide theo 5 mục của giảng viên.

Đầu ra: Bản báo cáo và slide gần hoàn chỉnh.

7. **Ngày 11 — Tổng kiểm thử và tập thuyết trình**  
   * Chạy lại toàn bộ pipeline.  
   * Kiểm tra các metric với kết quả đã lưu.  
   * Kiểm tra demo trên máy trình chiếu.  
   * Chuẩn bị câu trả lời về công thức, index, dataset và lỗi.  
   * Đóng gói mã nguồn và hướng dẫn chạy.

Đầu ra: Phiên bản đồ án có thể trình diễn và tái lập.

[image1]: <data:image/png;base64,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>