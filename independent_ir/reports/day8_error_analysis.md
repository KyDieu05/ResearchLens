# Ngày 8 — Phân tích lỗi và ví dụ thực tế

- Phân tích trên cấu hình tốt nhất T1 + BM25 (E6, thứ hạng giống E2) và so với T1 + TF-IDF.
- Mỗi bộ dữ liệu lấy 3 query có AP@100 cao nhất và 3 query thấp nhất. Khi bằng nhau, ưu tiên query có chênh lệch với TF-IDF lớn hơn, rồi tới ID nhỏ hơn.

## Cranfield

### Chọn term: T1 và T2

| Thống kê | Giá trị |
|---|---:|
| Số term T1 | 4292 |
| Số term T2 | 2735 |
| Term bị bỏ vì DF = 1 | 1557 |
| Term bị bỏ vì DF/N > 0,85 | 0 |
| Term của query bị T2 bỏ | 12 |
| Query có ít nhất một term bị T2 bỏ | 11 |

### Xếp hạng: TF-IDF và BM25 (cùng T1)

- BM25 tốt hơn ở 129 query, kém hơn ở 85 query, bằng nhau ở 11 query.
- BM25 hơn nhiều nhất: query 167, AP 0.1603 → 0.7500. _exact solution methods for calculating the ablative mass loss of a material ablating at high temperatures in a hypersonic flight environment ._
- BM25 thua nhiều nhất: query 148, AP 0.4553 → 0.2018. _papers on small deflection theory for buckling of sandwich cylinders ._

### Phrase query bằng PII

| Truy vấn | Số tài liệu |
|---|---:|
| `boundary layer` dạng AND (không xét vị trí) | 370 |
| "boundary layer" dạng cụm từ | 366 |
| "layer boundary" (đảo thứ tự) | 4 |

Câu có thật trong tài liệu 101:

> …diffusion as rate-governing, in which the volume recombination rates within the boundary layer are /very slow/ compared to diffusion across streamlines . in either case the g…

Tài liệu 1061 (_turbulent mixing of a rocket exhaust jet with a supersonic stream including chemical reac…_) có đủ các từ nhưng không đứng liền nhau, nên AND trả về còn phrase query thì không.

### Query tốt

#### Query 173

> references on lyapunov's method on the stability of linear differential equations with periodic coefficients .

- **AP@100:** T1 + TF-IDF = 0.5833, T1 + BM25 = 1.0000, T2 + TF-IDF = 0.5833, T2 + BM25 = 1.0000
- **Term T1 (DF):** `refer` (58), `lyapunov` (2), `method` (455), `stabil` (120), `linear` (147), `differenti` (104), `equat` (400), `period` (29), `coeffici` (224)
- **T2 bỏ thêm:** không có

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 367 | control system and analysis and design via the second method of lyapunov . | có | 22.968 | `lyapunov` 9.45, `stabil` 3.67, `linear` 3.36 |
| 2 | 451 | liapunov's methods in automatic control theory . | có | 19.859 | `period` 4.99, `linear` 4.01, `stabil` 4.00 |
| 3 | 532 | pitch-yaw stability of a missile oscillating in roll via the second method of lyapunov . | không | 17.986 | `lyapunov` 11.59, `stabil` 4.49, `method` 1.90 |
| 4 | 917 | a method of calculating the short period longitudinal stability derivatives of a wing in… | không | 12.725 | `period` 5.19, `stabil` 2.76, `linear` 1.70 |
| 5 | 767 | mathematical techniques applying to the thermal fatigue behaviour of high temperature all… | không | 12.402 | `differenti` 3.93, `period` 3.03, `coeffici` 2.12 |

Tài liệu liên quan (2 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 367 | control system and analysis and design via the second method of lyapunov . | 1 | 2 | 66 | `lyapunov`, `method`, `stabil`, `linear`, `differenti`, `equat` | `refer`, `period`, `coeffici` |
| 451 | liapunov's methods in automatic control theory . | 2 | 3 | 41 | `method`, `stabil`, `linear`, `equat`, `period`, `coeffici` | `refer`, `lyapunov`, `differenti` |

**Nhận xét:** `lyapunov` chỉ có trong 2 tài liệu nên được điểm rất cao, đưa bài 367 lên hạng 1. Bài 451 viết là "liapunov" nên không khớp term này, nhưng vẫn đứng hạng 2 nhờ `period`, `linear` và `stabil`.

#### Query 15

> material properties of photoelastic materials .

- **AP@100:** T1 + TF-IDF = 0.7000, T1 + BM25 = 1.0000, T2 + TF-IDF = 0.4167, T2 + BM25 = 0.8333
- **Term T1 (DF):** `materi` (69), `properti` (111), `photoelast` (1)
- **T2 bỏ thêm:** `photoelast` (DF 1)

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 462 | photo-thermoelasticity . | có | 15.308 | `photoelast` 7.00, `materi` 4.78, `properti` 3.53 |
| 2 | 463 | physical properties of plastics for photo-thermoelastic investigation . | có | 8.876 | `materi` 4.58, `properti` 4.30 |
| 3 | 1025 | note on creep buckling of columns . | không | 8.348 | `materi` 4.98, `properti` 3.37 |
| 4 | 1099 | a theoretical study of stagnation point ablation . | không | 8.095 | `materi` 4.86, `properti` 3.24 |
| 5 | 82 | theoretical investigation of the ablation of a glass-type heat protection shield of varie… | không | 7.540 | `materi` 3.89, `properti` 3.65 |

Tài liệu liên quan (2 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 462 | photo-thermoelasticity . | 1 | 1 | 87 | `materi`, `properti`, `photoelast` | — |
| 463 | physical properties of plastics for photo-thermoelastic investigation . | 2 | 5 | 60 | `materi`, `properti` | `photoelast` |

**Nhận xét:** `photoelast` chỉ có trong 1 tài liệu và giúp bài 462 đứng đầu. T2 bỏ term này vì DF = 1, nên AP của BM25 giảm từ 1,0000 xuống 0,8333.

#### Query 119

> what is the effect of initial axisymmetric deviations from circularity on the non linear (large-deflection) load-deflection response of cylinders under hydrostatic pressure .

- **AP@100:** T1 + TF-IDF = 1.0000, T1 + BM25 = 1.0000, T2 + TF-IDF = 1.0000, T2 + BM25 = 1.0000
- **Term T1 (DF):** `effect` (540), `initi` (109), `axisymmetr` (53), `deviat` (26), `circular` (139), `non` (63), `linear` (147), `larg` (212), `deflect` (87), `load` (200), `respons` (23), `cylind` (178), `hydrostat` (13), `pressur` (552)
- **T2 bỏ thêm:** không có

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 926 | post buckling behaviour of circular cylinderical shells under hydrostatic pressure . | có | 22.050 | `hydrostat` 6.63, `deflect` 4.48, `load` 3.62 |
| 2 | 897 | some results on buckling and postbuckling of cylindrical shells . | không | 21.427 | `hydrostat` 5.41, `initi` 3.89, `axisymmetr` 3.81 |
| 3 | 928 | a new theory for the buckling of thin cylinders under axial compression and bending . | không | 19.506 | `deviat` 4.78, `deflect` 4.08, `initi` 3.75 |
| 4 | 744 | lower buckling load in the non-linear buckling theory of thin shells . | không | 19.442 | `non` 4.58, `load` 3.58, `linear` 3.33 |
| 5 | 1055 | non-linear bending and buckling of circular plates . | không | 18.391 | `non` 5.10, `linear` 3.71, `circular` 3.38 |

Tài liệu liên quan (1 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 926 | post buckling behaviour of circular cylinderical shells under hydrostatic pressure . | 1 | 1 | 80 | `initi`, `circular`, `deflect`, `load`, `hydrostat`, `pressur` | `effect`, `axisymmetr`, `deviat`, `non`, `linear`, `larg`, `respons`, `cylind` |

**Nhận xét:** Bài 926 thiếu 8/14 term của query nhưng vẫn đứng hạng 1, nhờ khớp `hydrostat` (hiếm, DF 13), `deflect` và `load`.

### Query xấu

#### Query 13

> what is the basic mechanism of the transonic aileron buzz .

- **AP@100:** T1 + TF-IDF = 0.0000, T1 + BM25 = 0.0000, T2 + TF-IDF = 0.0000, T2 + BM25 = 0.0000
- **Term T1 (DF):** `basic` (41), `mechan` (46), `transon` (63), `aileron` (9), `buzz` (1)
- **T2 bỏ thêm:** `buzz` (DF 1)

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 496 | a theory of transonic aileron buzz, neglecting viscous effects . | không | 23.547 | `buzz` 10.12, `aileron` 8.29, `transon` 5.14 |
| 2 | 903 | two dimensional transonic unsteady flow with shock waves . | không | 14.317 | `aileron` 7.37, `transon` 3.92, `mechan` 3.03 |
| 3 | 520 | wing-tail interference as a cause of 'magnus' effects on a finned missile . | không | 11.962 | `aileron` 6.10, `basic` 2.98, `mechan` 2.88 |
| 4 | 313 | on alternative forms for the basic equations of transonic flow theory . | không | 9.914 | `transon` 5.17, `basic` 4.74 |
| 5 | 440 | compilation of information on the transonic attachment of flows at the leading edge of ai… | không | 9.498 | `transon` 5.31, `basic` 4.19 |

Tài liệu liên quan (4 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 265 | some instabilities arising from the interaction between shock waves and boundary layer . | >100 | >100 | 49 | — | `basic`, `mechan`, `transon`, `aileron`, `buzz` |
| 311 | a method for predicting the onset of buffeting and other separation effects from wind tun… | >100 | >100 | 107 | — | `basic`, `mechan`, `transon`, `aileron`, `buzz` |
| 64 | unsteady oblique interaction of a shock wave with plane disturbances . | >100 | >100 | 88 | — | `basic`, `mechan`, `transon`, `aileron`, `buzz` |
| 65 | convection of a pattern of vorticity through a shock wave . | >100 | >100 | 49 | — | `basic`, `mechan`, `transon`, `aileron`, `buzz` |

**Nhận xét:** Cả 4 bài liên quan không chứa term nào của query nên không thể được truy xuất. Bài 496 đứng đầu và đúng chủ đề, nhưng mang nhãn −1 trong qrels nên bị tính là không liên quan.

#### Query 22

> did anyone else discover that the turbulent skin friction is not over sensitive to the nature of the variation of the viscosity with temperature .

- **AP@100:** T1 + TF-IDF = 0.0000, T1 + BM25 = 0.0000, T2 + TF-IDF = 0.0000, T2 + BM25 = 0.0000
- **Term T1 (DF):** `anyon` (0), `els` (0), `discov` (5), `turbul` (144), `skin` (95), `friction` (88), `sensit` (16), `natur` (55), `variat` (141), `viscos` (63), `temperatur` (268)
- **T2 bỏ thêm:** không có
- **Không có trong corpus:** `anyon`, `els`

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 125 | measurements of skin friction of the compressible turbulent boundary layer on a cone with… | không | 18.201 | `friction` 5.11, `skin` 4.96, `turbul` 3.32 |
| 2 | 560 | a theoretical study of the effect of upstream transpiration-cooling on the heat transfer… | không | 16.564 | `friction` 4.83, `skin` 4.69, `viscos` 2.67 |
| 3 | 50 | investigation of laminar boundary layer in compressible fluids using the crocco method . | không | 15.550 | `viscos` 4.23, `variat` 3.13, `temperatur` 2.79 |
| 4 | 413 | turbulent skin friction at high mach numbers and reynolds numbers in air and helium . nas… | không | 14.822 | `friction` 4.44, `skin` 4.32, `turbul` 3.66 |
| 5 | 81 | compressible laminar flow and heat transfer about a rotating isothermal disk . | không | 14.817 | `viscos` 3.46, `variat` 3.40, `friction` 3.09 |

Tài liệu liên quan (1 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 68 | some aspects of air-helium simulation and hypersonic approximations . | >100 | >100 | 65 | — | `anyon`, `els`, `discov`, `turbul`, `skin`, `friction`, `sensit`, `natur`, `variat`, `viscos`, `temperatur` |

**Nhận xét:** Bài liên quan 68 không chứa term nào của query. BM25 và TF-IDF chỉ so khớp term, không nhận ra liên hệ về nghĩa.

#### Query 28

> what application has the linear theory design of curved wings .

- **AP@100:** T1 + TF-IDF = 0.0000, T1 + BM25 = 0.0000, T2 + TF-IDF = 0.0000, T2 + BM25 = 0.0000
- **Term T1 (DF):** `applic` (218), `linear` (147), `theori` (456), `design` (144), `curv` (123), `wing` (226)
- **T2 bỏ thêm:** không có

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 367 | control system and analysis and design via the second method of lyapunov . | không | 10.534 | `design` 3.39, `linear` 3.36, `applic` 2.10 |
| 2 | 674 | the shapes and lift-dependent drags on some sweptback wings designed for m= 1. 2. | không | 10.411 | `design` 3.44, `wing` 3.08, `linear` 2.60 |
| 3 | 762 | allowable axial loads and bending moments for inelastic structures under nonuniform tempe… | không | 10.233 | `curv` 4.25, `design` 3.50, `applic` 2.49 |
| 4 | 1051 | the stability of thin-walled unstiffened circular cylinders under axial compression inclu… | không | 10.109 | `curv` 4.25, `design` 3.29, `applic` 1.60 |
| 5 | 683 | the use of conical camber to produce flow attachment at the leading edge of a delta wing… | không | 9.685 | `wing` 3.17, `linear` 3.07, `design` 1.76 |

Tài liệu liên quan (2 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 224 | quasi-cylindrical surfaces with prescribed loadings in the linearised theory of supersoni… | >100 | >100 | 39 | `theori`, `wing` | `applic`, `linear`, `design`, `curv` |
| 279 | supersonic drag calculations for a cylindrical shell wing of semicircular cross section c… | >100 | >100 | 65 | `wing` | `applic`, `linear`, `theori`, `design`, `curv` |

**Nhận xét:** Hai bài liên quan chỉ khớp 2/6 và 1/6 term, đều là term phổ biến (`theori`, `wing`), nên thua các bài khớp `design`, `curv` và `linear`.

## LitSearch

### Chọn term: T1 và T2

| Thống kê | Giá trị |
|---|---:|
| Số term T1 | 91445 |
| Số term T2 | 30965 |
| Term bị bỏ vì DF = 1 | 60480 |
| Term bị bỏ vì DF/N > 0,85 | 0 |
| Term của query bị T2 bỏ | 6 |
| Query có ít nhất một term bị T2 bỏ | 6 |

### Xếp hạng: TF-IDF và BM25 (cùng T1)

- BM25 tốt hơn ở 328 query, kém hơn ở 67 query, bằng nhau ở 202 query.
- BM25 hơn nhiều nhất: query 385, AP 0.0000 → 1.0000. _Is there any paper about style transfer for stories?_
- BM25 thua nhiều nhất: query 103, AP 1.0000 → 0.0263. _Are there any studies investigating sentiment analysis through text-to-graph conversion models that incorporate contextual embeddings?_

### Phrase query bằng PII

| Truy vấn | Số tài liệu |
|---|---:|
| `knowledge distillation` dạng AND (không xét vị trí) | 360 |
| "knowledge distillation" dạng cụm từ | 280 |
| "distillation knowledge" (đảo thứ tự) | 41 |

Câu có thật trong tài liệu 174800781:

> …generated in the original training procedure. In contrast, we propose an online knowledge distillation method. Our method on-the-fly generates a teacher model from checkpoints, guidi…

Tài liệu 102353948 (_White-to-Black: Efficient Distillation of Black-Box Adversarial Attacks_) có đủ các từ nhưng không đứng liền nhau, nên AND trả về còn phrase query thì không.

### Query tốt

#### Query 385

> Is there any paper about style transfer for stories?

- **AP@100:** T1 + TF-IDF = 0.0000, T1 + BM25 = 1.0000, T2 + TF-IDF = 0.0125, T2 + BM25 = 1.0000
- **Term T1 (DF):** `paper` (28322), `style` (1230), `transfer` (2584), `stori` (568)
- **T2 bỏ thêm:** không có

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 251903643 | StoryTrans: Non-Parallel Story Author-Style Transfer with Discourse Representations and C… | có | 18.105 | `style` 6.85, `stori` 5.48, `transfer` 5.29 |
| 2 | 252090065 | Every picture tells a story: Image-grounded controllable stylistic story generation | không | 16.195 | `stori` 9.37, `style` 6.83 |
| 3 | 1994584 | The Effect of Different Writing Tasks on Linguistic Style: A Case Study of the ROC Story… | không | 15.616 | `stori` 8.88, `style` 5.98, `paper` 0.76 |
| 4 | 234763221 | Stylized Story Generation with Style-Guided Planning | không | 15.319 | `stori` 8.86, `style` 6.46 |
| 5 | 252847555 | Using Referring Expression Generation to Model Literary Style | không | 15.295 | `stori` 7.61, `style` 6.83, `paper` 0.86 |

Tài liệu liên quan (1 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 251903643 | StoryTrans: Non-Parallel Story Author-Style Transfer with Discourse Representations and C… | 1 | >100 | 231 | `paper`, `style`, `transfer`, `stori` | — |

**Nhận xét:** Bài liên quan chứa đủ 4 term. BM25 xếp hạng 1, còn TF-IDF xếp ngoài top 100. Bài dài 231 term, trong khi trung bình là khoảng 87, nên nhiều khả năng bị chuẩn hóa cosine phạt độ dài mạnh hơn BM25.

#### Query 432

> Which family of model generally perform the best for the event conceptualization task

- **AP@100:** T1 + TF-IDF = 0.0110, T1 + BM25 = 1.0000, T2 + TF-IDF = 0.0159, T2 + BM25 = 1.0000
- **Term T1 (DF):** `famili` (708), `model` (28080), `gener` (17399), `perform` (18554), `best` (5126), `event` (2161), `conceptu` (770), `task` (22017)
- **T2 bỏ thêm:** không có

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 258557145 | CAT: A Contextualized Conceptualization and Instantiation Framework for Commonsense Reaso… | có | 17.169 | `conceptu` 7.92, `event` 5.56, `model` 1.08 |
| 2 | 1578341 | Event Coreference for Information Extraction | không | 17.096 | `event` 6.10, `conceptu` 5.15, `task` 1.63 |
| 3 | 10070203 | Generating Event Descriptions with SAGE: a Simulation and Generation Environment | không | 16.839 | `event` 5.89, `conceptu` 4.71, `best` 2.69 |
| 4 | 256461322 | Political Event Coding as Text-to-Text Sequence Generation | không | 15.655 | `event` 6.29, `conceptu` 4.59, `gener` 2.24 |
| 5 | 258865260 | GENEVA: Benchmarking Generalizability for Event Argument Extraction with Hundreds of Even… | không | 15.647 | `event` 5.85, `famili` 3.39, `best` 1.90 |

Tài liệu liên quan (1 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 258557145 | CAT: A Contextualized Conceptualization and Instantiation Framework for Commonsense Reaso… | 1 | 91 | 169 | `model`, `gener`, `perform`, `event`, `conceptu`, `task` | `famili`, `best` |

**Nhận xét:** `conceptu` và `event` quyết định điểm, còn term phổ biến như `model` chỉ đóng góp 1,08. BM25 xếp hạng 1, TF-IDF xếp hạng 91.

#### Query 424

> What is a large event-coverage general-domain event argument extraction dataset?

- **AP@100:** T1 + TF-IDF = 0.0132, T1 + BM25 = 1.0000, T2 + TF-IDF = 0.0120, T2 + BM25 = 1.0000
- **Term T1 (DF):** `larg` (9875), `event` (2161), `coverag` (1462), `gener` (17399), `domain` (7845), `argument` (1747), `extract` (8275), `dataset` (11301)
- **T2 bỏ thêm:** không có

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 258865260 | GENEVA: Benchmarking Generalizability for Event Argument Extraction with Hundreds of Even… | có | 24.884 | `argument` 6.00, `event` 5.85, `coverag` 2.84 |
| 2 | 250390839 | DocEE: A Large-Scale and Fine-grained Benchmark for Document-level Event Extraction | không | 21.005 | `event` 6.59, `argument` 5.95, `extract` 3.69 |
| 3 | 12108307 | Automatically Labeled Data Generation for Large Scale Event Extraction | không | 20.745 | `event` 6.39, `coverag` 3.54, `argument` 3.38 |
| 4 | 234347897 | Multi-linguality Helps: Event-Argument Extraction for Disaster Domain in Cross-lingual an… | không | 20.600 | `argument` 6.03, `event` 5.91, `extract` 3.57 |
| 5 | 30963769 | Improving Shared Argument Identification in Japanese Event Relation Knowledge Acquisition | không | 19.408 | `event` 6.60, `argument` 6.42, `dataset` 2.41 |

Tài liệu liên quan (1 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 258865260 | GENEVA: Benchmarking Generalizability for Event Argument Extraction with Hundreds of Even… | 1 | 76 | 157 | `larg`, `event`, `coverag`, `gener`, `domain`, `argument`, `extract`, `dataset` | — |

**Nhận xét:** Bài liên quan khớp đủ 8/8 term, điểm cách xa hạng 2 (24,884 so với 21,005). TF-IDF xếp bài này hạng 76.

### Query xấu

#### Query 246

> Could you suggest research that offers an in-depth examination of the shortcomings associated with pretraining evaluation measures such as BERTScore, particularly regarding their alignment with human evaluative assessments?

- **AP@100:** T1 + TF-IDF = 0.2500, T1 + BM25 = 0.0000, T2 + TF-IDF = 0.2000, T2 + BM25 = 0.0000
- **Term T1 (DF):** `could` (2100), `suggest` (3319), `research` (7936), `offer` (1566), `depth` (683), `examin` (1993), `shortcom` (295), `associ` (2362), `pretrain` (1853), `evalu` (14873), `measur` (4603), `bertscor` (65), `particularli` (1268), `regard` (1192), `align` (3066), `human` (7328), `assess` (2003)
- **T2 bỏ thêm:** không có

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 28841202 | Music, Language, and Computational Modeling: Lessons from the Key-Finding Problem | không | 23.534 | `regard` 5.24, `particularli` 5.16, `offer` 4.88 |
| 2 | 252089573 | Layer or Representation Space: What makes BERT-based Evaluation Metrics Robust? | không | 23.324 | `bertscor` 6.43, `pretrain` 5.82, `examin` 3.24 |
| 3 | 258685435 | NLG Evaluation Metrics Beyond Correlation Analysis: An Empirical Metric Preference Checkl… | không | 23.293 | `bertscor` 7.58, `align` 4.46, `human` 3.91 |
| 4 | 261705995 | Leveraging Large Language Models for Automated Dialogue Analysis | không | 23.162 | `shortcom` 4.51, `depth` 3.80, `human` 3.39 |
| 5 | 241583629 | Understanding the Extent to which Content Quality Metrics Measure the Information Quality… | không | 22.020 | `bertscor` 8.97, `measur` 3.97, `align` 3.96 |

Tài liệu liên quan (1 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 245855878 | A Fine-Grained Analysis of BERTScore | >100 | 4 | 108 | `evalu`, `bertscor`, `human` | `could`, `suggest`, `research`, `offer`, `depth`, `examin`, `shortcom`, `associ`, `pretrain`, `measur`, `particularli`, `regard`, `align`, `assess` |

**Nhận xét:** Query dài và có nhiều từ chung. `regard`, `particularli` và `offer` cộng điểm cao nên một bài về âm nhạc đứng đầu, còn bài liên quan chỉ khớp 3/17 term. TF-IDF xếp bài liên quan hạng 4.

#### Query 36

> Could you suggest studies that employ novel methods for capturing data, specifically in the context of sarcasm detection on social media platforms like Twitter?

- **AP@100:** T1 + TF-IDF = 0.0588, T1 + BM25 = 0.0000, T2 + TF-IDF = 0.0556, T2 + BM25 = 0.0000
- **Term T1 (DF):** `could` (2100), `suggest` (3319), `studi` (9832), `employ` (2518), `novel` (7153), `method` (18055), `captur` (3374), `data` (17507), `specif` (8046), `context` (6668), `sarcasm` (155), `detect` (5298), `social` (2386), `media` (1724), `platform` (1088), `like` (3872), `twitter` (1049)
- **T2 bỏ thêm:** không có

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 226283452 | Modeling Intra and Inter-modality Incongruity for Multi-Modal Sarcasm Detection | không | 34.829 | `sarcasm` 10.24, `platform` 5.17, `detect` 4.01 |
| 2 | 256461020 | Utilizing Weak Supervision to Create S3D: A Sarcasm Annotated Dataset | không | 33.794 | `sarcasm` 10.96, `media` 5.11, `social` 4.65 |
| 3 | 196187316 | Multi-Modal Sarcasm Detection in Twitter with Hierarchical Fusion Model | không | 33.522 | `sarcasm` 10.60, `twitter` 6.58, `detect` 4.22 |
| 4 | 220046222 | Reasoning with Multimodal Sarcastic Tweets via Modeling Cross-Modality Contrast and Seman… | không | 33.002 | `sarcasm` 9.67, `social` 4.85, `media` 4.57 |
| 5 | 52074232 | Sarcasm Analysis Using Conversation Context | không | 32.807 | `sarcasm` 8.40, `media` 4.27, `context` 3.99 |

Tài liệu liên quan (1 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 221970454 | Reactive Supervision: A New Method for Collecting Sarcasm Data | >100 | 17 | 67 | `novel`, `method`, `data`, `sarcasm`, `detect` | `could`, `suggest`, `studi`, `employ`, `captur`, `specif`, `context`, `social`, `media`, `platform`, `like`, `twitter` |

**Nhận xét:** Top 5 đều về sarcasm nhưng không phải bài trong qrels. Query dùng "capturing data", còn tiêu đề bài liên quan dùng "Collecting", và bài chỉ khớp 5/17 term.

#### Query 169

> Could you recommend research that investigates generative modeling approaches for event extraction, specifically focusing on leveraging large pre-trained language models to reduce the complexity of template engineering?

- **AP@100:** T1 + TF-IDF = 0.0250, T1 + BM25 = 0.0000, T2 + TF-IDF = 0.0213, T2 + BM25 = 0.0000
- **Term T1 (DF):** `could` (2100), `recommend` (642), `research` (7936), `investig` (5128), `gener` (17399), `model` (28080), `approach` (17754), `event` (2161), `extract` (8275), `specif` (8046), `focus` (3195), `leverag` (2961), `larg` (9875), `pre` (3886), `train` (16378), `languag` (23977), `reduc` (3044), `complex` (4716), `templat` (578), `engin` (1586)
- **T2 bỏ thêm:** không có

Top 5 của T1 + BM25:

| Hạng | ID | Tiêu đề | Liên quan | Điểm | Term đóng góp nhiều nhất |
|---:|---|---|---|---:|---|
| 1 | 257154221 | TCG-Event: Effective Task Conditioning for Generation-based Event Extraction | không | 31.218 | `event` 6.54, `templat` 4.30, `complex` 3.37 |
| 2 | 6341459 | Event Schema Induction with a Probabilistic Entity-Driven Model | không | 25.708 | `templat` 6.15, `event` 5.86, `research` 2.73 |
| 3 | 11784184 | Focusing on Scenario Recognition in Information Extraction | không | 25.281 | `templat` 8.18, `engin` 4.53, `focus` 3.67 |
| 4 | 259187807 | Building blocks for complex tasks: Robust generative event extraction for radiology repor… | không | 25.033 | `reduc` 4.01, `complex` 3.43, `event` 3.18 |
| 5 | 14282973 | Closing the Gap: Learning-Based Information Extraction Rivaling Knowledge-Engineering Met… | không | 24.998 | `templat` 6.82, `engin` 5.36, `could` 4.96 |

Tài liệu liên quan (1 bài, hiện tối đa 5):

| ID | Tiêu đề | Hạng BM25 | Hạng TF-IDF | Số term của bài | Term query có trong bài | Term query thiếu |
|---|---|---:|---:|---:|---|---|
| 235458429 | TEXT2EVENT: Controllable Sequence-to-Structure Generation for End-to-end Event Extraction | >100 | 40 | 96 | `gener`, `model`, `event`, `extract`, `specif`, `complex` | `could`, `recommend`, `research`, `investig`, `approach`, `focus`, `leverag`, `larg`, `pre`, `train`, `languag`, `reduc`, `templat`, `engin` |

**Nhận xét:** Bài liên quan chỉ khớp 6/20 term và thiếu `templat`, `engin`. Trong top 5, bốn bài được cộng điểm nhiều nhờ `templat`, hai bài trong đó còn nhờ `engin`.
