# Error Analysis & Real Corpus Examples (Run `issue1_review_run`)

## 1. Best Configuration Selection

Selection rule: maximize `MAP@100`, break ties by `nDCG@10` descending, then `latency_mean_ms` ascending.

- **cranfield**: `E8` (`T2 / PII / bm25`) — MAP@100=0.301329, nDCG@10=0.305654, P@10=0.236444, MRR@100=0.545838, mean latency=0.0654 ms
- **litsearch**: `E4` (`T2 / II / bm25`) — MAP@100=0.387936, nDCG@10=0.423091, P@10=0.057789, MRR@100=0.39393, mean latency=0.4715 ms

## 2. Real T1 vs T2 Term Selection Examples

### Cranfield Example: Doc `311` & Query `13`
- **Document Title**: a method for predicting the onset of buffeting and other separation effects from wind tunnel tests on rigid models .
- **Document Snippet**: the method is based on the observation of the divergence that occurs in the variation of mean static pressure at the trailing edge of an aircraft wing at the critical stage in the development of boundary-layer separation when its influence first spreads to the trailing edge and thereby to the overall flow . the significance of the trailing-edge pressure variations and their connection with the eff...
- **Query Text**: `what is the basic mechanism of the transonic aileron buzz .`
- **Query Raw Tokens**: `['what', 'is', 'the', 'basic', 'mechanism', 'of', 'the', 'transonic', 'aileron', 'buzz']`
- **Query After T1**: `['basic', 'mechan', 'transon', 'aileron', 'buzz']`
- **Query After T2**: `['basic', 'mechan', 'transon', 'aileron']`

| Token (Query) | Raw DF | Stemmed | T1 DF | Kept T1? | Kept T2? | Removal Reason |
|---|---:|---|---:|:---:|:---:|---|
| `what` | 16 | `-` | - | No | No | stopword |
| `is` | 1151 | `-` | - | No | No | stopword |
| `the` | 1391 | `-` | - | No | No | stopword |
| `basic` | 37 | `basic` | 41 | Yes | Yes | kept |
| `mechanism` | 25 | `mechan` | 46 | Yes | Yes | kept |
| `of` | 1394 | `-` | - | No | No | stopword |
| `the` | 1391 | `-` | - | No | No | stopword |
| `transonic` | 63 | `transon` | 63 | Yes | Yes | kept |
| `aileron` | 8 | `aileron` | 9 | Yes | Yes | kept |
| `buzz` | 1 | `buzz` | 1 | Yes | No | df<2 (df=1) |

Sample removed tokens from Document `311` (T2 DF removals: 1, T1 stopwords: 81; up to 10 each shown):

| Position | Field | Raw Token | Raw DF | Stemmed | T1 DF | Reason |
|---:|---|---|---:|---|---:|---|
| 113 | text | `warning` | 1 | `warn` | 1 | df<2 (df=1) |
| 0 | title | `a` | 1304 | `-` | - | stopword |
| 2 | title | `for` | 1144 | `-` | - | stopword |
| 4 | title | `the` | 1391 | `-` | - | stopword |
| 6 | title | `of` | 1394 | `-` | - | stopword |
| 8 | title | `and` | 1322 | `-` | - | stopword |
| 9 | title | `other` | 201 | `-` | - | stopword |
| 12 | title | `from` | 621 | `-` | - | stopword |
| 16 | title | `on` | 911 | `-` | - | stopword |
| 20 | text | `the` | 1391 | `-` | - | stopword |
| 22 | text | `is` | 1151 | `-` | - | stopword |

### Litsearch Example: Doc `252815403` & Query `99`
- **Document Title**: Contrastive Video-Language Learning with Fine-grained Frame Sampling
- **Document Snippet**: Despite recent progress in video and language representation learning, the weak or sparse correspondence between the two modalities remains a bottleneck in the area. Most videolanguage models are trained via pair-level loss to predict whether a pair of video and text is aligned. However, even in paired video-text segments, only a subset of the frames are semantically relevant to the corresponding ...
- **Query Text**: `Are there any papers on training video-language models with contrastive approahes and evaluation on temporal localization tasks?`
- **Query Raw Tokens**: `['are', 'there', 'any', 'papers', 'on', 'training', 'video', 'language', 'models', 'with', 'contrastive', 'approahes', 'and', 'evaluation', 'on', 'temporal', 'localization', 'tasks']`
- **Query After T1**: `['paper', 'train', 'video', 'languag', 'model', 'contrast', 'approah', 'evalu', 'tempor', 'local', 'task']`
- **Query After T2**: `['paper', 'train', 'video', 'languag', 'model', 'contrast', 'evalu', 'tempor', 'local', 'task']`

| Token (Query) | Raw DF | Stemmed | T1 DF | Kept T1? | Kept T2? | Removal Reason |
|---|---:|---|---:|:---:|:---:|---|
| `are` | 33567 | `-` | - | No | No | stopword |
| `there` | 6003 | `-` | - | No | No | stopword |
| `any` | 4703 | `-` | - | No | No | stopword |
| `papers` | 979 | `paper` | 31809 | Yes | Yes | kept |
| `on` | 47515 | `-` | - | No | No | stopword |
| `training` | 12393 | `train` | 18226 | Yes | Yes | kept |
| `video` | 783 | `video` | 957 | Yes | Yes | kept |
| `language` | 26134 | `languag` | 28920 | Yes | Yes | kept |
| `models` | 18606 | `model` | 31257 | Yes | Yes | kept |
| `with` | 40874 | `-` | - | No | No | stopword |
| `contrastive` | 766 | `contrast` | 2390 | Yes | Yes | kept |
| `approahes` | 0 | `approah` | 0 | Yes | No | df<2 (df=0) |
| `and` | 60869 | `-` | - | No | No | stopword |
| `evaluation` | 9722 | `evalu` | 17123 | Yes | Yes | kept |
| `on` | 47515 | `-` | - | No | No | stopword |
| `temporal` | 1319 | `tempor` | 1387 | Yes | Yes | kept |
| `localization` | 163 | `local` | 2428 | Yes | Yes | kept |
| `tasks` | 11095 | `task` | 24979 | Yes | Yes | kept |

Sample removed tokens from Document `252815403` (T2 DF removals: 3, T1 stopwords: 61; up to 10 each shown):

| Position | Field | Raw Token | Raw DF | Stemmed | T1 DF | Reason |
|---:|---|---|---:|---|---:|---|
| 92 | text | `fineco` | 1 | `fineco` | 1 | df<2 (df=1) |
| 150 | text | `fineco` | 1 | `fineco` | 1 | df<2 (df=1) |
| 167 | text | `fineco` | 1 | `fineco` | 1 | df<2 (df=1) |
| 4 | title | `with` | 40874 | `-` | - | stopword |
| 13 | text | `in` | 58055 | `-` | - | stopword |
| 15 | text | `and` | 60869 | `-` | - | stopword |
| 19 | text | `the` | 62348 | `-` | - | stopword |
| 21 | text | `or` | 17655 | `-` | - | stopword |
| 24 | text | `between` | 13311 | `-` | - | stopword |
| 25 | text | `the` | 62348 | `-` | - | stopword |
| 29 | text | `a` | 60348 | `-` | - | stopword |
| 31 | text | `in` | 58055 | `-` | - | stopword |
| 32 | text | `the` | 62348 | `-` | - | stopword |

## 3. Good and Bad Query Diagnostics

Selection criterion: top 3 highest-`AP@100` queries (good) and bottom 3 lowest-`AP@100` queries (bad) on each dataset's best configuration (`MAP@100` primary criterion).

### Cranfield (`E8`: T2 / PII / bm25)

#### Good Queries

- **Query `119`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.1000`, `Rel=1/1`): what is the effect of initial axisymmetric deviations from circularity on the non linear (large-deflection) load-deflection response of cylinders under hydrostatic pressure .
  - Processed terms & DF: `{'effect': 540, 'initi': 109, 'axisymmetr': 53, 'deviat': 26, 'circular': 139, 'non': 63, 'linear': 147, 'larg': 212, 'deflect': 87, 'load': 200, 'respons': 23, 'cylind': 178, 'hydrostat': 13, 'pressur': 552}`
  - Top 3 retrieved:
    - Rank 1: `926` (score=22.183454, rel=True, grade=4, dl=79) contribs={'hydrostat': 6.6711, 'deflect': 4.5063, 'load': 3.634, 'circular': 3.3151, 'initi': 2.7198, 'pressur': 1.3372} — *post buckling behaviour of circular cylinderical shells under hydrostatic pressure .*
    - Rank 2: `897` (score=21.504859, rel=False, grade=0, dl=60) contribs={'hydrostat': 5.4364, 'initi': 3.8962, 'axisymmetr': 3.8239, 'circular': 3.5261, 'load': 2.2767, 'effect': 1.4558, 'pressur': 1.0897} — *some results on buckling and postbuckling of cylindrical shells .*
    - Rank 3: `744` (score=19.508584, rel=False, grade=0, dl=69) contribs={'non': 4.5907, 'load': 3.5849, 'linear': 3.3402, 'deflect': 3.1043, 'circular': 2.5822, 'cylind': 2.3063} — *lower buckling load in the non-linear buckling theory of thin shells .*
  - Gold relevant docs (up to 3 shown):
    - Gold `926` (grade=4, rank=1, score=22.183454, dl=79): matched=['circular', 'deflect', 'hydrostat', 'initi', 'load', 'pressur'], missed=['axisymmetr', 'cylind', 'deviat', 'effect', 'larg', 'linear', 'non', 'respons'] — *post buckling behaviour of circular cylinderical shells under hydrostatic pressure .*
- **Query `173`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.2000`, `Rel=2/2`): references on lyapunov's method on the stability of linear differential equations with periodic coefficients .
  - Processed terms & DF: `{'refer': 58, 'lyapunov': 2, 'method': 455, 'stabil': 120, 'linear': 147, 'differenti': 104, 'equat': 400, 'period': 29, 'coeffici': 224}`
  - Top 3 retrieved:
    - Rank 1: `367` (score=23.451481, rel=True, grade=1, dl=61) contribs={'lyapunov': 9.6411, 'stabil': 3.7374, 'linear': 3.4294, 'differenti': 3.0243, 'equat': 1.9077, 'method': 1.7116} — *control system and analysis and design via the second method of lyapunov .*
    - Rank 2: `451` (score=20.300098, rel=True, grade=1, dl=36) contribs={'period': 5.1563, 'stabil': 4.0778, 'linear': 4.0737, 'coeffici': 3.0435, 'equat': 2.0814, 'method': 1.8675} — *liapunov's methods in automatic control theory .*
    - Rank 3: `532` (score=18.057441, rel=False, grade=0, dl=30) contribs={'lyapunov': 11.6371, 'stabil': 4.5111, 'method': 1.9092} — *pitch-yaw stability of a missile oscillating in roll via the second method of lyapunov .*
  - Gold relevant docs (up to 3 shown):
    - Gold `367` (grade=1, rank=1, score=23.451481, dl=61): matched=['differenti', 'equat', 'linear', 'lyapunov', 'method', 'stabil'], missed=['coeffici', 'period', 'refer'] — *control system and analysis and design via the second method of lyapunov .*
    - Gold `451` (grade=1, rank=2, score=20.300098, dl=36): matched=['coeffici', 'equat', 'linear', 'method', 'period', 'stabil'], missed=['differenti', 'lyapunov', 'refer'] — *liapunov's methods in automatic control theory .*
- **Query `15`** (`AP@100=1.0000`, `nDCG@10=0.7098`, `P@10=0.2000`, `Rel=2/2`): material properties of photoelastic materials .
  - Processed terms & DF: `{'materi': 69, 'properti': 111}`
  - Top 3 retrieved:
    - Rank 1: `463` (score=8.950274, rel=True, grade=1, dl=58) contribs={'materi': 4.622, 'properti': 4.3282} — *physical properties of plastics for photo-thermoelastic investigation .*
    - Rank 2: `462` (score=8.315203, rel=True, grade=3, dl=88) contribs={'materi': 4.7784, 'properti': 3.5368} — *photo-thermoelasticity .*
    - Rank 3: `1025` (score=8.281037, rel=False, grade=0, dl=108) contribs={'materi': 4.9484, 'properti': 3.3326} — *note on creep buckling of columns .*
  - Gold relevant docs (up to 3 shown):
    - Gold `462` (grade=3, rank=2, score=8.315203, dl=88): matched=['materi', 'properti'], missed=[] — *photo-thermoelasticity .*
    - Gold `463` (grade=1, rank=1, score=8.950274, dl=58): matched=['materi', 'properti'], missed=[] — *physical properties of plastics for photo-thermoelastic investigation .*

#### Bad Queries

- **Query `124`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/4`): in what areas, other than low density wind tunnel flows, is viscous compressible flow in slender channels a problem . what analytical investigations have been made of the stability of conical shells . how do the results compare with experiment .
  - Processed terms & DF: `{'area': 59, 'low': 154, 'densiti': 88, 'wind': 127, 'tunnel': 180, 'flow': 730, 'viscou': 122, 'compress': 199, 'slender': 96, 'channel': 17, 'problem': 323, 'analyt': 106, 'investig': 361, 'made': 351, 'stabil': 120, 'conic': 67, 'shell': 106, 'result': 691, 'compar': 247, 'experi': 152}`
  - Top 3 retrieved:
    - Rank 1: `941` (score=26.717925, rel=False, grade=0, dl=60) contribs={'channel': 8.4104, 'slender': 4.5526, 'viscou': 3.7247, 'compress': 3.3167, 'analyt': 3.0176, 'made': 1.6193, 'flow': 1.2497, 'result': 0.8269} — *viscous compressible and incompressible flow in slender channels .*
    - Rank 2: `898` (score=19.983872, rel=False, grade=0, dl=31) contribs={'conic': 5.1345, 'shell': 4.3625, 'experi': 3.7547, 'stabil': 3.3755, 'compar': 2.3852, 'result': 0.9715} — *a survey of buckling theory and experiment for circular conical shells of constant thickness .*
    - Rank 3: `516` (score=19.805055, rel=False, grade=0, dl=65) contribs={'wind': 4.0285, 'stabil': 3.6881, 'tunnel': 3.6602, 'low': 2.5173, 'compar': 1.9793, 'made': 1.5788, 'investig': 1.5467, 'result': 0.8062} — *free-flight measurements of the dynamic longitudinal stability characteristics of a wind tunnel interference model (m=0 .92 to 1. 35) .*
  - Gold relevant docs (up to 3 shown):
    - Gold `964` (grade=3, rank=None, score=0.0, dl=83): matched=['experi', 'flow', 'result'], missed=['analyt', 'area', 'channel', 'compar', 'compress', 'conic', 'densiti', 'investig', 'low', 'made', 'problem', 'shell', 'slender', 'stabil', 'tunnel', 'viscou', 'wind'] — *on the theory of discharge coefficients for round entrance flowmeters and venturis .*
    - Gold `965` (grade=3, rank=None, score=0.0, dl=47): matched=['analyt', 'flow', 'result'], missed=['area', 'channel', 'compar', 'compress', 'conic', 'densiti', 'experi', 'investig', 'low', 'made', 'problem', 'shell', 'slender', 'stabil', 'tunnel', 'viscou', 'wind'] — *analytic determination of discharge coefficients of flow nozzles .*
    - Gold `967` (grade=2, rank=None, score=0.0, dl=78): matched=['compress', 'flow', 'made', 'result', 'viscou'], missed=['analyt', 'area', 'channel', 'compar', 'conic', 'densiti', 'experi', 'investig', 'low', 'problem', 'shell', 'slender', 'stabil', 'tunnel', 'wind'] — *a study of laminar compressible viscous pipe flow accelerated by an axial body force, with application to magnetogasdynamics .*
- **Query `13`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/4`): what is the basic mechanism of the transonic aileron buzz .
  - Processed terms & DF: `{'basic': 41, 'mechan': 46, 'transon': 63, 'aileron': 9}`
  - Top 3 retrieved:
    - Rank 1: `903` (score=14.265085, rel=False, grade=0, dl=123) contribs={'aileron': 7.3466, 'transon': 3.9049, 'mechan': 3.0135} — *two dimensional transonic unsteady flow with shock waves .*
    - Rank 2: `496` (score=13.526684, rel=False, grade=0, dl=67) contribs={'aileron': 8.352, 'transon': 5.1746} — *a theory of transonic aileron buzz, neglecting viscous effects .*
    - Rank 3: `520` (score=11.955355, rel=False, grade=0, dl=135) contribs={'aileron': 6.1002, 'basic': 2.9757, 'mechan': 2.8795} — *wing-tail interference as a cause of 'magnus' effects on a finned missile .*
  - Gold relevant docs (up to 3 shown):
    - Gold `265` (grade=2, rank=None, score=0.0, dl=49): matched=[], missed=['aileron', 'basic', 'mechan', 'transon'] — *some instabilities arising from the interaction between shock waves and boundary layer .*
    - Gold `311` (grade=4, rank=None, score=0.0, dl=106): matched=[], missed=['aileron', 'basic', 'mechan', 'transon'] — *a method for predicting the onset of buffeting and other separation effects from wind tunnel tests on rigid models .*
    - Gold `64` (grade=2, rank=None, score=0.0, dl=91): matched=[], missed=['aileron', 'basic', 'mechan', 'transon'] — *unsteady oblique interaction of a shock wave with plane disturbances .*
- **Query `44`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/3`): what are the details of the rigorous kinetic theory of gases . (chapman-enskog theory) .
  - Processed terms & DF: `{'detail': 105, 'rigor': 10, 'kinet': 25, 'theori': 456, 'gase': 38, 'chapman': 12}`
  - Top 3 retrieved:
    - Rank 1: `103` (score=11.549141, rel=False, grade=0, dl=62) contribs={'kinet': 6.0829, 'gase': 4.1664, 'theori': 1.2998} — *theory of mixing and chemical reaction in the opposed jet diffusion flame .*
    - Rank 2: `1199` (score=10.753645, rel=False, grade=0, dl=140) contribs={'kinet': 4.8293, 'gase': 4.3327, 'theori': 1.5916} — *theoretical investigations of a supersonic laminar boundary layer with foreign-gas injection .*
    - Rank 3: `108` (score=10.266733, rel=False, grade=0, dl=59) contribs={'kinet': 4.7159, 'gase': 4.2309, 'theori': 1.32} — *properties of the confluent hypergeometric function .*
  - Gold relevant docs (up to 3 shown):
    - Gold `302` (grade=3, rank=None, score=0.0, dl=75): matched=[], missed=['chapman', 'detail', 'gase', 'kinet', 'rigor', 'theori'] — *approximations for the thermodynamic and transport properties of high temperature air .*
    - Gold `436` (grade=3, rank=None, score=0.0, dl=40): matched=[], missed=['chapman', 'detail', 'gase', 'kinet', 'rigor', 'theori'] — *heat transfer in planetary atmospheres at super-satellite speeds .*
    - Gold `437` (grade=4, rank=None, score=0.0, dl=43): matched=[], missed=['chapman', 'detail', 'gase', 'kinet', 'rigor', 'theori'] — *hypervelocity stagnation point heat transfer .*

### Litsearch (`E4`: T2 / II / bm25)

#### Good Queries

- **Query `100`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.1000`, `Rel=1/1`): Are there any recent papers investigating the use of expert and anti-expert models together to guide text generation and mitigate toxic output?
  - Processed terms & DF: `{'recent': 8570, 'paper': 31809, 'investig': 5840, 'use': 38908, 'expert': 1628, 'anti': 90, 'model': 31257, 'togeth': 1743, 'guid': 1465, 'text': 17601, 'gener': 20106, 'mitig': 796, 'toxic': 176, 'output': 4288}`
  - Top 3 retrieved:
    - Rank 1: `235313967` (score=29.111161, rel=True, grade=1, dl=95) contribs={'anti': 11.4967, 'expert': 7.257, 'output': 2.9405, 'text': 2.266, 'recent': 2.188, 'gener': 2.1812, 'model': 0.7819} — *DEXPERTS: Decoding-Time Controlled Text Generation with Experts and Anti-Experts*
    - Rank 2: `244117167` (score=24.864031, rel=False, grade=0, dl=140) contribs={'toxic': 11.5372, 'anti': 8.5765, 'investig': 2.2273, 'text': 1.2022, 'model': 0.6686, 'paper': 0.6523} — *Annotators with Attitudes: How Annotator Beliefs And Identities Bias Toxic Language Detection*
    - Rank 3: `248811664` (score=24.400661, rel=False, grade=0, dl=146) contribs={'toxic': 10.113, 'mitig': 5.658, 'recent': 2.5954, 'text': 1.9348, 'gener': 1.8869, 'model': 0.9275, 'use': 0.6452, 'paper': 0.6399} — *Mitigating Toxic Degeneration with Empathetic Data: Exploring the Relationship Between Toxicity and Empathy*
  - Gold relevant docs (up to 3 shown):
    - Gold `235313967` (grade=1, rank=1, score=29.111161, dl=95): matched=['anti', 'expert', 'gener', 'model', 'output', 'recent', 'text'], missed=['guid', 'investig', 'mitig', 'paper', 'togeth', 'toxic', 'use'] — *DEXPERTS: Decoding-Time Controlled Text Generation with Experts and Anti-Experts*
- **Query `108`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.1000`, `Rel=1/1`): Can you recommend a dialogue summarization dataset mined from broadcast interviews on the TV or radio?
  - Processed terms & DF: `{'recommend': 770, 'dialogu': 2920, 'summar': 2523, 'dataset': 12395, 'mine': 1543, 'broadcast': 233, 'interview': 177, 'tv': 186, 'radio': 80}`
  - Top 3 retrieved:
    - Rank 1: `232185439` (score=31.733802, rel=True, grade=1, dl=82) contribs={'interview': 10.5246, 'radio': 7.6345, 'summar': 5.4412, 'dialogu': 5.1955, 'dataset': 2.9381} — *MEDIASUM: A Large-scale Media Interview Dataset for Dialogue Summarization*
    - Rank 2: `8275098` (score=25.175792, rel=False, grade=0, dl=50) contribs={'interview': 11.0732, 'recommend': 8.5627, 'dialogu': 5.5399} — *Interview and Delivery: Dialogue Strategies for Conversational Recommender Systems*
    - Rank 3: `3841900` (score=24.549107, rel=False, grade=0, dl=79) contribs={'radio': 7.7263, 'tv': 6.7547, 'broadcast': 6.4948, 'dialogu': 3.5733} — *CMDMC: A Diachronic Digital Museum of Chinese Mandarin*
  - Gold relevant docs (up to 3 shown):
    - Gold `232185439` (grade=1, rank=1, score=31.733802, dl=82): matched=['dataset', 'dialogu', 'interview', 'radio', 'summar'], missed=['broadcast', 'mine', 'recommend', 'tv'] — *MEDIASUM: A Large-scale Media Interview Dataset for Dialogue Summarization*
- **Query `116`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.1000`, `Rel=1/1`): Could you recommend a paper that builds a writing assistant with autocomplete capabilities conditioned on user intent?
  - Processed terms & DF: `{'could': 2728, 'recommend': 770, 'paper': 31809, 'build': 5592, 'write': 1465, 'assist': 1478, 'autocomplet': 11, 'capabl': 2510, 'condit': 3116, 'user': 6170, 'intent': 946}`
  - Top 3 retrieved:
    - Rank 1: `233231544` (score=35.587594, rel=True, grade=1, dl=110) contribs={'autocomplet': 8.8739, 'assist': 6.9722, 'write': 6.7725, 'intent': 6.7242, 'user': 3.7346, 'build': 2.5101} — *IGA: An Intent-Guided Authoring Assistant*
    - Rank 2: `259370527` (score=23.628273, rel=False, grade=0, dl=67) contribs={'write': 7.4518, 'assist': 7.1379, 'recommend': 5.3726, 'user': 3.6659} — *Effidit: An Assistant for Improving Writing Efficiency*
    - Rank 3: `259088686` (score=22.440943, rel=False, grade=0, dl=106) contribs={'recommend': 7.1047, 'write': 5.3502, 'assist': 5.3377, 'user': 3.3152, 'paper': 1.3333} — *SCILIT: A Platform for Joint Scientific Literature Discovery, Summarization and Citation Generation*
  - Gold relevant docs (up to 3 shown):
    - Gold `233231544` (grade=1, rank=1, score=35.587594, dl=110): matched=['assist', 'autocomplet', 'build', 'intent', 'user', 'write'], missed=['capabl', 'condit', 'could', 'paper', 'recommend'] — *IGA: An Intent-Guided Authoring Assistant*

#### Bad Queries

- **Query `18`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/4`): Can you recommend some literature that focuses on dependency-based models for relation extraction, especially those that utilize dependency parsing to capture non-local syntactic relations?
  - Processed terms & DF: `{'recommend': 770, 'literatur': 1864, 'focus': 3943, 'depend': 6741, 'base': 27983, 'model': 31257, 'relat': 10499, 'extract': 9580, 'especi': 2616, 'util': 3434, 'pars': 5392, 'captur': 3825, 'non': 5336, 'local': 2428, 'syntact': 5801}`
  - Top 3 retrieved:
    - Rank 1: `184487889` (score=26.595729, rel=False, grade=0, dl=100) contribs={'local': 5.6919, 'depend': 3.9171, 'non': 3.5733, 'extract': 3.3062, 'relat': 3.2849, 'captur': 3.008, 'syntact': 2.5638, 'model': 1.2507} — *Inter-sentence Relation Extraction with Document-level Graph Convolutional Neural Network*
    - Rank 2: `15246778` (score=22.360276, rel=False, grade=0, dl=119) contribs={'depend': 3.9933, 'pars': 3.8851, 'relat': 3.0594, 'util': 2.918, 'captur': 2.8105, 'syntact': 2.3955, 'extract': 1.8956, 'base': 1.4028} — *A Position Encoding Convolutional Neural Network Based on Dependency Tree for Relation Classification*
    - Rank 3: `2253256` (score=22.059234, rel=False, grade=0, dl=100) contribs={'pars': 3.5583, 'local': 3.4927, 'relat': 3.3837, 'util': 3.123, 'extract': 3.09, 'captur': 3.008, 'depend': 2.4036} — *Omni-word Feature and Soft Constraint for Chinese Relation Extraction*
  - Gold relevant docs (up to 3 shown):
    - Gold `1774259` (grade=1, rank=None, score=0.0, dl=94): matched=['depend', 'model', 'relat'], missed=['base', 'captur', 'especi', 'extract', 'focus', 'literatur', 'local', 'non', 'pars', 'recommend', 'syntact', 'util'] — *Bidirectional Recurrent Convolutional Neural Network for Relation Classification*
    - Gold `2476229` (grade=1, rank=None, score=0.0, dl=116): matched=['base', 'captur', 'depend', 'extract', 'model', 'relat'], missed=['especi', 'focus', 'literatur', 'local', 'non', 'pars', 'recommend', 'syntact', 'util'] — *End-to-End Relation Extraction using LSTMs on Sequences and Tree Structures*
    - Gold `52115592` (grade=1, rank=None, score=0.0, dl=99): matched=['depend', 'extract', 'literatur', 'model', 'relat'], missed=['base', 'captur', 'especi', 'focus', 'local', 'non', 'pars', 'recommend', 'syntact', 'util'] — *N -ary Relation Extraction using Graph State LSTM*
- **Query `23`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/3`): Can you suggest literature on enhanced semantic parsing methods that focus on generating high-quality meaning representations and utilize knowledge-constrained decoding under specific grammar rules?
  - Processed terms & DF: `{'suggest': 3869, 'literatur': 1864, 'enhanc': 2641, 'semant': 11787, 'pars': 5392, 'method': 20143, 'focu': 3995, 'gener': 20106, 'high': 6109, 'qualiti': 6323, 'mean': 5665, 'represent': 9554, 'util': 3434, 'knowledg': 8803, 'constrain': 1068, 'decod': 2314, 'specif': 9592, 'grammar': 3988, 'rule': 4195}`
  - Top 3 retrieved:
    - Rank 1: `15412473` (score=30.906318, rel=False, grade=0, dl=72) contribs={'decod': 3.9532, 'enhanc': 3.7959, 'mean': 3.7487, 'represent': 3.4567, 'pars': 2.9468, 'high': 2.7983, 'qualiti': 2.7573, 'specif': 2.2615, 'semant': 2.0164, 'gener': 1.7926, 'method': 1.3788} — *Language to Logical Form with Neural Attention*
    - Rank 2: `235417352` (score=29.835473, rel=False, grade=0, dl=95) contribs={'decod': 6.0666, 'constrain': 5.9582, 'pars': 4.6542, 'semant': 3.4351, 'mean': 2.6379, 'represent': 2.0699, 'specif': 2.0656, 'gener': 1.6886, 'method': 1.2594} — *From Paraphrasing to Semantic Parsing: Unsupervised Semantic Parsing via Synchronous Semantic Decoding*
    - Rank 3: `236477930` (score=29.584573, rel=False, grade=0, dl=103) contribs={'decod': 5.3676, 'grammar': 4.8077, 'constrain': 4.3205, 'pars': 4.0012, 'mean': 2.5607, 'semant': 2.4167, 'knowledg': 2.0957, 'represent': 2.0094, 'specif': 2.0052} — *Grammar-Constrained Neural Semantic Parsing with LR Parsers*
  - Gold relevant docs (up to 3 shown):
    - Gold `12718048` (grade=1, rank=None, score=0.0, dl=79): matched=['gener', 'grammar', 'knowledg', 'method', 'pars', 'semant'], missed=['constrain', 'decod', 'enhanc', 'focu', 'high', 'literatur', 'mean', 'qualiti', 'represent', 'rule', 'specif', 'suggest', 'util'] — *A Syntactic Neural Model for General-Purpose Code Generation*
    - Gold `1675452` (grade=1, rank=None, score=0.0, dl=97): matched=['decod', 'gener', 'grammar', 'method', 'pars', 'semant', 'suggest'], missed=['constrain', 'enhanc', 'focu', 'high', 'knowledg', 'literatur', 'mean', 'qualiti', 'represent', 'rule', 'specif', 'util'] — *Neural Semantic Parsing with Type Constraints for Semi-Structured Tables*
    - Gold `16911296` (grade=1, rank=None, score=0.0, dl=95): matched=['grammar', 'pars', 'represent', 'semant'], missed=['constrain', 'decod', 'enhanc', 'focu', 'gener', 'high', 'knowledg', 'literatur', 'mean', 'method', 'qualiti', 'rule', 'specif', 'suggest', 'util'] — *Sequence-based Structured Prediction for Semantic Parsing*
- **Query `150`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/2`): Could you recommend research that analyses prompt tuning as a method to improve the generalizability of pre-trained models while avoiding catastrophic forgetting?
  - Processed terms & DF: `{'could': 2728, 'recommend': 770, 'research': 10811, 'analys': 2850, 'prompt': 749, 'tune': 2958, 'method': 20143, 'improv': 16193, 'generaliz': 323, 'pre': 4491, 'train': 18226, 'model': 31257, 'avoid': 1157, 'catastroph': 170, 'forget': 222}`
  - Top 3 retrieved:
    - Rank 1: `247446604` (score=40.34377, rel=False, grade=0, dl=107) contribs={'forget': 9.7437, 'prompt': 7.6547, 'catastroph': 6.1663, 'avoid': 5.6702, 'tune': 4.3451, 'pre': 2.7652, 'train': 1.7776, 'method': 1.2049, 'model': 1.016} — *Continual Prompt Tuning for Dialog State Tracking*
    - Rank 2: `238582879` (score=38.02437, rel=False, grade=0, dl=112) contribs={'forget': 10.4517, 'catastroph': 9.4228, 'prompt': 6.208, 'pre': 4.7538, 'train': 2.3228, 'improv': 1.9211, 'method': 1.6166, 'model': 1.3275} — *Improving Gender Fairness of Pre-Trained Language Models without Catastrophic Forgetting*
    - Rank 3: `249062610` (score=32.402582, rel=False, grade=0, dl=146) contribs={'catastroph': 8.8692, 'forget': 8.4712, 'prompt': 6.655, 'tune': 5.0021, 'method': 1.4938, 'improv': 1.2554, 'model': 0.6559} — *Overcoming Catastrophic Forgetting in Zero-Shot Cross-Lingual Generation*
  - Gold relevant docs (up to 3 shown):
    - Gold `230433941` (grade=1, rank=None, score=0.0, dl=127): matched=['model', 'prompt', 'train', 'tune'], missed=['analys', 'avoid', 'catastroph', 'could', 'forget', 'generaliz', 'improv', 'method', 'pre', 'recommend', 'research'] — *Prefix-Tuning: Optimizing Continuous Prompts for Generation*
    - Gold `233296808` (grade=1, rank=None, score=0.0, dl=186): matched=['method', 'model', 'prompt', 'tune'], missed=['analys', 'avoid', 'catastroph', 'could', 'forget', 'generaliz', 'improv', 'pre', 'recommend', 'research', 'train'] — *The Power of Scale for Parameter-Efficient Prompt Tuning*

## 4. Real LitSearch Abstract Phrase Query Example (II vs PII)

- **Paper ID**: `263605472`
- **Title**: MULTI-TASK LEARNING WITH 3D-AWARE REGULARIZATION
- **Abstract Snippet**: Deep neural networks have become a standard building block for designing models that can perform multiple dense computer vision tasks such as depth estimation and semantic segmentation thanks to their ability to capture complex correlations in high dimensional feature space across tasks.However, the cross-task correlations that are learned in the unstructured feature space can be extremely noisy and susceptible to overfitting, consequently hurting performance.We propose to address this problem b...
- **Phrase Tested**: `neural networks` (stemmed terms: `['neural', 'network']`)
- **Positions in Paper `263605472`**: `{'neural': [9], 'network': [10]}`
- **Inverted Index (II)**: `supported=False` — Inverted Index (II) stores only (doc_id, tf) without term positions and cannot verify word order or adjacency.
- **Positional Inverted Index (PII)**: `supported=True`, hits=4861, target paper matched=`True`, latency=5.1571 ms
