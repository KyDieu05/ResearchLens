# Error Analysis & Real Corpus Examples (Run `aligned_pipeline`)

## 1. Best Configuration Selection

Selection rule: maximize `MAP@100`, break ties by `nDCG@10` descending, then `latency_mean_ms` ascending.

- **cranfield**: `E2` (`T1 / II / bm25`) — MAP@100=0.301605, nDCG@10=0.306741, P@10=0.235111, MRR@100=0.544493, mean latency=0.1342 ms
- **litsearch**: `E2` (`T1 / II / bm25`) — MAP@100=0.393417, nDCG@10=0.42745, P@10=0.058124, MRR@100=0.399004, mean latency=0.532 ms

## 2. Real T1 vs T2 Term Selection Examples

### Cranfield Example: Doc `311` & Query `13`
- **Document Title**: a method for predicting the onset of buffeting and other separation effects from wind tunnel tests on rigid models .
- **Document Snippet**: a method for predicting the onset of buffeting and other separation effects from wind tunnel tests on rigid models . the method is based on the observation of the divergence that occurs in the variation of mean static pressure at the trailing edge of an aircraft wing at the critical stage in the development of boundary-layer separation when its influence first spreads to the trailing edge and ther...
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
| 59 | indexed text | `warning` | 1 | `warn` | 1 | df<2 (df=1) |
| None | indexed text | `a` | 1304 | `-` | - | stopword |
| None | indexed text | `for` | 1144 | `-` | - | stopword |
| None | indexed text | `the` | 1391 | `-` | - | stopword |
| None | indexed text | `of` | 1394 | `-` | - | stopword |
| None | indexed text | `and` | 1322 | `-` | - | stopword |
| None | indexed text | `other` | 201 | `-` | - | stopword |
| None | indexed text | `from` | 621 | `-` | - | stopword |
| None | indexed text | `on` | 911 | `-` | - | stopword |
| None | indexed text | `the` | 1391 | `-` | - | stopword |
| None | indexed text | `is` | 1151 | `-` | - | stopword |

### Litsearch Example: Doc `236486314` & Query `28`
- **Document Title**: UnImplicit Shared Task Report: Detecting Clarification Requirements in Instructional Text
- **Document Snippet**: UnImplicit Shared Task Report: Detecting Clarification Requirements in Instructional Text This paper describes the data, task setup, and results of the shared task at the First Workshop on Understanding Implicit and Underspecified Language (UnImplicit). The task requires computational models to predict whether a sentence contains aspects of meaning that are contextually unspecified and thus requir...
- **Query Text**: `Could you point me to research on binary classification systems that predict whether sentences within a context require clarification, particularly using the wikiHowToImprove dataset?`
- **Query Raw Tokens**: `['could', 'you', 'point', 'me', 'to', 'research', 'on', 'binary', 'classification', 'systems', 'that', 'predict', 'whether', 'sentences', 'within', 'a', 'context', 'require', 'clarification', 'particularly', 'using', 'the', 'wikihowtoimprove', 'dataset']`
- **Query After T1**: `['could', 'point', 'research', 'binari', 'classif', 'system', 'predict', 'whether', 'sentenc', 'within', 'context', 'requir', 'clarif', 'particularli', 'use', 'wikihowtoimprov', 'dataset']`
- **Query After T2**: `['could', 'point', 'research', 'binari', 'classif', 'system', 'predict', 'whether', 'sentenc', 'within', 'context', 'requir', 'clarif', 'particularli', 'use', 'dataset']`

| Token (Query) | Raw DF | Stemmed | T1 DF | Kept T1? | Kept T2? | Removal Reason |
|---|---:|---|---:|:---:|:---:|---|
| `could` | 2105 | `could` | 2105 | Yes | Yes | kept |
| `you` | 444 | `-` | - | No | No | stopword |
| `point` | 1597 | `point` | 3128 | Yes | Yes | kept |
| `me` | 232 | `-` | - | No | No | stopword |
| `to` | 51814 | `-` | - | No | No | stopword |
| `research` | 6815 | `research` | 7936 | Yes | Yes | kept |
| `on` | 41269 | `-` | - | No | No | stopword |
| `binary` | 863 | `binari` | 863 | Yes | Yes | kept |
| `classification` | 5975 | `classif` | 6046 | Yes | Yes | kept |
| `systems` | 9164 | `system` | 18491 | Yes | Yes | kept |
| `that` | 40344 | `-` | - | No | No | stopword |
| `predict` | 1873 | `predict` | 6869 | Yes | Yes | kept |
| `whether` | 2355 | `whether` | 2355 | Yes | Yes | kept |
| `sentences` | 5020 | `sentenc` | 8979 | Yes | Yes | kept |
| `within` | 3236 | `within` | 3236 | Yes | Yes | kept |
| `a` | 53363 | `-` | - | No | No | stopword |
| `context` | 5874 | `context` | 6668 | Yes | Yes | kept |
| `require` | 1941 | `requir` | 6247 | Yes | Yes | kept |
| `clarification` | 87 | `clarif` | 99 | Yes | Yes | kept |
| `particularly` | 1268 | `particularli` | 1268 | Yes | Yes | kept |
| `using` | 18715 | `use` | 33889 | Yes | Yes | kept |
| `the` | 55647 | `-` | - | No | No | stopword |
| `wikihowtoimprove` | 0 | `wikihowtoimprov` | 0 | Yes | No | df<2 (df=0) |
| `dataset` | 6483 | `dataset` | 11301 | Yes | Yes | kept |

Sample removed tokens from Document `236486314` (T2 DF removals: 2, T1 stopwords: 21; up to 10 each shown):

| Position | Field | Raw Token | Raw DF | Stemmed | T1 DF | Reason |
|---:|---|---|---:|---|---:|---|
| 0 | indexed text | `unimplicit` | 1 | `unimplicit` | 1 | df<2 (df=1) |
| 23 | indexed text | `unimplicit` | 1 | `unimplicit` | 1 | df<2 (df=1) |
| None | indexed text | `in` | 51480 | `-` | - | stopword |
| None | indexed text | `this` | 43549 | `-` | - | stopword |
| None | indexed text | `the` | 55647 | `-` | - | stopword |
| None | indexed text | `and` | 54182 | `-` | - | stopword |
| None | indexed text | `of` | 55073 | `-` | - | stopword |
| None | indexed text | `the` | 55647 | `-` | - | stopword |
| None | indexed text | `at` | 13935 | `-` | - | stopword |
| None | indexed text | `the` | 55647 | `-` | - | stopword |
| None | indexed text | `on` | 41269 | `-` | - | stopword |
| None | indexed text | `and` | 54182 | `-` | - | stopword |

## 3. Good and Bad Query Diagnostics

Selection criterion: top 3 highest-`AP@100` queries (good) and bottom 3 lowest-`AP@100` queries (bad) on each dataset's best configuration (`MAP@100` primary criterion).

### Cranfield (`E2`: T1 / II / bm25)

#### Good Queries

- **Query `119`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.1000`, `Rel=1/1`): what is the effect of initial axisymmetric deviations from circularity on the non linear (large-deflection) load-deflection response of cylinders under hydrostatic pressure .
  - Processed terms & DF: `{'effect': 540, 'initi': 109, 'axisymmetr': 53, 'deviat': 26, 'circular': 139, 'non': 63, 'linear': 147, 'larg': 212, 'deflect': 87, 'load': 200, 'respons': 23, 'cylind': 178, 'hydrostat': 13, 'pressur': 552}`
  - Top 3 retrieved:
    - Rank 1: `926` (score=22.04946, rel=True, grade=4, dl=80) contribs={'hydrostat': 6.6272, 'deflect': 4.4839, 'load': 3.6235, 'circular': 3.2932, 'initi': 2.6933, 'pressur': 1.3283} — *post buckling behaviour of circular cylinderical shells under hydrostatic pressure .*
    - Rank 2: `897` (score=21.426706, rel=False, grade=0, dl=60) contribs={'hydrostat': 5.4134, 'initi': 3.8854, 'axisymmetr': 3.8077, 'circular': 3.5163, 'load': 2.2671, 'effect': 1.4518, 'pressur': 1.0851} — *some results on buckling and postbuckling of cylindrical shells .*
    - Rank 3: `928` (score=19.505537, rel=False, grade=0, dl=223) contribs={'deviat': 4.7785, 'deflect': 4.0783, 'initi': 3.7484, 'cylind': 2.7979, 'larg': 2.2714, 'load': 1.229, 'effect': 0.6021} — *a new theory for the buckling of thin cylinders under axial compression and bending .*
  - Gold relevant docs (up to 3 shown):
    - Gold `926` (grade=4, rank=1, score=22.04946, dl=80): matched=['circular', 'deflect', 'hydrostat', 'initi', 'load', 'pressur'], missed=['axisymmetr', 'cylind', 'deviat', 'effect', 'larg', 'linear', 'non', 'respons'] — *post buckling behaviour of circular cylinderical shells under hydrostatic pressure .*
- **Query `15`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.2000`, `Rel=2/2`): material properties of photoelastic materials .
  - Processed terms & DF: `{'materi': 69, 'properti': 111, 'photoelast': 1}`
  - Top 3 retrieved:
    - Rank 1: `462` (score=15.307383, rel=True, grade=3, dl=87) contribs={'photoelast': 6.9966, 'materi': 4.7762, 'properti': 3.5346} — *photo-thermoelasticity .*
    - Rank 2: `463` (score=8.876193, rel=True, grade=1, dl=60) contribs={'materi': 4.5783, 'properti': 4.2978} — *physical properties of plastics for photo-thermoelastic investigation .*
    - Rank 3: `1025` (score=8.34794, rel=False, grade=0, dl=103) contribs={'materi': 4.9805, 'properti': 3.3674} — *note on creep buckling of columns .*
  - Gold relevant docs (up to 3 shown):
    - Gold `462` (grade=3, rank=1, score=15.307383, dl=87): matched=['materi', 'photoelast', 'properti'], missed=[] — *photo-thermoelasticity .*
    - Gold `463` (grade=1, rank=2, score=8.876193, dl=60): matched=['materi', 'properti'], missed=['photoelast'] — *physical properties of plastics for photo-thermoelastic investigation .*
- **Query `173`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.2000`, `Rel=2/2`): references on lyapunov's method on the stability of linear differential equations with periodic coefficients .
  - Processed terms & DF: `{'refer': 58, 'lyapunov': 2, 'method': 455, 'stabil': 120, 'linear': 147, 'differenti': 104, 'equat': 400, 'period': 29, 'coeffici': 224}`
  - Top 3 retrieved:
    - Rank 1: `367` (score=22.967381, rel=True, grade=1, dl=66) contribs={'lyapunov': 9.4545, 'stabil': 3.665, 'linear': 3.363, 'differenti': 2.9357, 'equat': 1.8707, 'method': 1.6785} — *control system and analysis and design via the second method of lyapunov .*
    - Rank 2: `451` (score=19.858216, rel=True, grade=1, dl=41) contribs={'period': 4.9935, 'linear': 4.0146, 'stabil': 3.9967, 'coeffici': 2.983, 'equat': 2.04, 'method': 1.8304} — *liapunov's methods in automatic control theory .*
    - Rank 3: `532` (score=17.98559, rel=False, grade=0, dl=31) contribs={'lyapunov': 11.5926, 'stabil': 4.4939, 'method': 1.8991} — *pitch-yaw stability of a missile oscillating in roll via the second method of lyapunov .*
  - Gold relevant docs (up to 3 shown):
    - Gold `367` (grade=1, rank=1, score=22.967381, dl=66): matched=['differenti', 'equat', 'linear', 'lyapunov', 'method', 'stabil'], missed=['coeffici', 'period', 'refer'] — *control system and analysis and design via the second method of lyapunov .*
    - Gold `451` (grade=1, rank=2, score=19.858216, dl=41): matched=['coeffici', 'equat', 'linear', 'method', 'period', 'stabil'], missed=['differenti', 'lyapunov', 'refer'] — *liapunov's methods in automatic control theory .*

#### Bad Queries

- **Query `124`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/4`): in what areas, other than low density wind tunnel flows, is viscous compressible flow in slender channels a problem . what analytical investigations have been made of the stability of conical shells . how do the results compare with experiment .
  - Processed terms & DF: `{'area': 59, 'low': 154, 'densiti': 88, 'wind': 127, 'tunnel': 180, 'flow': 730, 'viscou': 122, 'compress': 199, 'slender': 96, 'channel': 17, 'problem': 323, 'analyt': 106, 'investig': 361, 'made': 351, 'stabil': 120, 'conic': 67, 'shell': 106, 'result': 691, 'compar': 247, 'experi': 152}`
  - Top 3 retrieved:
    - Rank 1: `941` (score=26.657009, rel=False, grade=0, dl=60) contribs={'channel': 8.4007, 'slender': 4.5432, 'viscou': 3.7144, 'compress': 3.3099, 'analyt': 3.0048, 'made': 1.6124, 'flow': 1.2482, 'result': 0.8234} — *viscous compressible and incompressible flow in slender channels .*
    - Rank 2: `516` (score=20.335471, rel=False, grade=0, dl=57) contribs={'wind': 4.1011, 'stabil': 3.7779, 'tunnel': 3.7126, 'low': 2.6116, 'compar': 2.0534, 'made': 1.6379, 'investig': 1.6047, 'result': 0.8364} — *free-flight measurements of the dynamic longitudinal stability characteristics of a wind tunnel interference model (m=0 .92 to 1. 35) .*
    - Rank 3: `898` (score=19.945469, rel=False, grade=0, dl=31) contribs={'conic': 5.1264, 'shell': 4.3556, 'experi': 3.7487, 'stabil': 3.3668, 'compar': 2.379, 'result': 0.969} — *a survey of buckling theory and experiment for circular conical shells of constant thickness .*
  - Gold relevant docs (up to 3 shown):
    - Gold `964` (grade=3, rank=None, score=0.0, dl=84): matched=['experi', 'flow', 'result'], missed=['analyt', 'area', 'channel', 'compar', 'compress', 'conic', 'densiti', 'investig', 'low', 'made', 'problem', 'shell', 'slender', 'stabil', 'tunnel', 'viscou', 'wind'] — *on the theory of discharge coefficients for round entrance flowmeters and venturis .*
    - Gold `965` (grade=3, rank=None, score=0.0, dl=47): matched=['analyt', 'flow', 'result'], missed=['area', 'channel', 'compar', 'compress', 'conic', 'densiti', 'experi', 'investig', 'low', 'made', 'problem', 'shell', 'slender', 'stabil', 'tunnel', 'viscou', 'wind'] — *analytic determination of discharge coefficients of flow nozzles .*
    - Gold `967` (grade=2, rank=None, score=0.0, dl=80): matched=['compress', 'flow', 'made', 'result', 'viscou'], missed=['analyt', 'area', 'channel', 'compar', 'conic', 'densiti', 'experi', 'investig', 'low', 'problem', 'shell', 'slender', 'stabil', 'tunnel', 'wind'] — *a study of laminar compressible viscous pipe flow accelerated by an axial body force, with application to magnetogasdynamics .*
- **Query `13`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/4`): what is the basic mechanism of the transonic aileron buzz .
  - Processed terms & DF: `{'basic': 41, 'mechan': 46, 'transon': 63, 'aileron': 9, 'buzz': 1}`
  - Top 3 retrieved:
    - Rank 1: `496` (score=23.546614, rel=False, grade=0, dl=69) contribs={'buzz': 10.1169, 'aileron': 8.2922, 'transon': 5.1376} — *a theory of transonic aileron buzz, neglecting viscous effects .*
    - Rank 2: `903` (score=14.31661, rel=False, grade=0, dl=120) contribs={'aileron': 7.3679, 'transon': 3.9195, 'mechan': 3.0293} — *two dimensional transonic unsteady flow with shock waves .*
    - Rank 3: `520` (score=11.961481, rel=False, grade=0, dl=133) contribs={'aileron': 6.1028, 'basic': 2.9775, 'mechan': 2.8812} — *wing-tail interference as a cause of 'magnus' effects on a finned missile .*
  - Gold relevant docs (up to 3 shown):
    - Gold `265` (grade=2, rank=None, score=0.0, dl=49): matched=[], missed=['aileron', 'basic', 'buzz', 'mechan', 'transon'] — *some instabilities arising from the interaction between shock waves and boundary layer .*
    - Gold `311` (grade=4, rank=None, score=0.0, dl=107): matched=[], missed=['aileron', 'basic', 'buzz', 'mechan', 'transon'] — *a method for predicting the onset of buffeting and other separation effects from wind tunnel tests on rigid models .*
    - Gold `64` (grade=2, rank=None, score=0.0, dl=88): matched=[], missed=['aileron', 'basic', 'buzz', 'mechan', 'transon'] — *unsteady oblique interaction of a shock wave with plane disturbances .*
- **Query `44`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/3`): what are the details of the rigorous kinetic theory of gases . (chapman-enskog theory) .
  - Processed terms & DF: `{'detail': 105, 'rigor': 10, 'kinet': 25, 'theori': 456, 'gase': 38, 'chapman': 12, 'enskog': 1}`
  - Top 3 retrieved:
    - Rank 1: `1190` (score=15.681897, rel=False, grade=0, dl=70) contribs={'enskog': 7.5826, 'chapman': 5.232, 'detail': 2.8672} — *flow of a gas near a solid surface .*
    - Rank 2: `103` (score=11.134643, rel=False, grade=0, dl=70) contribs={'kinet': 5.9066, 'gase': 3.9848, 'theori': 1.2432} — *theory of mixing and chemical reaction in the opposed jet diffusion flame .*
    - Rank 3: `1199` (score=10.673121, rel=False, grade=0, dl=141) contribs={'kinet': 4.792, 'gase': 4.2992, 'theori': 1.5819} — *theoretical investigations of a supersonic laminar boundary layer with foreign-gas injection .*
  - Gold relevant docs (up to 3 shown):
    - Gold `302` (grade=3, rank=None, score=0.0, dl=75): matched=[], missed=['chapman', 'detail', 'enskog', 'gase', 'kinet', 'rigor', 'theori'] — *approximations for the thermodynamic and transport properties of high temperature air .*
    - Gold `436` (grade=3, rank=None, score=0.0, dl=38): matched=[], missed=['chapman', 'detail', 'enskog', 'gase', 'kinet', 'rigor', 'theori'] — *heat transfer in planetary atmospheres at super-satellite speeds .*
    - Gold `437` (grade=4, rank=None, score=0.0, dl=43): matched=[], missed=['chapman', 'detail', 'enskog', 'gase', 'kinet', 'rigor', 'theori'] — *hypervelocity stagnation point heat transfer .*

### Litsearch (`E2`: T1 / II / bm25)

#### Good Queries

- **Query `100`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.1000`, `Rel=1/1`): Are there any recent papers investigating the use of expert and anti-expert models together to guide text generation and mitigate toxic output?
  - Processed terms & DF: `{'recent': 7035, 'paper': 28322, 'investig': 5128, 'use': 33889, 'expert': 1329, 'anti': 60, 'model': 28080, 'togeth': 1377, 'guid': 1282, 'text': 14690, 'gener': 17399, 'mitig': 731, 'toxic': 156, 'output': 3686}`
  - Top 3 retrieved:
    - Rank 1: `235313967` (score=29.36889, rel=True, grade=1, dl=98) contribs={'anti': 11.5326, 'expert': 7.4412, 'output': 2.7139, 'text': 2.4409, 'gener': 2.3551, 'recent': 2.1, 'model': 0.7852} — *DEXPERTS: Decoding-Time Controlled Text Generation with Experts and Anti-Experts*
    - Rank 2: `248811664` (score=24.165621, rel=False, grade=0, dl=138) contribs={'toxic': 9.8325, 'mitig': 5.277, 'recent': 2.6073, 'text': 2.0572, 'gener': 2.0044, 'model': 0.975, 'use': 0.7532, 'paper': 0.6591} — *Mitigating Toxic Degeneration with Empathetic Data: Exploring the Relationship Between Toxicity and Empathy*
    - Rank 3: `244117167` (score=24.103624, rel=False, grade=0, dl=140) contribs={'toxic': 11.4181, 'anti': 8.1711, 'investig': 2.0204, 'text': 1.179, 'model': 0.661, 'paper': 0.6541} — *Annotators with Attitudes: How Annotator Beliefs And Identities Bias Toxic Language Detection*
  - Gold relevant docs (up to 3 shown):
    - Gold `235313967` (grade=1, rank=1, score=29.36889, dl=98): matched=['anti', 'expert', 'gener', 'model', 'output', 'recent', 'text'], missed=['guid', 'investig', 'mitig', 'paper', 'togeth', 'toxic', 'use'] — *DEXPERTS: Decoding-Time Controlled Text Generation with Experts and Anti-Experts*
- **Query `108`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.1000`, `Rel=1/1`): Can you recommend a dialogue summarization dataset mined from broadcast interviews on the TV or radio?
  - Processed terms & DF: `{'recommend': 642, 'dialogu': 2555, 'summar': 2171, 'dataset': 11301, 'mine': 1264, 'broadcast': 197, 'interview': 135, 'tv': 142, 'radio': 61}`
  - Top 3 retrieved:
    - Rank 1: `232185439` (score=31.293606, rel=True, grade=1, dl=80) contribs={'interview': 10.5689, 'radio': 7.1807, 'summar': 5.4123, 'dialogu': 5.152, 'dataset': 2.9797} — *MEDIASUM: A Large-scale Media Interview Dataset for Dialogue Summarization*
    - Rank 2: `8275098` (score=25.472525, rel=False, grade=0, dl=51) contribs={'interview': 11.227, 'recommend': 8.6889, 'dialogu': 5.5566} — *Interview and Delivery: Dialogue Strategies for Conversational Recommender Systems*
    - Rank 3: `2433570` (score=23.152233, rel=False, grade=0, dl=63) contribs={'broadcast': 9.6562, 'interview': 6.939, 'summar': 6.5571} — *Analysis and modeling of manual summarization of Japanese broadcast news*
  - Gold relevant docs (up to 3 shown):
    - Gold `232185439` (grade=1, rank=1, score=31.293606, dl=80): matched=['dataset', 'dialogu', 'interview', 'radio', 'summar'], missed=['broadcast', 'mine', 'recommend', 'tv'] — *MEDIASUM: A Large-scale Media Interview Dataset for Dialogue Summarization*
- **Query `116`** (`AP@100=1.0000`, `nDCG@10=1.0000`, `P@10=0.1000`, `Rel=1/1`): Could you recommend a paper that builds a writing assistant with autocomplete capabilities conditioned on user intent?
  - Processed terms & DF: `{'could': 2105, 'recommend': 642, 'paper': 28322, 'build': 4624, 'write': 1099, 'assist': 1105, 'autocomplet': 10, 'capabl': 2101, 'condit': 2721, 'user': 4943, 'intent': 749}`
  - Top 3 retrieved:
    - Rank 1: `233231544` (score=34.806213, rel=True, grade=1, dl=110) contribs={'autocomplet': 7.859, 'assist': 7.2053, 'write': 6.946, 'intent': 6.6143, 'user': 3.8104, 'build': 2.3712} — *IGA: An Intent-Guided Authoring Assistant*
    - Rank 2: `259370527` (score=23.824364, rel=False, grade=0, dl=72) contribs={'write': 7.7835, 'assist': 7.3887, 'recommend': 4.9495, 'user': 3.7027} — *Effidit: An Assistant for Improving Writing Efficiency*
    - Rank 3: `259088686` (score=22.009722, rel=False, grade=0, dl=110) contribs={'recommend': 6.8432, 'write': 5.2011, 'assist': 5.1941, 'user': 3.2786, 'paper': 1.4926} — *SCILIT: A Platform for Joint Scientific Literature Discovery, Summarization and Citation Generation*
  - Gold relevant docs (up to 3 shown):
    - Gold `233231544` (grade=1, rank=1, score=34.806213, dl=110): matched=['assist', 'autocomplet', 'build', 'intent', 'user', 'write'], missed=['capabl', 'condit', 'could', 'paper', 'recommend'] — *IGA: An Intent-Guided Authoring Assistant*

#### Bad Queries

- **Query `18`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/4`): Can you recommend some literature that focuses on dependency-based models for relation extraction, especially those that utilize dependency parsing to capture non-local syntactic relations?
  - Processed terms & DF: `{'recommend': 642, 'literatur': 1499, 'focus': 3195, 'depend': 5754, 'base': 24518, 'model': 28080, 'relat': 8646, 'extract': 8275, 'especi': 2087, 'util': 3025, 'pars': 4606, 'captur': 3374, 'non': 4434, 'local': 2067, 'syntact': 4787}`
  - Top 3 retrieved:
    - Rank 1: `184487889` (score=26.602785, rel=False, grade=0, dl=100) contribs={'local': 5.6647, 'depend': 3.9768, 'non': 3.5238, 'relat': 3.4798, 'extract': 3.3777, 'captur': 2.773, 'syntact': 2.4438, 'model': 1.3631} — *Inter-sentence Relation Extraction with Document-level Graph Convolutional Neural Network*
    - Rank 2: `52010243` (score=22.092669, rel=False, grade=0, dl=94) contribs={'local': 6.0226, 'pars': 3.5396, 'syntact': 3.4878, 'captur': 2.8489, 'non': 2.5847, 'depend': 2.3327, 'model': 1.2764} — *Two Local Models for Neural Constituent Parsing*
    - Rank 3: `2824739` (score=21.824921, rel=False, grade=0, dl=46) contribs={'local': 6.3287, 'non': 4.6698, 'syntact': 4.1129, 'depend': 2.986, 'extract': 2.5362, 'base': 1.1914} — *A Corpus-based Evaluation of Syntactic Locality TAGs**
  - Gold relevant docs (up to 3 shown):
    - Gold `1774259` (grade=1, rank=None, score=0.0, dl=94): matched=['depend', 'model', 'relat'], missed=['base', 'captur', 'especi', 'extract', 'focus', 'literatur', 'local', 'non', 'pars', 'recommend', 'syntact', 'util'] — *Bidirectional Recurrent Convolutional Neural Network for Relation Classification*
    - Gold `2476229` (grade=1, rank=None, score=0.0, dl=111): matched=['base', 'captur', 'depend', 'extract', 'model', 'relat'], missed=['especi', 'focus', 'literatur', 'local', 'non', 'pars', 'recommend', 'syntact', 'util'] — *End-to-End Relation Extraction using LSTMs on Sequences and Tree Structures*
    - Gold `52115592` (grade=1, rank=None, score=0.0, dl=99): matched=['depend', 'extract', 'literatur', 'model', 'relat'], missed=['base', 'captur', 'especi', 'focus', 'local', 'non', 'pars', 'recommend', 'syntact', 'util'] — *N -ary Relation Extraction using Graph State LSTM*
- **Query `150`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/2`): Could you recommend research that analyses prompt tuning as a method to improve the generalizability of pre-trained models while avoiding catastrophic forgetting?
  - Processed terms & DF: `{'could': 2105, 'recommend': 642, 'research': 7936, 'analys': 2140, 'prompt': 717, 'tune': 2641, 'method': 18055, 'improv': 14686, 'generaliz': 306, 'pre': 3886, 'train': 16378, 'model': 28080, 'avoid': 964, 'catastroph': 164, 'forget': 208}`
  - Top 3 retrieved:
    - Rank 1: `247446604` (score=38.162368, rel=False, grade=0, dl=107) contribs={'forget': 9.3209, 'prompt': 7.3104, 'catastroph': 5.448, 'avoid': 5.4176, 'tune': 4.1174, 'pre': 2.5605, 'train': 1.7626, 'method': 1.1581, 'model': 1.0669} — *Continual Prompt Tuning for Dialog State Tracking*
    - Rank 2: `238582879` (score=36.517866, rel=False, grade=0, dl=116) contribs={'forget': 10.0804, 'catastroph': 8.7457, 'prompt': 5.6449, 'pre': 4.7437, 'train': 2.4029, 'improv': 1.8526, 'method': 1.5932, 'model': 1.4544} — *Improving Gender Fairness of Pre-Trained Language Models without Catastrophic Forgetting*
    - Rank 3: `249062610` (score=30.491881, rel=False, grade=0, dl=143) contribs={'catastroph': 8.2338, 'forget': 7.9067, 'prompt': 6.2013, 'tune': 4.8551, 'method': 1.4753, 'improv': 1.166, 'model': 0.6536} — *Overcoming Catastrophic Forgetting in Zero-Shot Cross-Lingual Generation*
  - Gold relevant docs (up to 3 shown):
    - Gold `230433941` (grade=1, rank=None, score=0.0, dl=122): matched=['model', 'prompt', 'train', 'tune'], missed=['analys', 'avoid', 'catastroph', 'could', 'forget', 'generaliz', 'improv', 'method', 'pre', 'recommend', 'research'] — *Prefix-Tuning: Optimizing Continuous Prompts for Generation*
    - Gold `233296808` (grade=1, rank=None, score=0.0, dl=179): matched=['method', 'model', 'prompt', 'tune'], missed=['analys', 'avoid', 'catastroph', 'could', 'forget', 'generaliz', 'improv', 'pre', 'recommend', 'research', 'train'] — *The Power of Scale for Parameter-Efficient Prompt Tuning*
- **Query `257`** (`AP@100=0.0000`, `nDCG@10=0.0000`, `P@10=0.0000`, `Rel=0/2`): Have any new metrics been developed to assess the factual alignment of machine-generated summaries with their original source texts?
  - Processed terms & DF: `{'new': 10621, 'metric': 2957, 'develop': 9261, 'assess': 2003, 'factual': 407, 'align': 3066, 'machin': 9948, 'gener': 17399, 'summari': 1374, 'origin': 2523, 'sourc': 5943, 'text': 14690}`
  - Top 3 retrieved:
    - Rank 1: `231951460` (score=30.9252, rel=False, grade=0, dl=75) contribs={'factual': 8.1892, 'summari': 6.6614, 'metric': 4.3997, 'origin': 3.4267, 'sourc': 2.5196, 'gener': 2.2622, 'new': 1.9048, 'text': 1.5614} — *Entity-level Factual Consistency of Abstractive Text Summarization*
    - Rank 2: `258947273` (score=29.941203, rel=False, grade=0, dl=148) contribs={'factual': 8.1431, 'metric': 4.953, 'align': 4.8948, 'assess': 2.6908, 'develop': 2.2214, 'text': 2.013, 'sourc': 1.8468, 'gener': 1.782, 'new': 1.3962} — *ALIGNSCORE: Evaluating Factual Consistency with A Unified Alignment Function*
    - Rank 3: `204976362` (score=27.490519, rel=False, grade=0, dl=135) contribs={'factual': 8.9561, 'summari': 6.3108, 'sourc': 3.6737, 'assess': 2.8252, 'metric': 2.5078, 'gener': 2.0153, 'text': 1.2016} — *Evaluating the Factual Consistency of Abstractive Text Summarization*
  - Gold relevant docs (up to 3 shown):
    - Gold `233219059` (grade=1, rank=None, score=0.0, dl=87): matched=['assess', 'metric', 'sourc', 'summari'], missed=['align', 'develop', 'factual', 'gener', 'machin', 'new', 'origin', 'text'] — *QuestEval: Summarization Asks for Fact-based Evaluation*
    - Gold `244345901` (grade=1, rank=None, score=0.0, dl=101): matched=['factual', 'new', 'summari'], missed=['align', 'assess', 'develop', 'gener', 'machin', 'metric', 'origin', 'sourc', 'text'] — *SUMMAC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization*

## 4. Phrase queries on real documents

### Cranfield

- **Paper ID**: `2`
- **Title**: simple shear flow past a flat plate in an incompressible fluid of small viscosity .
- **Snippet** — body . consequently, there exists an inviscid rotational flow region between the shock wave and the boundary layer . such a situation arises, for instance, in the study of the hypersonic viscous flow past a flat plate . the situation is somewhat different from prandtl's classical boundary-layer problem . in prandtl's original problem the inviscid free stream outside the boundary layer is irrotatio...
- **Phrase Tested**: `boundary layer` (stemmed terms: `['boundari', 'layer']`)
- **Positions in Paper `2`**: `{'boundari': [38, 55, 65, 69, 100], 'layer': [39, 56, 66, 70, 101]}`
- **Inverted Index (II)**: `supported=False` — Inverted Index (II) stores frequencies only. Phrase search requires PII.
- **Positional Inverted Index (PII)**: `supported=True`, hits=366, target paper matched=`True`, latency=0.3565 ms

### Litsearch

- **Paper ID**: `263605472`
- **Title**: MULTI-TASK LEARNING WITH 3D-AWARE REGULARIZATION
- **Snippet** — Deep neural networks have become a standard building block for designing models that can perform multiple dense computer vision tasks such as depth estimation and semantic segmentation thanks to their ability to capture complex correlations in high dimensional feature space across tasks.However, the cross-task correlations that are learned in the unstructured feature space can be extremely noisy a...
- **Phrase Tested**: `neural networks` (stemmed terms: `['neural', 'network']`)
- **Positions in Paper `263605472`**: `{'neural': [6], 'network': [7]}`
- **Inverted Index (II)**: `supported=False` — Inverted Index (II) stores frequencies only. Phrase search requires PII.
- **Positional Inverted Index (PII)**: `supported=True`, hits=4360, target paper matched=`True`, latency=3.7635 ms
