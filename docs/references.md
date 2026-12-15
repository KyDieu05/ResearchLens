# References

1. **Cranfield Test Collection**:
   - Cleverdon, C. W. (1967). *The Cranfield tests on index language devices*. Aslib Proceedings, 19(6), 173–194.
   - Accessed via `ir_datasets` (`ir_datasets.load("cranfield")`), sourcing the Glasgow Cranfield collection (`http://ir.dcs.gla.ac.uk/resources/test_collections/cran/cran.tar.gz`).

2. **LitSearch Benchmark**:
   - Ajith, A., Xia, M., Chevalier, A., Goyal, T., Chen, D., & Gao, T. (2024). *LitSearch: A Retrieval Benchmark for Scientific Literature Search*. EMNLP 2024.
   - Accessed via Hugging Face Datasets (`princeton-nlp/LitSearch`, revision `9573fb284a1026c998df47024b888a163f0f0e25`).

3. **Porter Stemming Algorithm**:
   - Porter, M. F. (1980). *An algorithm for suffix stripping*. Program, 14(3), 130–137.
   - Implementation: NLTK `PorterStemmer` (`nltk.stem.PorterStemmer`).

4. **Vector Space Model & TF-IDF**:
   - Salton, G., Wong, A., & Yang, C. S. (1975). *A vector space model for automatic indexing*. Communications of the ACM, 18(11), 613–620.
   - Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.

5. **Okapi BM25**:
   - Robertson, S. E., Walker, S., Jones, S., Hancock-Beaulieu, M. M., & Gatford, M. (1995). *Okapi at TREC-3*. NIST Special Publication 500-225, 109–126.
   - Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.

6. **Evaluation Metrics (MAP, MRR, nDCG)**:
   - Järvelin, K., & Kekäläinen, J. (2002). *Cumulated gain-based evaluation of IR techniques*. ACM Transactions on Information Systems (TOIS), 20(4), 422–446.
   - Buckley, C., & Voorhees, E. M. (2000). *Evaluating evaluation measure stability*. SIGIR 2000.
