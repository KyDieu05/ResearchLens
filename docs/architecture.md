# ResearchLens – System Architecture

## Contents

- [Overview](#1-overview)
- [Core Modules](#2-core-modules)
- [Design Principles](#3-design-principles)
- [Classical IR Research Milestone](#4-classical-ir-research-milestone)

## 1. Overview

ResearchLens is a trustworthy academic research assistant
based on Information Retrieval and Retrieval-Augmented Generation.

## 2. Core Modules

### 2.1. Ingestion
Collects academic papers and extracts structured content.

### 2.2. Retrieval
Implements traditional and neural information retrieval methods.

### 2.3. RAG
Constructs evidence context and generates answers.

### 2.4. Truth Reader
Extracts claims and verifies them against retrieved evidence.

### 2.5. Evaluation
Measures retrieval effectiveness and answer reliability.

## 3. Design Principles

- Modular architecture.
- Reproducible experiments.
- Evidence-grounded generation.
- Source traceability.
- Model independence.
- Reproducible evaluation.

## 4. Classical IR Research Milestone

The current benchmark milestone is limited to the following independent
responsibilities:

- `ingestion` loads and validates the Cranfield and LitSearch collections.
- `preprocessing` tokenizes text, handles stopwords and stemming, and selects
  terms using the two methods configured for an experiment.
- `indexing` owns inverted and positional inverted index representations.
- `retrieval` processes queries and provides Boolean, TF-IDF, and BM25 retrieval.
- `evaluation` reports Precision, Recall, F1, AP, MAP, MRR, nDCG, and index
  statistics, and supports error analysis.
- `scripts` orchestrates downloads, index construction, experiments, and reports.

Dependencies should flow from retrieval to indexing/preprocessing abstractions,
and from evaluation to retrieval outputs. Shared data contracts belong in
`ingestion.schema`; avoid importing application entry points between modules.
No module should depend back on a higher-level orchestrator.