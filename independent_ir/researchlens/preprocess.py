import re

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

_stemmer = PorterStemmer()
_stop = None
_stem_cache = {}


def _stopwords():
    global _stop
    if _stop is None:
        try:
            words = stopwords.words("english")
        except LookupError:
            nltk.download("stopwords", quiet=True)
            words = stopwords.words("english")
        _stop = set(words)
    return _stop


def tokenize_raw(text):
    """Unicode letter chunks (keeps accented/non-Latin letters); drops digits and punctuation."""
    return re.findall(r"[^\W\d_]+", text.casefold())


def preprocess_t1(text):
    """Lowercase, split into alpha chunks, remove stopwords, Porter stem."""
    stop = _stopwords()
    out = []
    for t in tokenize_raw(text):
        if t in stop:
            continue
        stem = _stem_cache.get(t)
        if stem is None:
            stem = _stemmer.stem(t)
            _stem_cache[t] = stem
        out.append(stem)
    return out


def build_t2_vocabulary(t1_docs, df_threshold=2, max_df_ratio=0.85):
    """term -> DF, keeping terms with DF >= 2 and DF/N <= 0.85."""
    n_docs = len(t1_docs)
    df = {}
    for tokens in t1_docs:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1
    vocab = {}
    for term, count in df.items():
        if count >= df_threshold and count / n_docs <= max_df_ratio:
            vocab[term] = count
    return vocab


def preprocess_t2(text, vocab):
    """T1 then keep only terms in the T2 vocabulary."""
    return [t for t in preprocess_t1(text) if t in vocab]
