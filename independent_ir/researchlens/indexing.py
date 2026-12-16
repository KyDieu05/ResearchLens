import json
import os
from collections import Counter
from pathlib import Path

from .preprocess import build_t2_vocabulary, preprocess_t1


class Index:
    """Inverted index: term -> [(doc_id, tf)], plus DF, doc lengths, avgdl."""

    def __init__(self, postings, df, doc_lengths, avgdl):
        self.postings = postings      # dict term -> list[(doc_id, tf)] in corpus iteration order
        self.df = df                  # dict term -> document frequency
        self.doc_lengths = doc_lengths  # dict doc_id -> number of kept terms
        self.avgdl = avgdl

    @property
    def n_docs(self):
        return len(self.doc_lengths)

    def term_frequencies(self, term):
        return self.postings.get(term, ())


class PositionalIndex(Index):
    """Positional inverted index: term -> [(doc_id, [positions]), ...].

    Positions are assigned on the T1 token sequence, before T2 filtering,
    so phrase queries remain correct when T2 drops terms.
    """

    def __init__(self, postings, df, doc_lengths, avgdl, *, use_t2=False):
        super().__init__(postings, df, doc_lengths, avgdl)
        self.is_positional = True
        self.use_t2 = use_t2

    def term_frequencies(self, term):
        return [(doc_id, len(positions)) for doc_id, positions in self.postings.get(term, ())]


def build_index(docs_tokens):
    """Build a non-positional index from the tokens retained per document."""
    postings = {}
    doc_lengths = {}
    for doc_id, terms in docs_tokens.items():
        doc_lengths[doc_id] = len(terms)
        counts = Counter(terms)
        for term, tf in counts.items():
            postings.setdefault(term, []).append((doc_id, tf))
    df = {t: len(p) for t, p in postings.items()}
    avgdl = sum(doc_lengths.values()) / len(doc_lengths) if doc_lengths else 0.0
    return Index(postings, df, doc_lengths, avgdl)


def build_positional(doc_ids_t1_filtered):
    """doc_ids_t1_filtered: dict doc_id -> (t1_list, kept_set or None).

    Positions come from t1_list; only terms passing the kept_set filter are indexed.
    """
    postings = {}
    doc_lengths = {}
    for doc_id, (t1, kept) in doc_ids_t1_filtered.items():
        doc_lengths[doc_id] = len(t1) if kept is None else sum(1 for t in t1 if t in kept)
        for pos, term in enumerate(t1):
            if kept is not None and term not in kept:
                continue
            plist = postings.setdefault(term, {})
            plist.setdefault(doc_id, []).append(pos)
    df = {}
    final = {}
    for term, plist in postings.items():
        final[term] = [(doc_id, positions) for doc_id, positions in plist.items()]
        df[term] = len(plist)
    avgdl = sum(doc_lengths.values()) / len(doc_lengths) if doc_lengths else 0.0
    use_t2 = any(kept is not None for _, kept in doc_ids_t1_filtered.values())
    return PositionalIndex(final, df, doc_lengths, avgdl, use_t2=use_t2)


def index_documents(docs, dataset, use_t2=False, positional=False):
    """Build an index from Document objects. Cranfield: text only; LitSearch: title+abstract."""
    from .stats_day1 import doc_text

    if use_t2:
        t1 = {d.doc_id: preprocess_t1(doc_text(d, dataset)) for d in docs}
        vocab = build_t2_vocabulary(list(t1.values()))
        if positional:
            return build_positional({did: (toks, vocab) for did, toks in t1.items()})
        return build_index({did: [t for t in toks if t in vocab] for did, toks in t1.items()})
    t1 = {d.doc_id: preprocess_t1(doc_text(d, dataset)) for d in docs}
    if positional:
        return build_positional({did: (toks, None) for did, toks in t1.items()})
    return build_index(t1)


def save_index(index, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {
        "class": type(index).__name__,
        "postings": index.postings,
        "df": index.df,
        "doc_lengths": index.doc_lengths,
        "avgdl": index.avgdl,
    }
    if isinstance(index, PositionalIndex):
        data["use_t2"] = index.use_t2
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def index_path(directory, dataset, use_t2, positional):
    return Path(directory) / f"{dataset}_t{2 if use_t2 else 1}_{'pii' if positional else 'ii'}.json"


def load_index(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    postings = data["postings"]
    for term, plist in postings.items():
        postings[term] = [tuple(entry) for entry in plist]
    cls = {"PositionalIndex": PositionalIndex, "Index": Index}[data["class"]]
    args = postings, data["df"], data["doc_lengths"], data["avgdl"]
    if cls is PositionalIndex:
        # Older saved indexes only encode the pipeline in their filename.
        use_t2 = data.get("use_t2", Path(path).name.endswith("_t2_pii.json"))
        return cls(*args, use_t2=use_t2)
    return cls(*args)
