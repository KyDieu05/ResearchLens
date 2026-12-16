from .indexing import PositionalIndex
from .preprocess import preprocess_t1


def _docs_with_all_terms(index, terms):
    if not terms:
        return set()
    sets = []
    for t in terms:
        pl = index.postings.get(t)
        if not pl:
            return set()
        sets.append({doc_id for doc_id, _ in pl})
    result = sets[0]
    for s in sets[1:]:
        result &= s
    return result


def boolean_and(index, terms):
    """Doc IDs containing every term (terms assumed preprocessed)."""
    return sorted(_docs_with_all_terms(index, terms))


def boolean_or(index, terms):
    """Doc IDs containing at least one term."""
    result = set()
    for t in terms:
        pl = index.postings.get(t)
        if pl:
            result.update(doc_id for doc_id, _ in pl)
    return sorted(result)


def phrase_query(index, text):
    """Match raw phrase text at consecutive T1 positions, even on a T2 index."""
    if not isinstance(index, PositionalIndex):
        raise TypeError("phrase query requires a positional index (PII)")
    if not isinstance(text, str):
        raise TypeError("phrase_query requires raw text, not filtered tokens")
    terms = preprocess_t1(text)
    if not terms:
        return []
    if index.use_t2:
        missing = [term for term in dict.fromkeys(terms) if term not in index.df]
        if missing:
            raise ValueError(
                f"Không thể xác nhận cụm từ vì index T2 thiếu term: {', '.join(missing)}"
            )
    # candidate docs and position lists per term
    pos_lists = []
    for t in terms:
        pl = index.postings.get(t)
        if not pl:
            return []
        pos_lists.append({doc_id: positions for doc_id, positions in pl})
    candidates = set(pos_lists[0])
    for d in pos_lists[1:]:
        candidates &= set(d)
    results = []
    for doc_id in candidates:
        first = pos_lists[0][doc_id]
        rest = [d[doc_id] for d in pos_lists[1:]]
        for start in first:
            ok = True
            for offset, positions in enumerate(rest, start=1):
                if (start + offset) not in positions:
                    ok = False
                    break
            if ok:
                results.append(doc_id)
                break
    return sorted(results)
