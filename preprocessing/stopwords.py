"""The English stopword collection used for documents and queries."""

from functools import cache

from nltk.corpus import stopwords


@cache
def load_stopwords() -> frozenset[str]:
    return frozenset(word.casefold() for word in stopwords.words("english"))
