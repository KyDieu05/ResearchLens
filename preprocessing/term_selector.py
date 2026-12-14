"""T1 and T2 document-frequency term selection."""

from collections import Counter # Caculator 
from collections.abc import Iterable, Mapping
import math


def select_terms(
    document_tokens: Mapping[str, Iterable[str]], # input: document_tokens is a mapping of document IDs to lists of tokens (words) in those documents
    min_df: int = 2, # minimum document frequency threshold for selecting terms
    max_df_ratio: float = 0.85, # maximum document frequency ratio threshold for selecting terms
) -> set[str]:
    """Select T2 terms using distinct-document frequency thresholds."""
    if min_df < 1:
        raise ValueError("min_df must be at least 1")
    if not 0.0 <= max_df_ratio <= 1.0:
        raise ValueError("max_df_ratio must be between 0 and 1")

    document_frequency: Counter[str] = Counter() # Initialize a Counter to keep track of the document frequency of each term
    document_count = 0 # Initialize a counter for the total number of documents

    for tokens in document_tokens.values():
        document_count += 1 
        document_frequency.update(set(tokens)) # Update the document frequency counter with the unique tokens from the current document

    if document_count == 0:
        return set()

    # Select terms that meet the minimum document frequency and maximum document frequency ratio criteria
    return {
        term
        for term, df in document_frequency.items()
        if df >= min_df and df / document_count <= max_df_ratio
    }

# T1 keeps all unique terms after preprocessing:
def select_t1(document_tokens: Mapping[str, Iterable[str]]) -> set[str]:
    """Return every unique processed term from the document collection."""
    return {
        term
        for tokens in document_tokens.values()
        for term in set(tokens)
    }

# T2 keeps only terms that meet the min_df and max_df_ratio criteria, this function is used to filter the original terms to get the T2 terms:
def filter_tokens(
    tokens: Iterable[str],
    vocabulary: set[str] | None = None,
) -> list[str]:
    """Filter processed tokens with a fitted vocabulary."""
    token_list = list(tokens)
    if vocabulary is None:
        return token_list
    return [token for token in token_list if token in vocabulary]

# This function calculates term statistics such as term frequency (TF), document frequency (DF), DF ratio, and inverse document frequency (IDF) for all terms in the T1 vocabulary. It returns a sorted list of dictionaries containing these statistics for each term.
def calculate_term_statistics(
    document_tokens: Mapping[str, Iterable[str]], # input: document_tokens is a mapping of document IDs to lists of tokens (words) in those documents
    t1_vocabulary: set[str], # input: t1_vocabulary is a set of unique terms from the T1 vocabulary
    t2_vocabulary: set[str], # input: t2_vocabulary is a set of terms selected based on document frequency criteria
) -> list[dict[str, object]]:
    """Calculate TF, DF, DF ratio, and IDF for all T1 terms."""
    tf: Counter[str] = Counter()
    df: Counter[str] = Counter()
    document_count = 0

    for tokens in document_tokens.values():
        document_count += 1
        token_list = list(tokens)
        tf.update(token_list)
        df.update(set(token_list))

    return sorted(
        (
            {
                "term": term,
                "tf": tf[term],
                "df": df[term],
                "df_ratio": df[term] / document_count if document_count else 0.0,
                "idf": (
                    math.log((document_count + 1) / (df[term] + 1)) + 1
                    if document_count
                    else 0.0
                ),
                "selected_T1": term in t1_vocabulary,
                "selected_T2": term in t2_vocabulary,
            }
            for term in t1_vocabulary
        ),
        key=lambda row: (-int(row["df"]), -int(row["tf"]), str(row["term"])),
    )
