"""Query preprocessing and Boolean/phrase query parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from preprocessing.term_selector import TermSelector


@dataclass(frozen=True, slots=True)
class BooleanASTNode:
    """AST node for Boolean queries (AND binds tighter than OR)."""

    kind: Literal["TERM", "AND", "OR"]
    value: str | None = None
    left: BooleanASTNode | None = None
    right: BooleanASTNode | None = None


_BOOL_TOKEN_RE = re.compile(r"\(|\)|\bAND\b|\bOR\b|[^\s()]+")


def tokenize_boolean_query(query: str) -> list[str]:
    """Tokenize Boolean query preserving parentheses and AND/OR operators."""
    return _BOOL_TOKEN_RE.findall(query.strip())


def parse_boolean_query(query: str, default_operator: str = "AND") -> BooleanASTNode | None:
    """Parse Boolean query into an AST.

    Syntax & precedence:
    - Parentheses `(...)` group sub-expressions.
    - `AND` binds tighter than `OR`.
    - Adjacent terms without an explicit operator default to `default_operator` (`AND` or `OR`).
    - Explicit leading/trailing/consecutive operators are gracefully handled or raise ValueError.
    """
    tokens = tokenize_boolean_query(query)
    if not tokens:
        return None

    default_op = default_operator.upper()
    if default_op not in {"AND", "OR"}:
        raise ValueError(f"Unsupported default_operator: {default_operator}")

    # Insert implicit operators between adjacent operands/parens
    expanded: list[str] = []
    for tok in tokens:
        if expanded:
            prev = expanded[-1]
            prev_is_operand_end = prev not in {"(", "AND", "OR"}
            curr_is_operand_start = tok not in {")", "AND", "OR"}
            if prev_is_operand_end and curr_is_operand_start:
                expanded.append(default_op)
        expanded.append(tok)

    pos = 0

    def parse_or() -> BooleanASTNode:
        nonlocal pos
        node = parse_and()
        while pos < len(expanded) and expanded[pos] == "OR":
            pos += 1
            rhs = parse_and()
            node = BooleanASTNode(kind="OR", left=node, right=rhs)
        return node

    def parse_and() -> BooleanASTNode:
        nonlocal pos
        node = parse_atom()
        while pos < len(expanded) and expanded[pos] == "AND":
            pos += 1
            rhs = parse_atom()
            node = BooleanASTNode(kind="AND", left=node, right=rhs)
        return node

    def parse_atom() -> BooleanASTNode:
        nonlocal pos
        if pos >= len(expanded):
            raise ValueError(f"Unexpected end of Boolean query: {query!r}")
        tok = expanded[pos]
        if tok == "(":
            pos += 1
            node = parse_or()
            if pos >= len(expanded) or expanded[pos] != ")":
                raise ValueError(f"Unclosed parenthesis in Boolean query: {query!r}")
            pos += 1
            return node
        if tok in {")", "AND", "OR"}:
            raise ValueError(f"Unexpected token {tok!r} in Boolean query: {query!r}")
        pos += 1
        return BooleanASTNode(kind="TERM", value=tok)

    ast = parse_or()
    if pos != len(expanded):
        raise ValueError(f"Unexpected trailing token {expanded[pos]!r} in query: {query!r}")
    return ast


class QueryProcessor:
    """Applies corpus-consistent preprocessing to keyword, Boolean, and phrase queries."""

    def __init__(self, selector: TermSelector) -> None:
        self.selector = selector

    def process_terms(self, query: str) -> list[str]:
        """Return preprocessed query terms in query order (preserving duplicates)."""
        return self.selector.process_query(query)

    def process_phrase(self, phrase: str) -> tuple[list[str], list[int], list[str]]:
        """Return (surviving_terms, original_offsets_in_phrase, raw_normalized_tokens)."""
        return self.selector.process_query_with_positions(phrase)
