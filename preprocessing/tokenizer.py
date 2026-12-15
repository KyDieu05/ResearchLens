"""Deterministic regex tokenizer preserving pre-filter token offsets."""

from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_TOKEN_PATTERN = r"[a-z0-9]+"


@dataclass(frozen=True, slots=True)
class TokenSpan:
    """Normalized token with original pre-filter index and source field."""

    token: str
    position: int
    field: str


class Tokenizer:
    """Lowercase + alphanumeric regex tokenizer with field-boundary offset gap."""

    def __init__(
        self,
        pattern: str = DEFAULT_TOKEN_PATTERN,
        lowercase: bool = True,
        field_boundary_gap: int = 1,
    ) -> None:
        self.pattern = pattern
        self.lowercase = lowercase
        self.field_boundary_gap = field_boundary_gap
        self._regex = re.compile(pattern)

    def tokenize(self, text: str) -> list[str]:
        """Tokenize a single string into normalized raw tokens."""
        if not text:
            return []
        normalized = text.lower() if self.lowercase else text
        return self._regex.findall(normalized)

    def tokenize_fields(self, title: str, text: str) -> list[TokenSpan]:
        """Tokenize title + text with a gap at the boundary to block cross-field phrases."""
        spans: list[TokenSpan] = []
        pos = 0
        title_tokens = self.tokenize(title)
        for tok in title_tokens:
            spans.append(TokenSpan(token=tok, position=pos, field="title"))
            pos += 1

        if title_tokens:
            pos += self.field_boundary_gap

        text_tokens = self.tokenize(text)
        for tok in text_tokens:
            spans.append(TokenSpan(token=tok, position=pos, field="text"))
            pos += 1

        return spans
