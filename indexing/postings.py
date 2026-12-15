"""Posting records shared by standard and positional inverted indexes."""

from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Posting:
    """A term's frequency and optional zero-based positions in one document."""

    doc_id: str
    tf: int
    positions: list[int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.doc_id, str):
            raise TypeError("doc_id must be a string")
        if type(self.tf) is not int or self.tf <= 0:
            raise ValueError("tf must be a positive integer")
        if self.positions is None:
            return
        if not isinstance(self.positions, list):
            raise TypeError("positions must be a list of integers or None")
        if any(type(position) is not int or position < 0 for position in self.positions):
            raise ValueError("positions must contain non-negative integers")
        if self.positions != sorted(set(self.positions)):
            raise ValueError("positions must be sorted and unique")
        if self.tf != len(self.positions):
            raise ValueError("tf must equal the number of positions")
