from dataclasses import dataclass


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


@dataclass
class Query:
    query_id: str
    text: str


@dataclass
class Qrel:
    query_id: str
    doc_id: str
    relevance: int
