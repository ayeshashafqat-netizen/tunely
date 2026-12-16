"""Split documents into passages.

Methods (``config["chunker"]["method"]``):
  * ``recursive`` — LangChain's RecursiveCharacterTextSplitter (paragraph → sentence → word)
                    when ``langchain-text-splitters`` is installed, else the built-in equivalent
  * ``fixed``     — fixed-size character windows with overlap
  * ``sentence``  — pack whole sentences up to ``chunk_size`` characters
  * ``none``      — one passage per document
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .data import Document


@dataclass
class Passage:
    doc_id: str
    text: str


_SENT = re.compile(r"(?<=[.!?])\s+")


def _fixed(text: str, size: int, overlap: int) -> list[str]:
    step = max(1, size - overlap)
    return [text[i:i + size] for i in range(0, max(1, len(text) - overlap), step)] or [text]


def _pack(units: list[str], size: int, overlap: int, sep: str) -> list[str]:
    out, cur = [], ""
    for u in units:
        if not cur:
            cur = u
        elif len(cur) + len(sep) + len(u) <= size:
            cur += sep + u
        else:
            out.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = (tail + sep + u) if tail else u
    if cur:
        out.append(cur)
    return out


def _recursive(text: str, size: int, overlap: int) -> list[str]:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_text(text) or [text]
    except ImportError:
        pass
    if len(text) <= size:
        return [text]
    for sep, splitter in (("\n\n", re.compile(r"\n\s*\n")), (" ", _SENT), (" ", re.compile(r"\s+"))):
        parts = [p for p in splitter.split(text) if p.strip()]
        if len(parts) > 1 and max(len(p) for p in parts) <= size:
            return _pack(parts, size, overlap, sep)
    return _fixed(text, size, overlap)


def split_documents(docs: list[Document], chunker: dict | None) -> list[Passage]:
    chunker = chunker or {}
    method = chunker.get("method", "recursive")
    size = int(chunker.get("chunk_size", 512))
    overlap = int(chunker.get("chunk_overlap", 0))
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    out: list[Passage] = []
    for d in docs:
        text = f"{d.title}\n{d.text}".strip() if d.title else d.text
        if method == "none":
            pieces = [text]
        elif method == "fixed":
            pieces = _fixed(text, size, overlap)
        elif method == "sentence":
            pieces = _pack([s for s in _SENT.split(text) if s.strip()], size, overlap, " ")
        elif method == "recursive":
            pieces = _recursive(text, size, overlap)
        else:
            raise ValueError(f"unknown chunker method {method!r}")
        out.extend(Passage(d.id, p) for p in pieces if p.strip())
    return out
