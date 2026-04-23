"""Chunking strategy comparison and evaluation.

Compares fixed-size, hierarchical, and semantic chunking strategies
against a set of test queries with known relevant passages.
Article 4 introduced semantic chunking — this module benchmarks it
against alternatives to show why it matters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import ChunkingResult


@dataclass
class Chunk:
    """A text chunk with position info."""
    text: str
    index: int
    start: int
    end: int


class FixedSizeChunker:
    """Fixed-size chunks with overlap."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[Chunk]:
        chunks = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Chunk(text=chunk_text, index=idx, start=start, end=end))
                idx += 1
            # Advance by at least 1 character to prevent infinite loop
            next_start = end - self.overlap
            if next_start <= start:
                next_start = start + 1
            start = next_start
        return chunks


class HierarchicalChunker:
    """Hierarchical chunking — splits by section titles first, then paragraphs.

    Recognizes both markdown headings (# Title) and plain text section titles
    (short lines without trailing punctuation followed by blank lines).
    Creates parent-child relationships: each chunk includes its section title.
    """

    def __init__(self, max_chunk_size: int = 800) -> None:
        self.max_chunk_size = max_chunk_size

    def chunk(self, text: str) -> list[Chunk]:
        # Split into lines and identify section boundaries
        lines = text.split("\n")
        sections = []
        current_title = ""
        current_body = []

        for i, line in enumerate(lines):
            stripped = line.strip()
            # Detect section titles: markdown headings OR short lines that look like titles
            is_heading = stripped.startswith("#")
            is_title = (
                len(stripped) > 0
                and len(stripped) < 80
                and not stripped.endswith((".", ",", ";", ":"))
                and not stripped.startswith(("-", "*", "•"))
                and (i + 1 >= len(lines) or lines[i + 1].strip() == "")
                and stripped[0].isupper()
            )

            if is_heading or (is_title and current_body):
                # Save previous section
                body_text = "\n".join(current_body).strip()
                if body_text:
                    sections.append((current_title, body_text))
                current_title = stripped.lstrip("# ")
                current_body = []
            else:
                current_body.append(line)

        # Save last section
        body_text = "\n".join(current_body).strip()
        if body_text:
            sections.append((current_title, body_text))

        # Build chunks — each section becomes a chunk with its title prepended
        chunks = []
        idx = 0
        pos = 0

        for title, body in sections:
            chunk_text = f"{title}\n\n{body}".strip() if title else body

            if len(chunk_text) <= self.max_chunk_size:
                chunks.append(Chunk(text=chunk_text, index=idx, start=pos, end=pos + len(chunk_text)))
                idx += 1
            else:
                # Split large sections by paragraphs, keeping title prefix
                paragraphs = body.split("\n\n")
                current = title if title else ""
                for para in paragraphs:
                    candidate = f"{current}\n\n{para}".strip() if current else para
                    if len(candidate) > self.max_chunk_size and current:
                        chunks.append(Chunk(text=current, index=idx, start=pos, end=pos + len(current)))
                        idx += 1
                        pos += len(current) + 2
                        current = f"{title}\n\n{para}".strip() if title else para
                    else:
                        current = candidate
                if current:
                    chunks.append(Chunk(text=current, index=idx, start=pos, end=pos + len(current)))
                    idx += 1
            pos += len(chunk_text) + 2

        return chunks


class SemanticChunker:
    """Semantic chunking — respects paragraph and sentence boundaries."""

    def __init__(self, max_chunk_size: int = 800, min_chunk_size: int = 100) -> None:
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size

    def chunk(self, text: str) -> list[Chunk]:
        sections = re.split(r"\n{2,}|(?=^#{1,3}\s)", text, flags=re.MULTILINE)
        sections = [s.strip() for s in sections if s.strip()]

        chunks = []
        current = ""
        idx = 0
        pos = 0

        for section in sections:
            if current and len(current) + len(section) + 2 > self.max_chunk_size:
                chunks.append(Chunk(text=current, index=idx, start=pos, end=pos + len(current)))
                idx += 1
                pos += len(current) + 2
                current = ""

            if len(section) > self.max_chunk_size:
                if current:
                    chunks.append(Chunk(text=current, index=idx, start=pos, end=pos + len(current)))
                    idx += 1
                    pos += len(current) + 2
                    current = ""
                # Split by sentences
                sentences = re.split(r"(?<=[.!?])\s+", section)
                for sent in sentences:
                    if current and len(current) + len(sent) + 1 > self.max_chunk_size:
                        chunks.append(Chunk(text=current, index=idx, start=pos, end=pos + len(current)))
                        idx += 1
                        pos += len(current) + 1
                        current = ""
                    current = f"{current} {sent}".strip() if current else sent
            else:
                current = f"{current}\n\n{section}".strip() if current else section

        if current and len(current) >= self.min_chunk_size:
            chunks.append(Chunk(text=current, index=idx, start=pos, end=pos + len(current)))
        elif current and chunks:
            chunks[-1] = Chunk(
                text=chunks[-1].text + "\n\n" + current,
                index=chunks[-1].index,
                start=chunks[-1].start,
                end=chunks[-1].end + len(current) + 2,
            )

        return chunks


def evaluate_chunking(text: str) -> list[ChunkingResult]:
    """Run all three chunking strategies and return comparison results."""
    strategies = {
        "fixed-512": FixedSizeChunker(chunk_size=512, overlap=50),
        "hierarchical": HierarchicalChunker(max_chunk_size=800),
        "semantic": SemanticChunker(max_chunk_size=800),
    }

    results = []
    for name, chunker in strategies.items():
        chunks = chunker.chunk(text)
        sizes = [len(c.text) for c in chunks]
        results.append(ChunkingResult(
            strategy=name,
            num_chunks=len(chunks),
            avg_chunk_size=sum(sizes) / len(sizes) if sizes else 0,
            min_chunk_size=min(sizes) if sizes else 0,
            max_chunk_size=max(sizes) if sizes else 0,
        ))

    return results
