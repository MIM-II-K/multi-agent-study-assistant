"""Token-aware recursive chunking that preserves page ranges.

Units are paragraphs (PDF blocks). A paragraph longer than the chunk size is split into sentences, and
a sentence longer than the chunk size into word windows. Units are then packed greedily into chunks of
at most `size` tokens; each new chunk starts with the trailing units of the previous one, up to
`overlap` tokens, so a fact that straddles a boundary is retrievable from either side. A chunk that is
at least half full ends at a page break, so most citations name a single page; pages with very little
text (slides) are still merged.

Token counts come from a `TokenCounter`, normally the embedding model's own tokenizer, so chunks never
exceed what the model can embed.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.processing.pdf_extractor import PageText

TokenCounter = Callable[[str], int]
CHUNKER_VERSION = "recursive-v1"

_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\"'])")


@dataclass(frozen=True)
class Unit:
    text: str
    page: int
    tokens: int


@dataclass(frozen=True)
class TextChunk:
    index: int
    text: str
    page_start: int
    page_end: int
    token_count: int


def simple_token_count(text: str) -> int:
    """Approximate tokenizer: words and punctuation. Used in tests and as a fallback."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def _split_words(text: str, page: int, size: int, count: TokenCounter) -> list[Unit]:
    words, units, current = text.split(), [], []
    for word in words:
        candidate = " ".join([*current, word])
        if current and count(candidate) > size:
            joined = " ".join(current)
            units.append(Unit(joined, page, count(joined)))
            current = [word]
        else:
            current.append(word)
    if current:
        joined = " ".join(current)
        units.append(Unit(joined, page, count(joined)))
    return units


def _units(pages: list[PageText], size: int, count: TokenCounter) -> list[Unit]:
    units: list[Unit] = []
    for page in pages:
        for block in page.blocks:
            tokens = count(block)
            if tokens <= size:
                units.append(Unit(block, page.number, tokens))
                continue
            for sentence in _SENTENCE_END.split(block):
                sentence = sentence.strip()
                if not sentence:
                    continue
                s_tokens = count(sentence)
                if s_tokens <= size:
                    units.append(Unit(sentence, page.number, s_tokens))
                else:
                    units.extend(_split_words(sentence, page.number, size, count))
    return units


def chunk_pages(pages: list[PageText], *, size: int, overlap: int, count: TokenCounter = simple_token_count
                ) -> list[TextChunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    units = _units(pages, size, count)
    chunks: list[TextChunk] = []
    current: list[Unit] = []
    current_tokens = 0
    fresh = 0  # units in `current` that did not come from the previous chunk's overlap

    def emit() -> None:
        text = "\n".join(u.text for u in current)
        chunks.append(TextChunk(index=len(chunks), text=text, page_start=min(u.page for u in current),
                                page_end=max(u.page for u in current), token_count=max(1, count(text))))

    for unit in units:
        # Prefer page boundaries once a chunk is half full: citations then point at a single page.
        # No overlap is carried across a page break, so the new chunk starts on its own page.
        if current and unit.page != current[-1].page and current_tokens >= size // 2:
            emit()
            current, current_tokens, fresh = [], 0, 0
        elif current and current_tokens + unit.tokens > size:
            emit()
            carried: list[Unit] = []
            carried_tokens = 0
            for prev in reversed(current):
                if carried_tokens + prev.tokens > overlap or carried_tokens + prev.tokens + unit.tokens > size:
                    break
                carried.insert(0, prev)
                carried_tokens += prev.tokens
            current, current_tokens, fresh = carried, carried_tokens, 0
        current.append(unit)
        current_tokens += unit.tokens
        fresh += 1
    if current and fresh:
        emit()
    return chunks