"""Clean extracted text: normalise Unicode, repair hyphenation, drop running headers, footers and page numbers."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from app.processing.pdf_extractor import PageText

_SOFT_HYPHEN = "­"
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_WS = re.compile("[ \t  -​　]+")
_PAGE_NUMBER = re.compile(r"^\s*(page\s+)?[-–—(]?\s*\d{1,4}\s*[-–—)]?(\s*(of|/)\s*\d{1,4})?\s*$", re.I)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalise_block(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace(_SOFT_HYPHEN, "")
    text = _CONTROL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = [_WS.sub(" ", line).strip() for line in text.splitlines()]
    return " ".join(line for line in lines if line)


def _signature(block: str) -> str:
    """Digits collapsed, so 'Lecture 3 — page 4' and '... page 5' count as the same running header."""
    return re.sub(r"\d+", "#", block.lower()).strip()


def clean_pages(pages: list[PageText], *, edge_blocks: int = 2, repeat_ratio: float = 0.5) -> list[PageText]:
    """Return new PageText objects with cleaned blocks.

    A block in the first or last `edge_blocks` positions of a page is treated as a running header or
    footer when the same signature appears on more than `repeat_ratio` of pages (needs >= 3 pages).
    """
    normalised = [[normalise_block(b) for b in p.blocks] for p in pages]
    normalised = [[b for b in blocks if b] for blocks in normalised]

    repeated: set[str] = set()
    if len(pages) >= 3:
        counts: Counter[str] = Counter()
        for blocks in normalised:
            edge = blocks[:edge_blocks] + blocks[-edge_blocks:] if blocks else []
            counts.update({_signature(b) for b in edge})
        repeated = {sig for sig, n in counts.items() if n / len(pages) > repeat_ratio}

    cleaned: list[PageText] = []
    for page, blocks in zip(pages, normalised, strict=True):
        kept: list[str] = []
        last = len(blocks) - 1
        for i, block in enumerate(blocks):
            at_edge = i < edge_blocks or i > last - edge_blocks
            if at_edge and _signature(block) in repeated:
                continue
            if _PAGE_NUMBER.match(block):
                continue
            kept.append(block)
        cleaned.append(PageText(number=page.number, blocks=kept, has_images=page.has_images))
    return cleaned