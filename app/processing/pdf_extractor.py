"""Extract text from PDFs page by page with PyMuPDF, keeping page numbers.

Text comes from `get_text("blocks", sort=True)`: blocks approximate paragraphs and come back in
reading order, which gives the chunker natural boundaries. Image-only pages are detected so scanned
documents can be reported as needing OCR instead of being indexed as empty.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pymupdf

from app.core.errors import InvalidInputError


@dataclass
class PageText:
    number: int                       # 1-based, as printed to students
    blocks: list[str] = field(default_factory=list)
    has_images: bool = False

    @property
    def char_count(self) -> int:
        return sum(len(b.strip()) for b in self.blocks)


@dataclass
class ExtractionResult:
    pages: list[PageText]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def total_chars(self) -> int:
        return sum(p.char_count for p in self.pages)


def extract_pdf(data: bytes) -> ExtractionResult:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidInputError(f"unreadable pdf: {type(exc).__name__}",
                                user_message="This PDF is damaged or could not be read.") from exc
    pages: list[PageText] = []
    with doc:
        for index, page in enumerate(doc):
            blocks = [b[4] for b in page.get_text("blocks", sort=True) if b[6] == 0 and b[4].strip()]
            pages.append(PageText(number=index + 1, blocks=blocks, has_images=bool(page.get_images(full=False))))
    return ExtractionResult(pages=pages)


def classify_extraction(result: ExtractionResult, *, min_chars_per_page: int,
                        scanned_ratio: float) -> str:
    """'ok', 'ocr_required' (mostly image-only pages) or 'empty' (no text and no images)."""
    if result.page_count == 0:
        return "empty"
    low_text = [p for p in result.pages if p.char_count < min_chars_per_page]
    if result.total_chars == 0 and not any(p.has_images for p in result.pages):
        return "empty"
    scanned_like = [p for p in low_text if p.has_images]
    if len(scanned_like) / result.page_count >= scanned_ratio:
        return "ocr_required"
    if result.total_chars == 0:
        return "ocr_required"
    return "ok"