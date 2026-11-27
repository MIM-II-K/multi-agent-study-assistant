"""Validation of uploaded PDFs before anything is stored or parsed further.

Checks, in order: filename and extension, size, magic bytes, that PyMuPDF can open it, encryption, page
count. Each failure raises InvalidInputError with a message the student can act on.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

import pymupdf

from app.core.errors import InvalidInputError

PDF_MAGIC = b"%PDF-"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ ()\-]+")


@dataclass(frozen=True)
class ValidatedPdf:
    data: bytes
    display_name: str
    sha256: str
    page_count: int


def safe_display_name(filename: str) -> str:
    """A display-only name. It is never used to build a filesystem path."""
    name = unicodedata.normalize("NFKC", filename).replace("\\", "/").split("/")[-1].strip()
    name = _SAFE_NAME.sub("_", name)[:200].strip(" .")
    return name or "document.pdf"


def validate_pdf(filename: str, data: bytes, *, max_mb: int, max_pages: int) -> ValidatedPdf:
    if not filename.lower().endswith(".pdf"):
        raise InvalidInputError("bad extension", user_message="Only PDF files can be uploaded.")
    if not data:
        raise InvalidInputError("empty upload", user_message="The file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise InvalidInputError("too large", user_message=f"The file is larger than the {max_mb} MB limit.")
    # Tolerate a few junk bytes before the header, as PDF readers do.
    if PDF_MAGIC not in data[:1024]:
        raise InvalidInputError("bad magic", user_message="This file is not a valid PDF.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass or doc.is_encrypted:
                raise InvalidInputError("encrypted", user_message="This PDF is password-protected. "
                                        "Please upload a version without a password.")
            page_count = doc.page_count
    except InvalidInputError:
        raise
    except Exception as exc:  # PyMuPDF raises several types for damaged files
        raise InvalidInputError(f"unreadable pdf: {type(exc).__name__}",
                                user_message="This PDF is damaged or could not be read.") from exc
    if page_count == 0:
        raise InvalidInputError("no pages", user_message="This PDF has no pages.")
    if page_count > max_pages:
        raise InvalidInputError("too many pages",
                                user_message=f"This PDF has {page_count} pages; the limit is {max_pages}.")
    return ValidatedPdf(data=data, display_name=safe_display_name(filename),
                        sha256=hashlib.sha256(data).hexdigest(), page_count=page_count)