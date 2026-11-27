"""Storage for original uploads, kept so documents can be re-indexed.

Keys are built only from ObjectId hex strings (never from the uploaded filename) and are validated, so
a key cannot escape the root directory. Writes are atomic (temp file + rename).
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

_KEY = re.compile(r"^[0-9a-f]{24}/[0-9a-f]{24}/[0-9a-f]{24}\.pdf$")


class FileStore:
    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @staticmethod
    def key_for(user_id: str, course_id: str, document_id: str) -> str:
        key = f"{user_id}/{course_id}/{document_id}.pdf"
        if not _KEY.match(key):
            raise ValueError("invalid storage key")
        return key

    def _path(self, key: str) -> Path:
        if not _KEY.match(key):
            raise ValueError("invalid storage key")
        return self._root / key

    def save(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)

    def read(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)