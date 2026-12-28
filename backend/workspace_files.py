"""Shared workspace-document file rules.

Used by the workspace router (uploads, renames) and the chat router (documents the
assistant creates), so both paths accept exactly the same file types, names and sizes.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any, Optional
import unicodedata
import uuid

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({
    ".txt", ".md", ".markdown",
    ".json", ".yaml", ".yml",
    ".csv", ".html", ".xml",
    ".jpg", ".jpeg", ".png", ".gif", ".webp",
})

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".gif", ".webp"})

TEXT_EXTENSIONS: frozenset[str] = ALLOWED_EXTENSIONS - IMAGE_EXTENSIONS

EXT_TO_MIME: dict[str, str] = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".json": "application/json",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".csv": "text/csv",
    ".html": "text/html",
    ".xml": "text/xml",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

# Per-extension allowed MIME types — text/plain is accepted universally as a browser fallback.
# Browsers take the type from the operating system: with Excel installed, Windows calls
# CSV files "application/vnd.ms-excel".
EXT_ALLOWED_MIMES: dict[str, frozenset[str]] = {
    ".txt": frozenset({"text/plain"}),
    ".md": frozenset({"text/markdown", "text/x-markdown", "text/plain"}),
    ".markdown": frozenset({"text/markdown", "text/x-markdown", "text/plain"}),
    ".json": frozenset({"application/json", "text/json", "text/plain"}),
    ".yaml": frozenset({"application/yaml", "application/x-yaml", "text/yaml", "text/x-yaml", "text/plain"}),
    ".yml": frozenset({"application/yaml", "application/x-yaml", "text/yaml", "text/x-yaml", "text/plain"}),
    ".csv": frozenset({
        "text/csv", "application/csv", "text/x-csv", "text/comma-separated-values",
        "application/vnd.ms-excel", "text/plain",
    }),
    ".html": frozenset({"text/html", "text/plain"}),
    ".xml": frozenset({"text/xml", "application/xml", "text/plain"}),
    ".jpg": frozenset({"image/jpeg"}),
    ".jpeg": frozenset({"image/jpeg"}),
    ".png": frozenset({"image/png"}),
    ".gif": frozenset({"image/gif"}),
    ".webp": frozenset({"image/webp"}),
}

# What browsers send when the operating system knows no type for the file.
_UNKNOWN_MIMES = frozenset({"", "application/octet-stream", "binary/octet-stream"})


def upload_mime_type(filename: str, content_type: Optional[str]) -> Optional[str]:
    """The MIME type to store for an upload, or None when the type the browser sent
    contradicts the file extension."""
    ext = Path(filename).suffix.lower()
    declared = (content_type or "").split(";")[0].strip().lower()
    if declared in _UNKNOWN_MIMES or declared in EXT_ALLOWED_MIMES.get(ext, frozenset()):
        return EXT_TO_MIME.get(ext, "text/plain")
    return None


WORKSPACE_MAX_FILE_BYTES: int = int(os.getenv("WORKSPACE_MAX_FILE_BYTES", "10485760"))

# Names are shown and stored as the user wrote them (any language); the copy on disk gets
# its own ASCII name. Refused is only what breaks paths, headers or quoting.
_FORBIDDEN_FILENAME_CHARS = frozenset('/\\:*?"<>|`')
_MAX_STEM_LENGTH = 120


def normalize_filename(name: str) -> str:
    """One spelling per name: macOS sends "ü" as two characters, and puts a special
    space into screenshot names."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", name or "")).strip()


def is_valid_filename(name: str) -> bool:
    return 0 < len(name) <= 255 and name.isprintable() and not _FORBIDDEN_FILENAME_CHARS & set(name)


def clean_filename(name: str, default: str = "document.txt") -> str:
    """The display name for an uploaded or created file."""
    base = normalize_filename(re.split(r"[/\\]", name or "")[-1])
    base = "".join(c if c.isprintable() and c not in _FORBIDDEN_FILENAME_CHARS else "_" for c in base)
    suffix = Path(base).suffix
    stem = base[: len(base) - len(suffix)][:_MAX_STEM_LENGTH].strip()
    return f"{stem}{suffix}" if stem else default


def unused_filename(document_store: Any, *, user_id: str, filename: str) -> str:
    """``filename``, or ``name-2.ext`` when the user already has a document called that."""
    suffix = Path(filename).suffix
    stem = filename[: len(filename) - len(suffix)]
    candidate = filename
    for counter in range(2, 100):
        if not document_store.filename_exists(user_id=user_id, filename=candidate):
            return candidate
        candidate = f"{stem}-{counter}{suffix}"
    return f"{stem}-{uuid.uuid4().hex[:8]}{suffix}"
