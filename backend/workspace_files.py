"""Shared workspace-document file rules.

Used by the workspace router (uploads, renames) and the chat router (documents the
assistant creates), so both paths accept exactly the same file types, names and sizes.
"""

from __future__ import annotations

import os
import re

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

# Per-extension allowed MIME types — text/plain is accepted universally as a browser fallback
EXT_ALLOWED_MIMES: dict[str, frozenset[str]] = {
    ".txt": frozenset({"text/plain"}),
    ".md": frozenset({"text/markdown", "text/x-markdown", "text/plain"}),
    ".markdown": frozenset({"text/markdown", "text/x-markdown", "text/plain"}),
    ".json": frozenset({"application/json", "text/plain"}),
    ".yaml": frozenset({"application/yaml", "application/x-yaml", "text/yaml", "text/x-yaml", "text/plain"}),
    ".yml": frozenset({"application/yaml", "application/x-yaml", "text/yaml", "text/x-yaml", "text/plain"}),
    ".csv": frozenset({"text/csv", "text/plain"}),
    ".html": frozenset({"text/html", "text/plain"}),
    ".xml": frozenset({"text/xml", "application/xml", "text/plain"}),
    ".jpg": frozenset({"image/jpeg"}),
    ".jpeg": frozenset({"image/jpeg"}),
    ".png": frozenset({"image/png"}),
    ".gif": frozenset({"image/gif"}),
    ".webp": frozenset({"image/webp"}),
}

WORKSPACE_MAX_FILE_BYTES: int = int(os.getenv("WORKSPACE_MAX_FILE_BYTES", "10485760"))

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_\-. ]{1,255}$")
