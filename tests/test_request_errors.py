"""The UI explains the backend's coded errors and checks the same limits before sending."""

import re
from pathlib import Path

import pytest

from backend.attachments import MAX_CHAT_ATTACHMENTS
from backend.chat_messages import _MESSAGES, chat_message
from backend.routers.chat import MAX_MESSAGE_CHARS

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend" / "src"
CODE_RE = re.compile(
    r"(?:coded_error\(\s*[\w.]+,\s*|AttachmentValidationError\((?:[^()]|\([^()]*\))*?,\s*)\"([a-z_]+)\"", re.S
)


def _backend_codes() -> set[str]:
    files = [ROOT / "backend" / "attachments.py", ROOT / "backend" / "uploads.py", *(ROOT / "backend" / "routers").glob("*.py")]
    return {code for f in files for code in CODE_RE.findall(f.read_text(encoding="utf-8"))}


def test_every_error_code_has_a_text_in_both_languages() -> None:
    if not FRONTEND.exists():
        pytest.skip("frontend sources not available in this environment")
    codes = _backend_codes()
    assert {"file_too_large", "file_type_not_allowed", "file_not_text", "too_many_files", "username_taken"} <= codes

    texts = (FRONTEND / "i18n" / "messages.ts").read_text(encoding="utf-8")
    groups = re.findall(r"^    requestErrors: \{(.*?)^    \}", texts, re.S | re.M)
    assert len(groups) == 2  # EN, DE
    for group in groups:
        assert codes <= set(re.findall(r"^      (\w+):", group, re.M))


def test_frontend_checks_the_same_limits() -> None:
    if not FRONTEND.exists():
        pytest.skip("frontend sources not available in this environment")
    limits = (FRONTEND / "lib" / "chatLimits.ts").read_text(encoding="utf-8")
    assert f"MAX_MESSAGE_CHARS = {MAX_MESSAGE_CHARS};" in limits
    assert f"MAX_CHAT_ATTACHMENTS = {MAX_CHAT_ATTACHMENTS};" in limits


def test_chat_messages_exist_in_both_languages() -> None:
    assert _MESSAGES["en"].keys() == _MESSAGES["de"].keys()
    assert "Modell x/y ist" in chat_message("model_not_found", "de", model="x/y")
    assert chat_message("save_failed", "fr") == chat_message("save_failed", "en")
    assert chat_message("save_failed", None) == chat_message("save_failed", "en")
