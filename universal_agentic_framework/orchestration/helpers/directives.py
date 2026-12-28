"""Directive parsing helpers for exact-reply and structured output detection."""

import re
from typing import Optional


# The wanted text follows a colon or stands in quotes. Without either it is a requirement
# for the answer ("respond with exactly three sentences"), not the answer itself.
_EXACT_REPLY_RE = re.compile(
    r"\b(?:(?:reply|respond|answer)\s+with\s+exactly|antworte\s+(?:genau|exakt)\s+mit)"
    r"(?:\s*:\s*(?P<colon>[^\n\r]+)|\s+(?P<quoted>\"[^\"\n]+\"|'[^'\n]+'|“[^”\n]+”|„[^“”\n]+[“”]))\s*$",
    re.IGNORECASE,
)


def extract_exact_reply_directive(user_msg: str) -> Optional[str]:
    """Extract strict literal response directives from user text.

    Supports patterns like:
    - Reply with exactly: FOO
    - Respond with exactly "FOO"
    - Antworte genau mit: FOO
    """
    match = _EXACT_REPLY_RE.search(user_msg or "")
    if not match:
        return None
    text = (match["colon"] or match["quoted"]).strip()
    if len(text) > 2 and (text[0], text[-1]) in {('"', '"'), ("'", "'"), ("“", "”"), ("„", "“"), ("„", "”")}:
        text = text[1:-1].strip()
    return text or None
