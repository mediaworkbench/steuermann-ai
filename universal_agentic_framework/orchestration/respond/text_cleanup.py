"""Pure text-cleanup helpers for model output sanitization.

Extracted from node_generate_response, where control-token stripping was duplicated across
the main path and three retry paths, and URL filtering was an inline closure.
"""

from __future__ import annotations

import re
from typing import List, Set, Tuple

# Second form: Gemma's one-sided markers, ``<|tool_call>call:name{…}<tool_call|>`` (a call cut
# off by the token cap runs to the end of the text).
_CONTROL_BLOCK_RE = re.compile(
    r"<\|tool_call_start\|>.*?<\|tool_call_end\|>|<\|tool_call>.*?(?:<tool_call\|>|\Z)", re.DOTALL
)
_CONTROL_TAG_RE = re.compile(
    r"<\|[^|>\s]+\|>|<\|(?:tool|tool_call|tool_response|turn|channel)>|<(?:tool|tool_call|tool_response|turn|channel)\|>"
)
_TOOL_RESULT_PLACEHOLDER_RE = re.compile(r"^\s*\[Tool Result\]\s*$", re.MULTILINE)
# A URL ends at whitespace or at the markdown/quoting around it (`…`, "…", <…>, […](…), table
# pipes); balanced parentheses belong to it ("…/Bundeskanzler_(Deutschland)").
_URL_CHAR = r"[^\s()\[\]{}<>`\"|\\“”„«»]"
_URL_RE = re.compile(rf"https?://(?:{_URL_CHAR}|\({_URL_CHAR}*\))+")
# Sentence punctuation and emphasis markers that can directly follow a URL ("**https://…**.").
_URL_TRAILING_PUNCT = ".,;:!?*_'"
# Inline reasoning blocks some local models put into the answer content (the native
# ``reasoning_content`` field never reaches the content). An unterminated block (output
# truncated mid-reasoning) runs to the end of the text. Same tag set the LangGraph stream
# parser routes to ``thinking`` events.
_REASONING_BLOCK_RE = re.compile(
    r"<(thinking|reflection|think)>.*?(?:</\1>|\Z)", re.DOTALL | re.IGNORECASE
)


def strip_reasoning_blocks(text: str) -> str:
    """Remove inline ``<think>``/``<thinking>``/``<reflection>`` blocks and strip whitespace.

    A truncated block (no closing tag) removes everything after its opening tag, so a reply
    that is only reasoning collapses to ``""``. Safe on any text (no-op without tags).
    """
    if not text:
        return text
    return _REASONING_BLOCK_RE.sub("", text).strip()


def strip_control_tokens(text: str) -> str:
    """Remove leaked tool-call/control tokens and stray placeholders, then strip whitespace.

    Handles ``<|tool_call_start|>…<|tool_call_end|>`` and ``<|tool_call>…<tool_call|>`` blocks, bare ``<|…|>`` control tags, and
    the ``[Tool Result]`` placeholder some models emit when confused by tool headers. Safe to
    apply to any model output (a no-op when none are present).
    """
    if not text:
        return text
    text = _CONTROL_BLOCK_RE.sub("", text)
    text = _CONTROL_TAG_RE.sub("", text)
    text = _TOOL_RESULT_PLACEHOLDER_RE.sub("", text)
    return text.strip()


def extract_urls(text: str) -> List[str]:
    """All URLs in ``text`` in order, without surrounding markdown, quotes or punctuation."""
    return [u.rstrip(_URL_TRAILING_PUNCT) for u in _URL_RE.findall(text or "")]


def filter_untrusted_urls(text: str, allowed_urls: Set[str]) -> Tuple[str, int]:
    """Replace URLs not present in ``allowed_urls`` with "source omitted".

    Only the URL itself is replaced; markdown and punctuation around it stay. Trailing
    punctuation and a trailing slash don't matter for the comparison. Returns
    ``(filtered_text, removed_count)``.
    """
    def _normalize(url: str) -> str:
        return url.rstrip(_URL_TRAILING_PUNCT).rstrip("/")

    allowed_norm = {_normalize(a) for a in allowed_urls}
    removed = 0

    def _replace(match: "re.Match[str]") -> str:
        nonlocal removed
        raw = match.group(0)
        if _normalize(raw) in allowed_norm:
            return raw
        removed += 1
        return "source omitted" + raw[len(raw.rstrip(_URL_TRAILING_PUNCT)):]

    return _URL_RE.sub(_replace, text), removed
