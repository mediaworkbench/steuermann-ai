"""Keeping long tool results within the prompt without hiding that something is missing."""

import re
from typing import Any, Callable, Dict, List, Sequence

import numpy as np

# Share of the prompt one tool result may take, in characters (about 3,000 tokens).
TOOL_RESULT_CHARS = 12000

_PAGE_START_CHARS = 3000
# Up to 800 characters, ending with a sentence where possible, else with a word.
_PASSAGE = re.compile(r"\S(?:.{0,798}[.!?](?=\s|$)|.{0,799}(?=\s|$)|.{0,799})", re.DOTALL)
_GAP = "\n[…]\n"
_URL = re.compile(r"(?:https?://|www\.)\S+")
# Footer of the page server; its "use start_index" advice is of no use to the answering model.
_PAGE_FOOTER = re.compile(r"\s*---\s*\[Content info: Showing characters \d+-(\d+) of (\d+) total[^\]]*\]\s*$")


def cut_tool_result(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
    """``text``, or its beginning with a note that tells the model the rest is missing."""
    if len(text) <= limit:
        return text
    return (
        f"{text[:limit]}\n[Cut off here: only the first {limit} of {len(text)} characters are shown. "
        "You can't see the rest: don't guess it, and say so if the answer may be in it.]"
    )


def select_page_passages(
    page: str,
    question: str,
    encode: Callable[[List[str]], Sequence[Sequence[float]]],
    limit: int = TOOL_RESULT_CHARS,
) -> str:
    """The page text, or for a long page its beginning plus the passages closest to the question."""
    footer = _PAGE_FOOTER.search(page)
    text = page[: footer.start()] if footer else page
    fetched_all = not footer or int(footer[1]) >= int(footer[2])
    question = _URL.sub("", question).strip()
    if len(text) <= limit or not question:
        shown = cut_tool_result(text, limit)
        if len(text) <= limit and not fetched_all:
            shown += "\n[The page is longer; you can't see the rest.]"
        return shown

    passages = [match.group() for match in _PASSAGE.finditer(text)]
    vectors = np.asarray(encode([question, *passages]), dtype=float)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    scores = vectors[1:] @ vectors[0]

    chosen: set[int] = set()
    size = 0

    def add(index: int, budget: int) -> None:
        nonlocal size
        if index < len(passages) and index not in chosen and size + len(passages[index]) <= budget:
            chosen.add(index)
            size += len(passages[index])

    for index in range(len(passages)):
        if size >= _PAGE_START_CHARS:
            break
        add(index, limit)
    for index in np.argsort(-scores):
        add(int(index), limit)
        add(int(index) + 1, limit)  # lists and explanations often go on in the next passage

    parts: List[str] = []
    previous = -1
    for index in sorted(chosen):
        parts.append(("" if index == 0 else "\n" if index == previous + 1 else _GAP) + passages[index])
        previous = index
    return (
        f"{''.join(parts)}\n[Long page: {size} of {len(text) if fetched_all else footer[2]} characters are shown, "
        "namely the beginning and the passages that fit the question best; […] marks left-out parts. "
        "If the answer isn't here, say that you only saw parts of the page.]"
    )


def shorten_page_result(
    tool_results: Dict[str, str],
    tool_execution_results: Dict[str, Dict[str, Any]],
    question: str,
    encode: Callable[[List[str]], Sequence[Sequence[float]]],
) -> None:
    """Replace a long result of the web page tool with the parts that matter, in place."""
    page = str(tool_results.get("extract_webpage_mcp") or "")
    if not page:
        return
    shown = select_page_passages(page, question, encode)
    tool_results["extract_webpage_mcp"] = shown
    if "extract_webpage_mcp" in tool_execution_results:
        tool_execution_results["extract_webpage_mcp"]["output_text"] = shown
