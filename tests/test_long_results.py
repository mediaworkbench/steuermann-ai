"""Long tool results: the model gets the parts that matter and is told when something is missing."""

import subprocess
import sys

import pytest

from universal_agentic_framework.orchestration.helpers.long_results import (
    TOOL_RESULT_CHARS,
    cut_tool_result,
    select_page_passages,
    shorten_page_result,
)
from universal_agentic_framework.orchestration.respond.prompt_builder import build_tool_results_block


def _encode(texts):
    """Texts about "twin" point one way, all others another."""
    return [[1.0, 0.0] if "twin" in t else [0.0, 1.0] for t in texts]


def _page(total=60_000, footer=""):
    start = "Graz is a city in Austria. "
    end = "The twin towns are Coventry and Trondheim. "
    filler = "Some text about trams and churches. " * ((total - len(start) - len(end)) // 36)
    return start + filler + end + footer


def test_short_results_stay_unchanged():
    assert cut_tool_result("short") == "short"


def test_a_cut_result_says_so():
    block = build_tool_results_block({"ocr_tool": "x" * 50_000}, {}, {})
    assert f"only the first {TOOL_RESULT_CHARS} of 50000 characters are shown" in block


def test_long_page_shows_the_passage_that_fits_the_question():
    shown = select_page_passages(_page(), "What are the twin towns on https://example.org/graz ?", _encode)
    assert shown.startswith("Graz is a city")
    assert "Coventry and Trondheim" in shown
    assert "[…]" in shown and "Long page:" in shown
    assert len(shown) < TOOL_RESULT_CHARS + 1000


def test_short_page_is_shown_whole_without_the_server_footer():
    footer = "\n\n---\n[Content info: Showing characters 0-20 of 20 total | cache=miss]"
    assert select_page_passages("Twenty characters...." + footer, "What is it?", _encode) == "Twenty characters...."


def test_page_longer_than_what_was_fetched():
    footer = "\n\n---\n[Content info: Showing characters 0-20 of 900 total. Use start_index=20 to see more | cache=hit]"
    shown = select_page_passages("Twenty characters...." + footer, "What is it?", _encode)
    assert shown.endswith("[The page is longer; you can't see the rest.]")


def test_message_with_only_an_address_shows_the_beginning():
    shown = select_page_passages(_page(), "https://example.org/graz", _encode)
    assert shown.startswith("Graz is a city")
    assert "Cut off here" in shown


def test_shorten_page_result_replaces_the_text_the_model_reads():
    results = {"extract_webpage_mcp": _page(), "calculator_tool": "4"}
    executed = {"extract_webpage_mcp": {"output_text": _page()}}
    shorten_page_result(results, executed, "twin towns?", _encode)
    assert "Coventry" in executed["extract_webpage_mcp"]["output_text"]
    assert results["extract_webpage_mcp"] == executed["extract_webpage_mcp"]["output_text"]
    assert results["calculator_tool"] == "4"


@pytest.mark.parametrize("results", [{}, {"extract_webpage_mcp": ""}])
def test_nothing_to_shorten(results):
    shorten_page_result(results, {}, "q", _encode)
    assert results in ({}, {"extract_webpage_mcp": ""})


def test_text_without_sentences_or_spaces_is_split_without_loss():
    text = "word " * 5000 + "x" * 5000
    shown = select_page_passages(text, "twin", _encode)
    assert len(shown) < TOOL_RESULT_CHARS + 1000


def test_the_assistant_service_starts_without_the_document_libraries():
    """Its image leaves out the ingestion packages, so a local import can't show the problem."""
    code = (
        "import sys; sys.modules['pypdf'] = None; sys.modules['docx'] = None\n"
        "import universal_agentic_framework.orchestration.graph_builder"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-500:]
