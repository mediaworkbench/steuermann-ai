"""Unit tests for the pure text-cleanup helpers extracted from node_generate_response (W3)."""

import pytest

from universal_agentic_framework.orchestration.respond.text_cleanup import (
    extract_urls,
    strip_control_tokens,
    strip_reasoning_blocks,
    filter_untrusted_urls,
)


def test_strip_control_tokens_removes_blocks_tags_and_placeholder():
    raw = "Hello <|tool_call_start|>{json}<|tool_call_end|> there <|channel|>\n[Tool Result]\n"
    assert strip_control_tokens(raw) == "Hello  there"


def test_strip_control_tokens_removes_one_sided_tool_call():
    call = '<|tool_call>call:analyze_image_tool{image_source:<|"|>/data/i.png<|"|>}<tool_call|>'
    assert strip_control_tokens(call) == ""
    assert strip_control_tokens(f"Sure. {call} Done.") == "Sure.  Done."
    assert strip_control_tokens("Sure. <|tool_call>call:ocr_tool{image_sou") == "Sure."  # cut off
    assert strip_control_tokens("<|channel>Hi<channel|>") == "Hi"


def test_strip_control_tokens_noop_on_clean_text():
    assert strip_control_tokens("a <| b, x |> f, <T|>") == "a <| b, x |> f, <T|>"
    assert strip_control_tokens("just a normal answer") == "just a normal answer"
    assert strip_control_tokens("") == ""
    assert strip_control_tokens(None) is None


def test_filter_untrusted_urls_replaces_unknown_only():
    text = "See https://allowed.com/p and https://evil.com/x"
    out, removed = filter_untrusted_urls(text, {"https://allowed.com/p"})
    assert "https://allowed.com/p" in out
    assert "https://evil.com/x" not in out
    assert "source omitted" in out
    assert removed == 1


def test_filter_untrusted_urls_normalizes_trailing_punctuation():
    # The model emits a trailing period; the allowed form has none — still a match.
    text = "Read https://allowed.com/page."
    out, removed = filter_untrusted_urls(text, {"https://allowed.com/page"})
    assert removed == 0
    assert "source omitted" not in out


@pytest.mark.parametrize("text", [
    "Open `https://allowed.com/page` now",
    "Open **https://allowed.com/page** now",
    "Open **https://allowed.com/page**.",
    "Open _https://allowed.com/page_ now",
    "Open <https://allowed.com/page> now",
    'Open "https://allowed.com/page" now',
    "Open 'https://allowed.com/page' now",
    "Öffne „https://allowed.com/page“ jetzt",
    "| Site | https://allowed.com/page|",
    "[https://allowed.com/page](https://allowed.com/page)",
    "Open https://allowed.com/page/ now",
])
def test_filter_untrusted_urls_keeps_allowed_url_in_markdown(text):
    assert filter_untrusted_urls(text, {"https://allowed.com/page"}) == (text, 0)


def test_filter_untrusted_urls_replaces_only_the_url():
    text = "See **https://evil.com/x**, `https://evil.com/y` and [this](https://evil.com/z)."
    out, removed = filter_untrusted_urls(text, {"https://allowed.com"})
    assert out == "See **source omitted**, `source omitted` and [this](source omitted)."
    assert removed == 3


def test_filter_untrusted_urls_leaves_allowed_url_with_untrusted_prefix():
    text = "Not https://site.com but https://site.com/allowed"
    out, removed = filter_untrusted_urls(text, {"https://site.com/allowed"})
    assert out == "Not source omitted but https://site.com/allowed"
    assert removed == 1


def test_extract_urls_from_tool_output():
    wiki = "https://de.wikipedia.org/wiki/Bundeskanzler_(Deutschland)"
    text = f'{{"url": "{wiki}", "snippet": "more (https://a.com/b), https://c.com/d.\\nNext"}}'
    assert extract_urls(text) == [wiki, "https://a.com/b", "https://c.com/d"]
    assert extract_urls("[{'url': 'https://a.com/b'}, {'url': 'https://c.com'}]") == [
        "https://a.com/b", "https://c.com",
    ]
    assert extract_urls("") == []


def test_filter_untrusted_urls_no_urls():
    out, removed = filter_untrusted_urls("no links here", set())
    assert out == "no links here"
    assert removed == 0


def test_strip_reasoning_blocks_removes_all_tag_variants():
    raw = "<think>plan</think>Answer <THINKING>x</THINKING>more<reflection>y</reflection>."
    assert strip_reasoning_blocks(raw) == "Answer more."


def test_strip_reasoning_blocks_truncated_block_runs_to_end():
    assert strip_reasoning_blocks("Partial answer <think>never closed") == "Partial answer"
    assert strip_reasoning_blocks("<think>only reasoning") == ""


def test_strip_reasoning_blocks_noop_on_clean_text():
    assert strip_reasoning_blocks("a <b>bold</b> answer") == "a <b>bold</b> answer"
    assert strip_reasoning_blocks("") == ""
    assert strip_reasoning_blocks(None) is None
