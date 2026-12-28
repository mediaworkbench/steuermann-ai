"""Unit tests for the post-generation guardrail helpers extracted from the respond node (W3.3)."""

from types import SimpleNamespace

import pytest

from universal_agentic_framework.orchestration.respond.guardrails import (
    retry_synthesis_if_empty,
    retry_on_attachment_refusal,
    retry_on_web_extract_contradiction,
    format_tool_based_fallback,
)


class _Model:
    def __init__(self, output="recovered answer"):
        self.output = output
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        self.messages = messages
        return SimpleNamespace(content=self.output)


# ── synthesis retry ───────────────────────────────────────────────────

def test_synthesis_retry_skipped_when_response_present():
    model = _Model()
    out = retry_synthesis_if_empty(
        "already have an answer", model=model, lang="en", user_msg="q",
        knowledge_context=[], context_text="", tool_results={}, collected_sources=[],
    )
    assert out == "already have an answer"
    assert model.calls == 0


def test_synthesis_retry_runs_when_empty():
    model = _Model("synthesized from tools")
    out = retry_synthesis_if_empty(
        "", model=model, lang="en", user_msg="what is X?",
        knowledge_context=[], context_text="", tool_results={"web_search_mcp": "{...}"},
        collected_sources=[{"label": "src", "url": "https://e.com", "index": 1}],
    )
    assert out == "synthesized from tools"
    assert model.calls == 1


def test_synthesis_retry_returns_empty_on_model_failure():
    class _Boom:
        def invoke(self, messages):
            raise RuntimeError("down")

    out = retry_synthesis_if_empty(
        "", model=_Boom(), lang="en", user_msg="q",
        knowledge_context=[], context_text="", tool_results={}, collected_sources=[],
    )
    assert out == ""


# ── attachment-refusal retry ──────────────────────────────────────────

def test_attachment_refusal_retry_fires_on_refusal():
    from langchain_core.messages import HumanMessage, SystemMessage

    model = _Model("Based on the attachment, the answer is 42.")
    state = {"attachment_context": [{"text": "doc"}], "profile_name": "p"}
    payload = [SystemMessage(content="SYS"), HumanMessage(content="[Attachment: a.md]\ndoc"), HumanMessage(content="q")]
    out = retry_on_attachment_refusal(
        "I cannot access the attached document.", model=model, state=state,
        system_prompt="SYS", payload=payload,
    )
    assert out == "Based on the attachment, the answer is 42."
    assert model.calls == 1
    # Only the system message is swapped — the file turn carrying the content is resent.
    assert "ATTACHMENT HANDLING" in model.messages[0].content
    assert model.messages[1:] == payload[1:]


def test_attachment_refusal_retry_skipped_without_refusal():
    model = _Model()
    state = {"attachment_context": [{"text": "doc"}], "profile_name": "p"}
    out = retry_on_attachment_refusal(
        "Here is the summary of your file.", model=model, state=state,
        system_prompt="SYS", payload=[],
    )
    assert out == "Here is the summary of your file."
    assert model.calls == 0


def test_attachment_refusal_retry_skipped_when_pointing_at_excerpt_gap():
    model = _Model()
    state = {
        "workspace_document_context": [{"text": "doc", "excerpt": "items 30–600 of 676 omitted"}],
        "profile_name": "p",
    }
    out = retry_on_attachment_refusal(
        "March is not available in the document — it falls in the omitted part of the excerpt.",
        model=model, state=state, system_prompt="SYS", payload=[],
    )
    assert out.startswith("March is not available")
    assert model.calls == 0


def test_attachment_refusal_retry_skipped_without_attachments():
    model = _Model()
    out = retry_on_attachment_refusal(
        "I cannot access the attached document.", model=model,
        state={"attachment_context": []}, system_prompt="SYS", payload=[],
    )
    assert model.calls == 0


# ── web-extract contradiction retry ───────────────────────────────────

def test_web_extract_retry_fires_on_contradiction():
    model = _Model("The page says hello.")
    out = retry_on_web_extract_contradiction(
        "I am unable to access the website.", model=model,
        tool_results={"extract_webpage_mcp": "Extracted page body"}, user_msg="q",
    )
    assert out == "The page says hello."
    assert model.calls == 1


def test_web_extract_retry_skipped_when_extract_failed():
    model = _Model()
    out = retry_on_web_extract_contradiction(
        "I am unable to access the website.", model=model,
        tool_results={"extract_webpage_mcp": "Error: timeout"}, user_msg="q",
    )
    assert model.calls == 0


# ── tool-based final fallback ─────────────────────────────────────────

def test_fallback_noop_when_response_present():
    assert format_tool_based_fallback("answer", tool_results={}, lang="en") == "answer"


def test_fallback_formats_web_search_results():
    raw = "{'results': [{'title': 'T1', 'url': 'https://a.com', 'snippet': 'snip'}]}"
    out = format_tool_based_fallback("", tool_results={"web_search_mcp": raw}, lang="en")
    assert "T1" in out and "https://a.com" in out
    # Parseable web results are a complete answer — returned with their own intro and NOT
    # double-wrapped in the generic "Here is the result from the executed tools:" prefix.
    assert out.startswith("Here are the most relevant web results I found:")
    assert "Here is the result from the executed tools:" not in out


def test_fallback_wraps_unparseable_web_search_with_prefix():
    # An unparseable web-search payload is raw output, so it DOES get the generic prefix.
    out = format_tool_based_fallback("", tool_results={"web_search_mcp": "not-a-dict"}, lang="en")
    assert out.startswith("Here is the result from the executed tools:")
    assert "not-a-dict" in out


def test_fallback_uses_utility_tool_result():
    out = format_tool_based_fallback("", tool_results={"calculator_tool": "42"}, lang="en")
    assert "42" in out
    assert out.startswith("Here is the result from the executed tools")


def test_fallback_polite_message_when_nothing_usable():
    out = format_tool_based_fallback("", tool_results={}, lang="en")
    assert "rephrase" in out.lower()
    out_de = format_tool_based_fallback("", tool_results={}, lang="de")
    assert "neu" in out_de.lower()


def test_synthesis_retry_without_any_results_forbids_guessing():
    """A leaked call to a tool that never ran leaves nothing to synthesize from."""
    model = _Model()
    retry_synthesis_if_empty(
        "", model=model, lang="en", user_msg="Read the text in this image",
        knowledge_context=[], context_text="", tool_results={}, collected_sources=[],
    )
    prompt = model.messages[0].content
    assert "never guess" in prompt
    assert "Synthesize" not in prompt


def test_attachment_refusal_is_accepted_when_only_images_are_attached():
    model = _Model()
    text = "I cannot see the attachment."
    state = {"attachment_context": [{"original_name": "i.png", "mime_type": "image/png"}]}
    assert retry_on_attachment_refusal(text, model=model, state=state, system_prompt="s", payload=[None]) == text
    assert model.calls == 0


def _attachment_retries(answer: str) -> int:
    model = _Model()
    state = {"attachment_context": [{"text": "doc"}], "profile_name": "p"}
    retry_on_attachment_refusal(answer, model=model, state=state, system_prompt="s", payload=[None])
    return model.calls


@pytest.mark.parametrize("answer", [
    "Based on the document you provided, revenue rose by 12 %.",
    "According to the document, 40 rooms are available in the hotel.",
    "Here is a summary of the attachment provided.",
    "The document lists the lost items that were found.",
    "I don't see any mention of penalties in the document.",
    "The document says that rooms are not available in May.",
    "Users cannot access the file without a password.",
    "Laut dem Dokument sind 40 Zimmer nicht verfügbar.",
    "Ich kann im Dokument keinen Hinweis auf eine Strafe finden.",
    "Mitarbeiter haben keinen Zugriff auf die Datei.",
])
def test_normal_answers_about_a_file_are_not_generated_twice(answer):
    assert _attachment_retries(answer) == 0


@pytest.mark.parametrize("answer", [
    "I can't see the attached document.",
    "I’m sorry, but I can’t open report.pdf.",
    "I don't have access to the file.",
    "I don't see any attachment.",
    "The document is not available.",
    "I cannot tell you the revenue because no document has been provided.",
    "The attachment is not accessible for content extraction.",
    "Ich kann das Dokument leider nicht öffnen.",
    "Leider kann ich nicht auf die Datei zugreifen.",
    "Ich habe keinen Zugriff auf die Datei.",
    "Ich sehe keinen Anhang.",
    "Es wurde kein Dokument bereitgestellt.",
    "Die Datei liegt mir nicht vor.",
    'Die Datei "bericht.pdf" ist leider nicht lesbar.',
])
def test_refusals_to_read_a_file_are_retried(answer):
    assert _attachment_retries(answer) == 1


@pytest.mark.parametrize("answer,retries", [
    ("The article says users were unable to access their accounts.", 0),
    ("Customers cannot reach support by phone.", 0),
    ("Laut Artikel konnten Kunden ihre Konten nicht erreichen.", 0),
    ("I'm sorry, I couldn't load the page.", 1),
    ("Ich kann nicht auf die Webseite zugreifen.", 1),
    ("Leider kann ich die Seite nicht abrufen.", 1),
])
def test_web_page_retry_only_for_the_models_own_refusal(answer, retries):
    model = _Model()
    retry_on_web_extract_contradiction(
        answer, model=model, tool_results={"extract_webpage_mcp": "page body"}, user_msg="q",
    )
    assert model.calls == retries
