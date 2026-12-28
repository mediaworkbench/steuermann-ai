"""Unit tests for the declarative intent-boost helpers extracted from node_prefilter_tools (W3.4)."""

import pytest

from universal_agentic_framework.orchestration.helpers.intent_detection import detect_tool_routing_intents
from universal_agentic_framework.orchestration.helpers.tool_scoring import (
    intent_boost_applies,
    apply_intent_override_floor,
    intent_override_signalled,
)


def _intents(**overrides):
    """A zeroed intents dict with only the given keys turned on."""
    base = {
        "mentions_datetime": False, "mentions_calculation": False, "url_in_query": None,
        "mentions_web_search": False, "image_in_query": False,
        "mentions_ocr": False, "mentions_document": False, "mentions_chart": False,
        "mentions_image_metadata": False, "mentions_barcode": False, "mentions_map": False,
        "mentions_weather": False, "mentions_csv_analysis": False,
    }
    base.update(overrides)
    return base


def _applies(tool, intents, *, img=False, csv=False):
    return intent_boost_applies(tool, intents, image_attachment_present=img, csv_workspace_doc_present=csv)


# ── intent_boost_applies ──────────────────────────────────────────────

def test_simple_intent_match():
    assert _applies("datetime_tool", _intents(mentions_datetime=True))
    assert not _applies("datetime_tool", _intents(mentions_datetime=False))
    assert _applies("calculator_tool", _intents(mentions_calculation=True))
    assert _applies("web_search_mcp", _intents(mentions_web_search=True))
    assert _applies("extract_webpage_mcp", _intents(url_in_query="https://x.com"))


def test_vision_tool_requires_image_and_keyword():
    # ocr_tool needs an image (url or attachment) AND the OCR keyword.
    assert not _applies("ocr_tool", _intents(mentions_ocr=True))  # no image
    assert not _applies("ocr_tool", _intents(image_in_query=True))  # no keyword
    assert _applies("ocr_tool", _intents(image_in_query=True, mentions_ocr=True))
    assert _applies("ocr_tool", _intents(mentions_ocr=True), img=True)  # attachment satisfies image


def test_analyze_image_matches_on_attachment_alone():
    assert _applies("analyze_image_tool", _intents(), img=True)
    assert _applies("analyze_image_tool", _intents(image_in_query=True))
    assert not _applies("analyze_image_tool", _intents())


def test_csv_requires_intent_and_doc_present():
    assert not _applies("csv_analyze_tool", _intents(mentions_csv_analysis=True))  # no doc
    assert not _applies("csv_analyze_tool", _intents(), csv=True)  # no intent
    assert _applies("csv_analyze_tool", _intents(mentions_csv_analysis=True), csv=True)


def test_weather_intent_match():
    assert _applies("weather_tool", _intents(mentions_weather=True))
    assert not _applies("weather_tool", _intents(mentions_weather=False))


def _asks_time(message):
    return detect_tool_routing_intents(message)["asks_current_time"]


@pytest.mark.parametrize("message", [
    "What time is it?", "what's the time", "What’s the time in Tokyo?", "Tell me the current time please",
    "What time is 3pm Berlin in New York?", "Wie spät ist es?", "Wie spät ist es in Tokio?",
    "Wieviel Uhr ist es?", "Wie viel Uhr haben wir?", "Wie ist die aktuelle Uhrzeit?", "Quelle heure est-il ?",
])
def test_time_questions_always_get_the_clock(message):
    assert _asks_time(message)
    intents = _intents(asks_current_time=True)
    assert intent_override_signalled("datetime_tool", intents)


@pytest.mark.parametrize("message", [
    "What is the time complexity of quicksort?", "What time does the store open?",
    "Zu welcher Uhrzeit beginnt das Konzert?", "Wie spät kann ich noch anrufen?", "Was ist heute für ein Tag?",
])
def test_other_questions_do_not_ask_for_the_clock(message):
    assert not _asks_time(message)


def test_unknown_tool_never_boosts():
    assert not _applies("some_random_tool", _intents(mentions_datetime=True))


# ── apply_intent_override_floor ───────────────────────────────────────

def test_override_floor_lifts_low_score():
    sim, applied = apply_intent_override_floor(
        "web_search_mcp", 0.30, _intents(mentions_web_search=True),
        similarity_threshold=0.55, min_top_score=0.7,
    )
    assert applied is True
    assert sim == 0.71  # max(0.55, 0.7) + 0.01


def test_override_floor_noop_when_already_high():
    sim, applied = apply_intent_override_floor(
        "web_search_mcp", 0.95, _intents(mentions_web_search=True),
        similarity_threshold=0.55, min_top_score=0.7,
    )
    assert applied is False
    assert sim == 0.95


def test_override_floor_requires_intent():
    sim, applied = apply_intent_override_floor(
        "web_search_mcp", 0.30, _intents(mentions_web_search=False),
        similarity_threshold=0.55, min_top_score=0.7,
    )
    assert applied is False
    assert sim == 0.30


def test_override_floor_only_for_eligible_tools():
    sim, applied = apply_intent_override_floor(
        "datetime_tool", 0.30, _intents(mentions_datetime=True),
        similarity_threshold=0.55, min_top_score=0.7,
    )
    assert applied is False
    assert sim == 0.30

    sim_map, applied_map = apply_intent_override_floor(
        "map_tool", 0.10, _intents(mentions_map=True),
        similarity_threshold=0.55, min_top_score=0.7,
    )
    assert applied_map is True
    assert sim_map == 0.71

    sim_w, applied_w = apply_intent_override_floor(
        "weather_tool", 0.10, _intents(mentions_weather=True),
        similarity_threshold=0.55, min_top_score=0.7,
    )
    assert applied_w is True
    assert sim_w == 0.71


# ── intent_override_signalled ─────────────────────────────────────────

def test_override_signalled_true_when_intent_set_regardless_of_score():
    # Unlike the floor, this fires for an already-high score (the gate-protection case).
    assert intent_override_signalled("weather_tool", _intents(mentions_weather=True)) is True
    assert intent_override_signalled("map_tool", _intents(mentions_map=True)) is True
    assert intent_override_signalled("web_search_mcp", _intents(mentions_web_search=True)) is True


def test_override_signalled_false_without_intent():
    assert intent_override_signalled("weather_tool", _intents(mentions_weather=False)) is False


def test_override_signalled_false_for_non_eligible_tool():
    assert intent_override_signalled("datetime_tool", _intents(mentions_datetime=True)) is False


@pytest.mark.parametrize(
    "question",
    [
        "Wann und wo wurde das Foto aufgenommen?",
        "Welche GPS-Daten hat das Bild?",
        "Mit welcher Kamera wurde das fotografiert?",
        "When was this picture taken?",
        "Which camera was used?",
    ],
)
def test_photo_questions_ask_for_the_metadata(question):
    assert detect_tool_routing_intents(question)["mentions_image_metadata"]


def test_describing_a_photo_does_not_ask_for_the_metadata():
    for question in ("Was ist auf dem Foto zu sehen?", "Describe this image"):
        assert not detect_tool_routing_intents(question)["mentions_image_metadata"]


# ── the clock tool ────────────────────────────────────────────────────

@pytest.mark.parametrize("message,wanted", [
    ("Now make it shorter", False),
    ("I had a hard time at work today, any advice?", False),
    ("Give me ideas for a first date", False),
    ("Was kann ich heute kochen?", False),
    ("Schreib das jetzt auf Deutsch", False),
    ("How old is the universe?", False),
    ("What time is it in Tokyo?", True),
    ("Wenn es in Berlin 15 Uhr ist, wie spät ist es in New York?", True),
    ("When it's 3 pm in London, what is it in Sydney?", True),
    ("Which time zone is Lisbon in?", True),
    ("Welches Datum ist morgen?", True),
    ("What day is it today?", True),
])
def test_only_questions_about_time_boost_the_clock_tool(message, wanted):
    assert detect_tool_routing_intents(message)["mentions_datetime"] is wanted
