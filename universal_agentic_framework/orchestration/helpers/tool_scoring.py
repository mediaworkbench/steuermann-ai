"""Tool scoring and semantic selection helpers."""

from typing import Any, Callable, Dict, Tuple

import numpy as np

# Cache of tool-description embeddings, keyed on (embedding model, tool name, desc hash).
# Cleared by tests via the imported symbol; populated lazily on first scoring pass.
_tool_embedding_cache: Dict[str, Any] = {}


def score_tool_similarity(
    *,
    embedding_model_name: str,
    tool_name: str,
    tool_desc: str,
    embedding_provider: Any,
    query_embedding: Any,
) -> float:
    """Cosine similarity between the query embedding and a tool's description embedding.

    The tool-description embedding is cached per (embedding model, tool name, desc hash),
    so it is encoded once per tool rather than on every prefilter pass. Intent boosting is
    applied by the caller (node_prefilter_tools), not here.
    """
    cache_key = f"{embedding_model_name}:{tool_name}:{hash(tool_desc)}"
    if cache_key not in _tool_embedding_cache:
        _tool_embedding_cache[cache_key] = embedding_provider.encode(tool_desc)
    tool_embedding = _tool_embedding_cache[cache_key]
    return float(
        np.dot(query_embedding, tool_embedding)
        / (np.linalg.norm(query_embedding) * np.linalg.norm(tool_embedding))
    )


# Declarative intent-boost rules (mirrors the table in CLAUDE.md). Each predicate receives
# (intents, image_attachment_present, csv_workspace_doc_present) and returns True when the
# tool matches a detected intent and should get the prefilter score boost. Each tool name has
# exactly one rule, so the original if/elif "first match" semantics are preserved by lookup.
_IntentPredicate = Callable[[Dict[str, Any], bool, bool], Any]
_INTENT_BOOST_RULES: Dict[str, _IntentPredicate] = {
    "datetime_tool": lambda i, img, csv: i.get("mentions_datetime"),
    "calculator_tool": lambda i, img, csv: i.get("mentions_calculation"),
    "extract_webpage_mcp": lambda i, img, csv: i.get("url_in_query"),
    "web_search_mcp": lambda i, img, csv: i.get("mentions_web_search"),
    "analyze_image_tool": lambda i, img, csv: i.get("image_in_query") or img,
    "ocr_tool": lambda i, img, csv: (i.get("image_in_query") or img) and i.get("mentions_ocr"),
    "analyze_document_tool": lambda i, img, csv: (i.get("image_in_query") or img) and i.get("mentions_document"),
    "analyze_chart_tool": lambda i, img, csv: (i.get("image_in_query") or img) and i.get("mentions_chart"),
    "image_metadata_tool": lambda i, img, csv: (i.get("image_in_query") or img) and i.get("mentions_image_metadata"),
    "read_barcodes_tool": lambda i, img, csv: (i.get("image_in_query") or img) and i.get("mentions_barcode"),
    "map_tool": lambda i, img, csv: i.get("mentions_map"),
    "weather_tool": lambda i, img, csv: i.get("mentions_weather"),
    "csv_analyze_tool": lambda i, img, csv: i.get("mentions_csv_analysis") and csv,
}

# Tools that get a hard floor (not just a +boost) when their intent is explicitly signalled,
# so they survive both threshold gates and Layer 2 can make the final call.
_INTENT_OVERRIDE_FLOOR: Dict[str, str] = {
    "web_search_mcp": "mentions_web_search",
    "map_tool": "mentions_map",
    "weather_tool": "mentions_weather",
    "datetime_tool": "asks_current_time",
    "calculator_tool": "converts_units",
    # Set by node_prefilter_tools. Without these tools the model makes the page up, and guesses
    # from the visible part of a data file. No word list covers "who bought the most?", so the
    # file alone is enough; the model declines when it doesn't need the tool.
    "extract_webpage_mcp": "webpage_in_query",
    "csv_analyze_tool": "data_file_present",
}


def intent_boost_applies(
    tool_name: str,
    intents: Dict[str, Any],
    *,
    image_attachment_present: bool,
    csv_workspace_doc_present: bool,
) -> bool:
    """Return True if ``tool_name`` matches a detected intent and should get the score boost."""
    rule = _INTENT_BOOST_RULES.get(tool_name)
    if rule is None:
        return False
    return bool(rule(intents, image_attachment_present, csv_workspace_doc_present))


_IMAGE_TOOLS = frozenset({
    "analyze_image_tool", "ocr_tool", "analyze_document_tool", "analyze_chart_tool",
    "image_metadata_tool", "read_barcodes_tool",
})


def image_tool_requested(tool_name: str, intents: Dict[str, Any], *, image_present: bool) -> bool:
    """True for an image tool that fits a turn with an image (attached, or linked in the message).

    The image tools' scores lie close together ("read the text in this image" fits both
    ``ocr_tool`` and ``analyze_image_tool``), so the spread gate would drop them all, and a
    model without a tool can't see the image and makes its content up.
    """
    return tool_name in _IMAGE_TOOLS and intent_boost_applies(
        tool_name, intents, image_attachment_present=image_present, csv_workspace_doc_present=False
    )


def intent_override_signalled(tool_name: str, intents: Dict[str, Any]) -> bool:
    """Return True if ``tool_name`` is floor-eligible and its override intent is set.

    Unlike :func:`apply_intent_override_floor` (which reports whether the floor actually
    *lifted* a low score), this reports only that the explicit intent fired — so the caller
    can protect an already-high-scoring tool from the threshold/spread gates and let Layer 2
    make the final call.
    """
    intent_key = _INTENT_OVERRIDE_FLOOR.get(tool_name)
    return bool(intent_key and intents.get(intent_key))


def apply_intent_override_floor(
    tool_name: str,
    similarity: float,
    intents: Dict[str, Any],
    *,
    similarity_threshold: float,
    min_top_score: float,
) -> Tuple[float, bool]:
    """Raise ``similarity`` to a forced floor for floor-eligible tools whose intent is signalled.

    Returns ``(similarity, applied)`` — ``applied`` is True only when the floor actually lifted
    the score (so the caller can log it).
    """
    intent_key = _INTENT_OVERRIDE_FLOOR.get(tool_name)
    if not intent_key or not intents.get(intent_key):
        return similarity, False
    forced_floor = max(similarity_threshold, min_top_score) + 0.01
    if similarity < forced_floor:
        return forced_floor, True
    return similarity, False
