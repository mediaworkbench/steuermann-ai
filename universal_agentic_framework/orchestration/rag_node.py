"""LangGraph node for RAG knowledge retrieval.

Extracts node_retrieve_knowledge from graph_builder.py following the same
pattern as performance_nodes.py.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Optional, Sequence

import httpx

from universal_agentic_framework.config import load_core_config, load_features_config
from universal_agentic_framework.monitoring.logging import get_logger
from universal_agentic_framework.monitoring.metrics import track_node_execution
from universal_agentic_framework.orchestration.helpers.embedding_provider import get_routing_embedding_provider
from universal_agentic_framework.orchestration.helpers.text_processing import latest_user_message
from universal_agentic_framework.orchestration.helpers.rag_retrieval import (
    extract_rag_keyword,
    filter_and_deduplicate,
    resolve_rag_config,
    search_qdrant,
)
from universal_agentic_framework.orchestration.respond.text_cleanup import strip_reasoning_blocks

if TYPE_CHECKING:
    from universal_agentic_framework.orchestration.graph_builder import GraphState

logger = get_logger(__name__)

# Leaves room for models that think even when asked not to: a tight cap is spent on
# reasoning and returns empty content.
_REWRITE_MAX_TOKENS = 1024
_REWRITE_TIMEOUT = httpx.Timeout(15.0, connect=3.0)


# Earlier questions that show what a follow-up ("and how is it dosed?") refers to.
_REWRITE_PREVIOUS_QUESTIONS = 3
_REWRITE_PREVIOUS_MAX_CHARS = 300
_LIST_MARKER_RE = re.compile(r"^(?:[-*•]|\d{1,2}[.)])\s+")


def _previous_questions(messages: Optional[list]) -> list[str]:
    """The user's last few questions before the current one, oldest first."""
    questions = [
        str(m.get("content") or "").strip()[:_REWRITE_PREVIOUS_MAX_CHARS]
        for m in messages or []
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    return [q for q in questions[:-1] if q][-_REWRITE_PREVIOUS_QUESTIONS:]


def _rewrite_query_for_rag(
    user_message: str, config, lang: str, num_variants: int = 1, previous_questions: Sequence[str] = ()
) -> list[str]:
    """Rewrite/expand user query for better semantic retrieval via auxiliary model. Fails open."""
    try:
        provider = config.llm.get_role_provider("auxiliary")
        api_base = str(provider.api_base or "").rstrip("/")
        model_name = config.llm.get_role_model_name("auxiliary", lang)
        task = (
            "Rewrite the question as one search query"
            if num_variants <= 1
            else f"Write exactly {num_variants} differently worded search queries for the question"
        )
        prompt = (
            f"{task}, to find the passages that answer it in a document collection. "
            "Expand abbreviations, keep it concise. "
        )
        if previous_questions:
            prompt += (
                "The question may be a follow-up: replace words like 'it', 'they', 'es', 'sie' or 'das' "
                "with the topic they refer to in the earlier questions. If the question names its own topic, "
                "ignore the earlier questions. "
            )
        prompt += "Output ONLY the search text, one query per line, no numbering or extra text.\n\n"
        if previous_questions:
            prompt += "Earlier questions:\n" + "\n".join(f"- {q}" for q in previous_questions) + "\n\n"
        # Last, because small models otherwise translate into the language of these instructions,
        # and a translated query scores worse against documents in the user's language.
        prompt += f"Question: {user_message}\n\nSearch text, in the same language as the question above:"
        url = f"{api_base}/chat/completions"
        headers = {"Authorization": f"Bearer {provider.api_key or 'no-key'}"}
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": _REWRITE_MAX_TOKENS,
        }
        with httpx.Client(timeout=_REWRITE_TIMEOUT) as client:
            # This call blocks the chat turn, so ask reasoning models to skip thinking.
            resp = client.post(url, headers=headers, json={**payload, "reasoning_effort": "none"})
            if resp.status_code in (400, 422):  # provider/model rejects the parameter
                resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
        content = strip_reasoning_blocks(choice["message"].get("content") or "").strip()
        if not content:
            logger.warning(
                "RAG: query rewrite returned no text, using original query",
                model=model_name,
                finish_reason=choice.get("finish_reason"),
            )
            return [user_message]
        variants = [_LIST_MARKER_RE.sub("", line.strip()) for line in content.splitlines() if line.strip()]
        return variants[:max(num_variants, 1)]
    except Exception as exc:
        logger.warning("RAG: query rewrite failed, using original query", error=str(exc) or type(exc).__name__)
        return [user_message]


def node_retrieve_knowledge(state: GraphState) -> GraphState:
    """Retrieve relevant documents from the knowledge base (RAG)."""
    config = load_core_config()
    profile_name = getattr(config.profile, "name", "default-profile")
    rag_config = getattr(config, "rag", None)
    features_config = load_features_config()

    user_msg = latest_user_message(state.get("messages", []))

    logger.info("RAG node started", profile_name=profile_name, has_query=bool(user_msg))

    # --- Skip conditions (priority order) ---
    if not user_msg:
        logger.info("No query for knowledge retrieval", profile_name=profile_name)
        state["knowledge_context"] = []
        return state

    if not getattr(features_config, "rag_retrieval", True):
        logger.info("RAG disabled via features flag", profile_name=profile_name)
        state["knowledge_context"] = []
        return state

    if rag_config is not None and not rag_config.enabled:
        logger.info("RAG disabled via config", profile_name=profile_name)
        state["knowledge_context"] = []
        return state

    # Per-session user toggle: checked before intent skip so explicit user override takes priority
    user_settings = state.get("user_settings", {})
    user_rag_config = user_settings.get("rag_config", {})
    if user_rag_config and not user_rag_config.get("enabled", True):
        logger.info("RAG disabled by user setting", profile_name=profile_name)
        state["knowledge_context"] = []
        return state

    # Intent-based short-circuit: skip Qdrant entirely for trivial queries
    intents = state.get("prefilter_intents") or {}
    if intents.get("skip_rag"):
        logger.info("RAG skipped (trivial intent)", profile_name=profile_name)
        state["knowledge_context"] = []
        return state

    # All skip paths passed — Qdrant will be queried this turn
    state["rag_attempted"] = True

    _qr_cfg = getattr(rag_config, "query_rewriting", None)
    queries = [user_msg]  # default: single original query
    if _qr_cfg is not None and _qr_cfg.enabled:
        lang = state.get("language") or getattr(config.profile, "language", "en")
        num_variants = getattr(_qr_cfg, "num_variants", 1)
        rewritten = _rewrite_query_for_rag(
            user_msg, config, lang, num_variants, _previous_questions(state.get("messages"))
        )
        # The original question always searches too, so a poor rewrite can only add results.
        queries = list(dict.fromkeys([user_msg, *rewritten]))
        logger.info("RAG: query rewritten for retrieval", queries=len(queries))

    logger.info("Retrieving knowledge", profile_name=profile_name, num_queries=len(queries))

    with track_node_execution(profile_name, "retrieve_knowledge"):
        try:
            # Reuse the module-level cached provider (same instance as node_prefilter_tools).
            embedder, _ = get_routing_embedding_provider(config)

            # Embed query variants. Single variant reuses the prefilter cache when available.
            if len(queries) == 1:
                single_embedding = state.get("query_embedding") or embedder.encode(queries[0])
                logger.info("RAG: Got embedding", embedding_size=len(single_embedding), from_cache=bool(state.get("query_embedding")))
                query_embeddings = [single_embedding]
            else:
                # Batch encode all variants; encoder accepts list[str] → list[list[float]]
                query_embeddings = embedder.encode(queries)
                logger.info("RAG: Got batch embeddings", num_embeddings=len(query_embeddings))

            # Resolve effective config: system baseline, then user overrides on top
            cfg = resolve_rag_config(user_rag_config, rag_config)
            if cfg["collection_name"] is None:
                logger.warning(
                    "RAG: collection_name not set in config, falling back to 'framework'",
                    profile_name=profile_name,
                )
                cfg["collection_name"] = "framework"

            qdrant_url = f"http://{config.memory.vector_store.host}:{config.memory.vector_store.port}"

            threshold = cfg.get("pill_score_threshold") or 0.72

            # Thin local adapter — captures qdrant_url and cfg so call sites stay concise.
            # The actual search logic lives in the module-level search_qdrant helper.
            def _search(vector: list[float], label: str) -> list[dict]:
                return search_qdrant(
                    qdrant_url, cfg["collection_name"], vector,
                    cfg["top_k"], cfg["with_payload"], cfg["with_vector"],
                    threshold, cfg["timeout_seconds"], label,
                )

            # Union results from all query variants
            raw_results: list[dict] = []
            for i, embedding in enumerate(query_embeddings):
                label = f"variant_{i}" if len(query_embeddings) > 1 else "full_query"
                raw_results.extend(_search(embedding, label))

            # Dual-query: focused keyword search merged with variant results. Keyed on the first
            # rewrite when there is one, because it names the topic of a follow-up question.
            keyword_query = queries[1] if len(queries) > 1 else queries[0]
            keyword = extract_rag_keyword(keyword_query)
            if keyword and keyword != keyword_query.lower():
                kw_results = _search(embedder.encode(keyword), "keyword")
                if kw_results:
                    raw_results = raw_results + kw_results

            knowledge_docs = filter_and_deduplicate(raw_results, threshold, cfg["top_k"])

            state["knowledge_context"] = knowledge_docs
            state["rag_doc_count"] = len(knowledge_docs)
            logger.info(
                "Knowledge retrieved successfully",
                profile_name=profile_name,
                results_count=len(knowledge_docs),
                top_score=knowledge_docs[0]["score"] if knowledge_docs else 0.0,
            )

        except httpx.TimeoutException as e:
            logger.error("RAG: Qdrant request timed out", error=str(e), profile_name=profile_name)
            state["knowledge_context"] = []
            state["rag_doc_count"] = 0
        except httpx.HTTPStatusError as e:
            logger.error(
                "RAG: Qdrant returned HTTP error",
                status=e.response.status_code,
                profile_name=profile_name,
            )
            state["knowledge_context"] = []
            state["rag_doc_count"] = 0
        except httpx.TransportError as e:
            logger.error("RAG: Qdrant is unreachable", error=str(e), profile_name=profile_name)
            state["knowledge_context"] = []
            state["rag_doc_count"] = 0
        # EmbeddingProviderUnavailableError and other non-Qdrant exceptions propagate
        # so that provider outages surface as hard errors rather than silent empty context.

    return state
