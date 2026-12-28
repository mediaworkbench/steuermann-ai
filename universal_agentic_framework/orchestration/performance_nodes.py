"""Conversation compression: keeps long chats within the model's context window."""

from typing import Optional, Any

from universal_agentic_framework.memory.summarization import ConversationSummarizer
from universal_agentic_framework.monitoring.logging import get_logger

logger = get_logger(__name__)


_summarizer: Optional[ConversationSummarizer] = None


def initialize_summarizer(llm_factory=None) -> None:
    """Set the LLM factory the summarizer uses."""
    global _summarizer
    _summarizer = ConversationSummarizer(llm_factory)


def get_summarizer() -> ConversationSummarizer:
    """Get the summarizer; without ``initialize_summarizer`` it can't generate summaries."""
    if _summarizer is None:
        initialize_summarizer()
    return _summarizer


# Number of most-recent messages compress_conversation() preserves verbatim. Kept in
# sync with ConversationSummarizer.compress_conversation(keep_recent_count=...).
_KEEP_RECENT_COUNT = 5


# Used when neither the profile nor a capability probe knows the chat model's window.
DEFAULT_CONTEXT_WINDOW = 32768


def resolve_context_window_info(state: dict, config: Any = None) -> tuple[int, bool]:
    """Resolve the chat model's real context window → ``(tokens, known)``.

    Precedence (highest first):
      1. Profile override ``llm.roles.chat.context_window_tokens``.
      2. Capability-probe snapshot forwarded into graph state, matched to the model
         that produced the last response (``state["model_used"]``).
      3. ``DEFAULT_CONTEXT_WINDOW`` fallback — ``known`` is False, so callers that
         would overflow a smaller real window (the document budget) can stay cautious.

    Never uses ``max_tokens`` — that is the output cap, not the context window.
    ``config`` is an already-loaded core config; loaded lazily when omitted.
    """
    try:
        if config is None:
            from universal_agentic_framework.config import load_core_config as _load_cfg
            config = _load_cfg()
        config_ctx = getattr(config.llm.roles.chat, "context_window_tokens", None)
        if config_ctx:
            return int(config_ctx), True
    except Exception:
        pass

    # Probe snapshot: the adapter forwards context_window_tokens (top-level on the
    # graph-state row; DB rows nest it under metadata). Prefer the row matching the
    # model that actually answered; otherwise take any probed window.
    model_used = str(state.get("model_used") or "")
    fallback_probe_ctx: Optional[int] = None
    for row in state.get("llm_capability_probes") or []:
        try:
            ctx = row.get("context_window_tokens") or (row.get("metadata") or {}).get(
                "context_window_tokens"
            )
            if not ctx:
                continue
            ctx = int(ctx)
        except Exception:
            continue
        if model_used and str(row.get("model_name") or "") == model_used:
            return ctx, True
        if fallback_probe_ctx is None:
            fallback_probe_ctx = ctx
    if fallback_probe_ctx is not None:
        return fallback_probe_ctx, True

    return DEFAULT_CONTEXT_WINDOW, False


def _resolve_context_window(state: dict, config: Any = None) -> int:
    """Context window for the compression threshold (see ``resolve_context_window_info``)."""
    return resolve_context_window_info(state, config)[0]


async def compress_state(state: dict, force: bool = False) -> dict:
    """Core compression logic shared by the auto-compression graph node and the manual
    /compact endpoint.

    Args:
        state: Graph state dict containing at least ``messages`` and ``user_id``.
        force: When True, skip the token-fill threshold check and always attempt
            compression (still a no-op when there are too few messages to compress).

    Returns:
        Updated state. ``state["last_compression_status"]`` is set to one of
        ``"ok"`` (history compressed), ``"skipped"`` (nothing to compress), or
        ``"error"`` (summary generation failed — history left untouched).
    """
    state["last_compression_status"] = "skipped"

    try:
        summarizer = get_summarizer()
        messages = state.get("messages", [])
        user_id = state.get("user_id", "unknown")

        # Compressing a conversation at or below the keep-recent window is a no-op.
        if len(messages) <= _KEEP_RECENT_COUNT:
            return state

        if not force:
            # Fire when the real prompt size crosses 75% of the context window. Prefer
            # the provider-reported prompt tokens of the last respond call (exactly what
            # the context-ring shows); fall back to a chars/4 estimate when absent.
            context_window = _resolve_context_window(state)
            compression_threshold = int(context_window * 0.75)
            fill = state.get("last_input_tokens") or 0
            if fill <= 0:
                fill = summarizer.calculate_conversation_tokens(messages)
            if fill <= compression_threshold:
                return state

        logger.info("Compressing conversation", user_id=user_id, force=force)

        compressed = await summarizer.compress_conversation(messages, user_id)

        if len(compressed) < len(messages):
            savings = summarizer.calculate_savings(len(messages), len(compressed))
            logger.info(
                "Compression savings",
                user_id=user_id,
                messages_removed=savings["messages_removed"],
                estimated_tokens_saved=savings["estimated_tokens_saved"],
            )
            state["messages"] = compressed
            state["digest_chain"] = summarizer.extract_digest_chain(compressed)
            state["tokens_used"] = summarizer.calculate_conversation_tokens(compressed)
            state["last_compression_status"] = "ok"
        else:
            # compress_conversation returns the input unchanged when summary
            # generation fails (it never truncates without a summary). Since we
            # already gated on len > keep_recent_count above, an unchanged result
            # here means the summary LLM failed — surface it as an error.
            logger.warning("Compression failed: summary generation did not produce a digest", user_id=user_id)
            state["last_compression_status"] = "error"

    except Exception as e:
        logger.warning("Compression error", error=str(e))
        state["last_compression_status"] = "error"

    return state


async def conversation_compression_node(state: dict) -> dict:
    """Node for compressing conversations to manage token usage.

    Checks if conversation has grown too large and summarizes old messages.

    State keys used:
        - messages: Conversation messages
        - user_id: User identifier
        - tokens_used: Current token count (output: updated after compression)

    Returns:
        Updated state with optionally compressed messages
    """
    return await compress_state(state, force=False)
