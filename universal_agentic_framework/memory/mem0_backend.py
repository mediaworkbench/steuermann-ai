"""Mem0 OSS adapter: long-memory backend with Qdrant persistence.

SOURCE OF TRUTH OWNERSHIP:
- Primary: Mem0 + Qdrant vector store
- Adapter cache layer removed: rating/metadata resolution now follows canonical Mem0 persistence only

METADATA CONSISTENCY MODEL (CRITICAL):
- Write path: upsert() writes metadata to Mem0 with canonical fields
- Read path: load()/get() normalize metadata from Mem0 responses
- Fallback: Rating persistence failures are logged; no adapter-side override state is retained

DIGEST CHAIN HANDLING:
- Input: update_memory_node() passes digest_chain (list of digest dicts)
- Storage: Digest metadata embedded in memory record metadata field
- Output: load() retrieves and returns with digest metadata intact
- Validation: Unit test required to verify digest persists end-to-end (checkpoint #7)

RATING SIGNAL FLOW:
- rate() writes user rating via canonical Mem0 update path + emits retrieval feedback signal
- Signal consumed by metrics.track_memory_rated_after_retrieval()
- Analytics endpoint calculates coverage: (rated / retrieved) over time window

KNOWN FOLLOW-UPS:
- Mem0 SDK signature changes can still break update persistence until runtime/library alignment is restored
- Missing PostgreSQL co_occurrence_edges table for knowledge graph persistence

See: docs/technical_architecture.md (Memory Architecture) for full context
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

import structlog

from universal_agentic_framework.embeddings import normalize_embedding_model_name
from universal_agentic_framework.llm.short_call import without_reasoning

from .backend import MemoryBackend, MemoryRecord
from .importance import MemoryImportanceScorer
from .linking import MemoryCoOccurrenceTracker


logger = structlog.get_logger(__name__)


# Mem0's own prompt also stores what the assistant said and every request ("User asked for a
# poem", yesterday's weather forecast). These rules reach the model after that prompt.
_EXTRACTION_RULES = """# RULES THAT OVERRIDE EVERYTHING ABOVE
Store only what the user reveals about themselves, their life or how they want to be answered from now on: facts, preferences, dislikes, plans, dates, people, work, health, decisions, corrections, lasting wishes ("always answer briefly") and things they ask to be remembered. One clear fact per memory.
In the user's messages "you" is the assistant: "answer me ..." is what the user wants from the assistant, not something the user will do.
Never store:
- that the user asked, requested or instructed something ("User asked for a poem", "User requested a summary")
- anything the assistant said, did, recommended or confirmed
- general knowledge, weather, search results, calculations, translations or the contents of files
If nothing is left, answer {"memory": []}. This is the normal case."""

# "User asked for the capital of Peru", but not "User asked to always be answered briefly".
_ONE_TIME_REQUEST = re.compile(
    r"(the )?user (has )?(asks|asked|is asking|requests|requested|instructs|instructed|inquires|inquired)\b",
    re.IGNORECASE,
)
_LASTING_WISH = re.compile(
    r"\b(always|never|from now on|future|remember\w*|every|all|answers|replies|responses|addressed|called)\b",
    re.IGNORECASE,
)

# "User wants to know which customer bought the most", "User wishes for a table to be sorted",
# but not "User wants to learn Spanish" or "User wants to know more about astronomy".
_WISH = r"(the )?user (wants|wanted|wishes|wished|needs|needed|would like|is interested in|is looking for|is trying)\b"
_QUESTION_AS_WISH = re.compile(
    _WISH + r" (to )?(know|knowing|see|seeing|find out|finding out|be told|determine|identify|check) "
    r"(who|whom|whose|which|what|when|where|why|how|whether|if|the (name|number|amount|total|sum|average|result|answer)s?)\b"
    r"|" + _WISH + r" [^,.;]*\bto be (sorted|filtered|listed|shown|displayed|summari[sz]ed|translated|shortened|"
    r"rewritten|corrected|calculated|converted|explained|analy[sz]ed|formatted|created|generated)\b",
    re.IGNORECASE,
)
_CALCULATION = re.compile(r"\d[^a-z]*(?!.*\buser\b)", re.IGNORECASE)  # "150 Pfund is equal to 75 kg"
_FROM_NOW_ON = re.compile(r"\b(always|never|from now on|future|remember\w*)\b", re.IGNORECASE)


def _is_about_the_user(fact: Dict[str, Any]) -> bool:
    text = str(fact.get("text") or "").strip()
    one_time = (_ONE_TIME_REQUEST.match(text) and not _LASTING_WISH.search(text)) or (
        _QUESTION_AS_WISH.match(text) and not _FROM_NOW_ON.search(text)
    ) or _CALCULATION.match(text)
    return fact.get("attributed_to") != "assistant" and not one_time


def _check_extractions(memory: Any) -> None:
    """Check the model's extraction answers before ``memory.add`` uses them.

    Mem0 raises when the model call fails, but turns an answer it can't parse (empty, cut
    off, other shape) into "no facts found", which would lose the message silently: raise
    instead. Facts about the assistant and one-time requests are left out: small models
    return them in spite of the rules.
    """
    generate = memory.llm.generate_response

    def checked(*args: Any, **kwargs: Any) -> Any:
        answer = generate(*args, **kwargs)
        if kwargs.get("response_format"):  # only the extraction asks for JSON
            from mem0.memory.utils import extract_json, remove_code_blocks

            text = remove_code_blocks(answer or "")
            try:
                parsed = json.loads(text, strict=False)
            except json.JSONDecodeError:
                parsed = json.loads(extract_json(text), strict=False)
            facts = parsed.get("memory", None if parsed else []) if isinstance(parsed, dict) else None
            readable = isinstance(facts, list) and all(isinstance(fact, dict) for fact in facts)
            if not readable or (facts and not any(fact.get("text") for fact in facts)):
                raise ValueError("unexpected shape of the extraction answer")
            kept = [fact for fact in facts if _is_about_the_user(fact)]
            if len(kept) < len(facts):
                return json.dumps({**parsed, "memory": kept}, ensure_ascii=False)
        return answer

    memory.llm.generate_response = checked


def _keep_no_messages(memory: Any) -> None:
    """Stop Mem0 from keeping texts next to the memories.

    It stores the last ten messages of a user and every change in an SQLite database, and gives
    those messages to the next extraction: deleted memories came back from there.
    """
    memory.db.get_last_messages = lambda *args, **kwargs: []
    for write in ("save_messages", "add_history", "batch_add_history"):
        setattr(memory.db, write, lambda *args, **kwargs: None)


class Mem0MemoryBackend(MemoryBackend):
    """Mem0 OSS adapter in embedded mode with Qdrant vector storage.

    This adapter preserves the repository's memory contract and metadata shape,
    while delegating storage/search operations to Mem0.
    """

    # Keep Mem0 extraction prompts bounded for local models with smaller context windows.
    _INFER_MAX_CHARS = 900
    _TRUNCATION_SUFFIX = "\n[truncated]"

    def __init__(
        self,
        *,
        host: str,
        port: int,
        collection_prefix: str,
        embedding_model: str,
        dimension: int,
        embedding_remote_endpoint: Optional[str],
        llm_model: str,
        llm_api_base: Optional[str],
        llm_temperature: float,
        llm_max_tokens: Optional[int],
        llm_api_key: Optional[str],
        llm_provider: str = "openai",
        infer_enabled: bool = True,
        search_limit: int = 10,
        custom_instructions: Optional[str] = None,
        enable_importance_scoring: bool = True,
        enable_co_occurrence_tracking: bool = True,
        co_occurrence_fanout_cap: int = 5,
        co_occurrence_prune_interval_seconds: int = 300,
        co_occurrence_related_top_k_per_memory: int = 5,
        client: Optional[Any] = None,
        embedder: Optional[Any] = None,
        embedding_api_key: Optional[str] = None,
    ) -> None:
        self.collection_name = f"{collection_prefix}_memory"
        self.search_limit = max(1, int(search_limit))
        self.infer_enabled = bool(infer_enabled)
        self._client_override = client
        self._embedder_override = embedder
        self._co_occurrence_fanout_cap = max(1, int(co_occurrence_fanout_cap))
        self._co_occurrence_prune_interval_seconds = max(1, int(co_occurrence_prune_interval_seconds))
        self._co_occurrence_related_top_k_per_memory = max(
            1,
            int(co_occurrence_related_top_k_per_memory),
        )
        self._last_co_occurrence_prune_at: Optional[datetime] = None

        self._importance_scorer = MemoryImportanceScorer() if enable_importance_scoring else None
        self._co_occurrence_tracker = (
            MemoryCoOccurrenceTracker(enable_durable_store=True)
            if enable_co_occurrence_tracking
            else None
        )

        normalized_embedding_model = normalize_embedding_model_name(embedding_model)

        self._custom_instructions = (custom_instructions or "").strip()
        config: Dict[str, Any] = {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "host": host,
                    "port": int(port),
                    "collection_name": self.collection_name,
                    "embedding_model_dims": int(dimension),
                },
            },
            "history_db_path": ":memory:",  # no file; see _keep_no_messages
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": normalized_embedding_model,
                },
            },
        }

        effective_api_key = llm_api_key or "not-needed"

        if llm_provider == "lmstudio":
            # LM Studio requires json_schema instead of json_object for response_format.
            config["llm"] = {
                "provider": "lmstudio",
                "config": {
                    "model": llm_model,
                    "temperature": float(llm_temperature),
                    "api_key": effective_api_key,
                    "lmstudio_base_url": llm_api_base or "http://localhost:1234/v1",
                    "lmstudio_response_format": {
                        "type": "json_schema",
                        "json_schema": {"type": "object", "schema": {}},
                    },
                },
            }
        else:
            config["llm"] = {
                "provider": "openai",
                "config": {
                    "model": llm_model,
                    "temperature": float(llm_temperature),
                    "api_key": effective_api_key,
                },
            }

        if llm_max_tokens is not None:
            config["llm"]["config"]["max_tokens"] = int(llm_max_tokens)

        if embedding_remote_endpoint:
            config["embedder"]["config"]["openai_base_url"] = embedding_remote_endpoint

        config["embedder"]["config"]["api_key"] = embedding_api_key or "not-needed"

        if self._client_override is not None:
            self._memory = self._client_override
        else:
            try:
                # Mem0 reports usage to its vendor by default and reads this on import.
                os.environ.setdefault("MEM0_TELEMETRY", "False")
                from mem0 import Memory

                self._memory = Memory.from_config(config)
                _check_extractions(self._memory)
                _keep_no_messages(self._memory)
                # Thinking was most of the output and kept a local model busy for seconds.
                completions = self._memory.llm.client.chat.completions
                completions.create = without_reasoning(
                    completions.create, extra_body={"reasoning_effort": "none"}
                )
            except Exception as exc:
                raise RuntimeError(f"Failed to initialize Mem0 memory backend: {exc}") from exc

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _extract_results(self, response: Any) -> List[Dict[str, Any]]:
        if isinstance(response, dict):
            raw = response.get("results")
            if isinstance(raw, list):
                return [item for item in raw if isinstance(item, dict)]
            return []
        if isinstance(response, list):
            return [item for item in response if isinstance(item, dict)]
        return []

    def _stringify_message_content(self, content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    item_text = item.get("text") or item.get("content") or item.get("value") or ""
                    if item_text:
                        parts.append(str(item_text))
                elif item is not None:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part).strip()
        if isinstance(content, dict):
            return str(content.get("text") or content.get("content") or content.get("value") or "")
        return str(content)

    def _normalize_message_payload(self, messages: Optional[List[Dict[str, Any]]], text: str) -> List[Dict[str, str]]:
        normalized: List[Dict[str, str]] = []
        for item in messages or []:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "user").strip() or "user"
            content = self._stringify_message_content(item.get("content"))
            normalized.append({"role": role, "content": content})
        if normalized:
            return normalized
        return [{"role": "user", "content": text}]

    def _truncate_for_infer(self, content: str, limit: int) -> str:
        if len(content) <= limit:
            return content
        clip = max(0, limit - len(self._TRUNCATION_SUFFIX))
        return (content[:clip]).rstrip() + self._TRUNCATION_SUFFIX

    def _build_infer_payload(self, messages: List[Dict[str, str]], summary_text: str) -> List[Dict[str, str]]:
        """Only the user's newest message. Earlier ones had their own update and would be stored
        again; the answer would turn "I will always answer in bullet points" into something
        the user does. What the message refers to is in the summarize step's finding."""
        newest = next((m["content"] for m in reversed(messages) if m["role"] == "user" and m["content"]), "")
        return [{"role": "user", "content": self._truncate_for_infer(newest or summary_text, self._INFER_MAX_CHARS)}]

    def _extraction_prompt(self, finding: str) -> str:
        """The instructions for one extraction: the profile's own, the rules, and what the
        summarize step already found (small models miss facts next to a question)."""
        hint = (
            f"A first look found this about the user: {finding}\n"
            "Store it as well unless the rules exclude it."
            if finding
            else ""
        )
        return "\n\n".join(part for part in (self._custom_instructions, _EXTRACTION_RULES, hint) if part)

    def _merge_metadata(self, memory_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(metadata)

        if "memory_id" not in merged:
            merged["memory_id"] = memory_id

        if "created_at" not in merged:
            merged["created_at"] = self._now_iso()

        if "access_count" not in merged:
            merged["access_count"] = 0

        # Cognitive-memory contract read-defaults (concept §6). Legacy records
        # written before tier tagging normalize to episodic / full confidence so
        # they never crash the blended retrieval or the Dreaming Engine.
        if "cognitive_tier" not in merged:
            merged["cognitive_tier"] = "episodic"

        if "confidence" not in merged:
            merged["confidence"] = 1.0

        if "last_accessed" not in merged:
            merged["last_accessed"] = merged.get("created_at") or self._now_iso()

        return merged

    def _normalize_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        memory_id = str(item.get("id") or item.get("memory_id") or uuid.uuid4().hex[:12])
        text = str(item.get("memory") or item.get("text") or item.get("data") or "")

        metadata = dict(item.get("metadata") or {})
        if item.get("user_id") and "user_id" not in metadata:
            metadata["user_id"] = item.get("user_id")
        if item.get("created_at") and "created_at" not in metadata:
            metadata["created_at"] = item.get("created_at")
        # Mem0's updated_at is a fallback only: any metadata write (e.g. a drift
        # confidence change) bumps it, so it must never overwrite a real access time.
        if item.get("updated_at") and "last_accessed" not in metadata:
            metadata["last_accessed"] = item.get("updated_at")

        # Canonical contract ID is the provider ID returned by Mem0.
        metadata["memory_id"] = memory_id
        metadata = self._merge_metadata(memory_id, metadata)

        raw_score = item.get("score", 1.0)
        try:
            score = float(raw_score) if raw_score is not None else 1.0
        except (TypeError, ValueError):
            score = 1.0

        return {
            "memory_id": memory_id,
            "text": text,
            "metadata": metadata,
            "score": score,
            "user_id": item.get("user_id"),
        }

    def _fetch_by_id(self, memory_id: str) -> Optional[Dict[str, Any]]:
        try:
            response = self._memory.get(memory_id)
        except Exception:
            response = None

        if isinstance(response, dict):
            if "id" not in response:
                response["id"] = memory_id
            return self._normalize_item(response)

        return None

    def _fetch_memories_by_ids(self, user_id: str, memory_ids: List[str]) -> List[MemoryRecord]:
        out: List[MemoryRecord] = []
        for memory_id in memory_ids:
            normalized = self._fetch_by_id(memory_id)
            if normalized is None:
                continue
            out.append(
                MemoryRecord(
                    user_id=user_id,
                    text=normalized["text"],
                    metadata=dict(normalized["metadata"], is_related=True),
                )
            )
        return out

    def _search_memories(self, query: str, user_id: str, limit: int) -> Any:
        """Search using Mem0 filters API (v3+)."""
        try:
            return self._memory.search(query, filters={"user_id": user_id}, top_k=limit)
        except TypeError as exc:
            raise RuntimeError(
                "Mem0 search signature mismatch: expected filters-based API (v3+)."
            ) from exc

    def _get_all_memories(self, user_id: str, limit: int) -> Any:
        """Get all memories using Mem0 filters API (v3+)."""
        try:
            # The parameter is top_k: get_all() silently ignores unknown names such as
            # "limit" and then returns its default of 20.
            return self._memory.get_all(filters={"user_id": user_id}, top_k=limit)
        except TypeError as exc:
            raise RuntimeError(
                "Mem0 get_all signature mismatch: expected filters-based API (v3+)."
            ) from exc

    # Mem0 lists memories in no particular order, so finding the newest means reading all.
    _LIST_ALL_LIMIT = 10_000

    def _recent_memories(self, user_id: str, limit: int) -> List[Dict[str, Any]]:
        """The user's newest memories (normalized), newest first."""
        response = self._get_all_memories(user_id=user_id, limit=self._LIST_ALL_LIMIT)
        records = [self._normalize_item(item) for item in self._extract_results(response)]
        records.sort(
            key=lambda item: str(item["metadata"].get("created_at") or ""),
            reverse=True,
        )
        return records[:limit]

    def _delete_all_memories(self, user_id: str) -> None:
        """Delete all memories for a user.

        Mem0 v2.x uses positional user_id= arg; v3+ uses filters={"user_id": ...}.
        Try the v2.x form first (installed version is 2.x).
        """
        try:
            self._memory.delete_all(user_id=user_id)
        except TypeError:
            try:
                self._memory.delete_all(filters={"user_id": user_id})
            except TypeError as exc:
                raise RuntimeError(
                    "Mem0 delete_all signature mismatch: neither user_id= nor filters= accepted."
                ) from exc

    def load(
        self,
        user_id: str,
        query: Optional[str] = None,
        top_k: int = 5,
        include_related: bool = False,
        session_id: Optional[str] = None,
    ) -> List[MemoryRecord]:
        records: List[Dict[str, Any]] = []

        if query:
            response = self._search_memories(query, user_id=user_id, limit=max(top_k * 2, self.search_limit))
            records = [self._normalize_item(item) for item in self._extract_results(response)]
            if not records:
                # Retrieval fallback: when semantic search returns no hits,
                # return recent memories to maintain conversational continuity.
                logger.info(
                    "mem0_search_no_hits_fallback_to_recent",
                    user_id=user_id,
                    top_k=top_k,
                    search_limit=self.search_limit,
                )
                records = self._recent_memories(user_id, max(top_k * 2, self.search_limit))
        else:
            records = self._recent_memories(user_id, max(top_k * 2, self.search_limit))

        if self._importance_scorer:
            ranked = self._importance_scorer.rank_memories(records, min_score=0.0)
        else:
            ranked = records

        primary = ranked[:top_k]
        out: List[MemoryRecord] = [self._to_memory_record(user_id, item) for item in primary]

        if include_related and self._co_occurrence_tracker and len(out) > 1:
            self._maybe_prune_co_occurrences()
            active_session = session_id or user_id
            primary_ids = [m.metadata.get("memory_id") for m in out if m.metadata.get("memory_id")]
            self._co_occurrence_tracker.record_co_occurrence(
                primary_ids,
                active_session,
                user_id=user_id,
            )

            related_ids: List[str] = []
            seen_related: Set[str] = set()
            for primary_id in primary_ids:
                related = self._co_occurrence_tracker.get_related_memories(
                    primary_id,
                    user_id=user_id,
                    top_k=self._co_occurrence_related_top_k_per_memory,
                )
                for item in related:
                    related_id = item["memory_id"]
                    if related_id in primary_ids or related_id in seen_related:
                        continue
                    seen_related.add(related_id)
                    related_ids.append(related_id)
                    if len(related_ids) >= self._co_occurrence_fanout_cap:
                        break
                if len(related_ids) >= self._co_occurrence_fanout_cap:
                    break

            if related_ids:
                out.extend(self._fetch_memories_by_ids(user_id, related_ids))

        return out

    def _to_memory_record(self, user_id: str, item: Dict[str, Any]) -> MemoryRecord:
        """Build a contract MemoryRecord from a normalized item, applying
        importance access-metadata + score when the scorer is enabled."""
        metadata = dict(item["metadata"])
        if self._importance_scorer:
            metadata = self._importance_scorer.update_access_metadata(metadata)
            metadata["importance_score"] = float(item.get("importance", item.get("score", 0.0)))
        return MemoryRecord(user_id=user_id, text=item["text"], metadata=metadata)

    def _search_and_rank(
        self,
        user_id: str,
        query: Optional[str],
        fetch_limit: int,
    ) -> List[Dict[str, Any]]:
        """Single Mem0 search (or get_all) → normalized + importance-ranked items.

        Shared by ``load`` and ``load_blended`` so blended retrieval never issues
        a second per-tier search (which would re-run the identical user_id query).
        """
        records: List[Dict[str, Any]] = []
        if query:
            response = self._search_memories(query, user_id=user_id, limit=fetch_limit)
            records = [self._normalize_item(item) for item in self._extract_results(response)]
            if not records:
                logger.info(
                    "mem0_search_no_hits_fallback_to_recent",
                    user_id=user_id,
                    fetch_limit=fetch_limit,
                )
                records = self._recent_memories(user_id, fetch_limit)
        else:
            records = self._recent_memories(user_id, fetch_limit)

        if self._importance_scorer:
            return self._importance_scorer.rank_memories(records, min_score=0.0)
        return records

    def load_blended(
        self,
        user_id: str,
        query: Optional[str] = None,
        semantic_top_k: int = 3,
        episodic_top_k: int = 5,
    ) -> List[MemoryRecord]:
        """Blended semantic/episodic retrieval (concept §3, plan Phase 2).

        Searches **once**, then splits the ranked results into semantic vs
        episodic by ``cognitive_tier``. High-confidence semantic memories
        (capped at ``semantic_top_k``) are **prepended** before episodic
        memories (capped at ``episodic_top_k``), de-duped by ``memory_id``.
        Does NOT call a per-tier loader twice.
        """
        semantic_top_k = max(0, int(semantic_top_k))
        episodic_top_k = max(0, int(episodic_top_k))
        fetch_limit = max((semantic_top_k + episodic_top_k) * 2, self.search_limit)

        ranked = self._search_and_rank(user_id, query, fetch_limit)

        semantic_items: List[Dict[str, Any]] = []
        episodic_items: List[Dict[str, Any]] = []
        for item in ranked:
            tier = str(item["metadata"].get("cognitive_tier") or "episodic")
            if tier == "semantic":
                semantic_items.append(item)
            else:
                episodic_items.append(item)

        selected = semantic_items[:semantic_top_k] + episodic_items[:episodic_top_k]

        out: List[MemoryRecord] = []
        seen: Set[str] = set()
        for item in selected:
            mem_id = item["metadata"].get("memory_id")
            if mem_id and mem_id in seen:
                continue
            if mem_id:
                seen.add(mem_id)
            out.append(self._to_memory_record(user_id, item))
        return out

    @staticmethod
    def _is_missing_collection_error(exc: Exception) -> bool:
        """True when a Qdrant read failed only because the collection doesn't exist
        yet — the normal state for a fresh deployment / a user with no memories."""
        msg = str(exc).lower()
        return "doesn't exist" in msg or "not found" in msg or "404" in msg

    def _safe_dreaming_read(self, user_id: str, fn, *args) -> Any:
        """Run a Dreaming-Engine batch read, degrading to None on failure so the
        engine no-ops on incomplete data instead of erroring (and trips no breaker).
        A missing collection (no memories yet) is expected → debug, not warning."""
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001 — engine reads are best-effort
            if self._is_missing_collection_error(exc):
                logger.debug("dreaming_read_no_collection", user_id=user_id)
            else:
                logger.warning("dreaming_read_failed", user_id=user_id, error=str(exc))
            return None

    def find_nearest_semantic(
        self, user_id: str, query: str, top_k: int = 1, *, raise_on_error: bool = False
    ) -> List[Dict[str, Any]]:
        """Vector-nearest semantic-tier memories for a query (drift Cycle B).

        Raw Mem0 search (cosine vector distance), filtered to
        ``cognitive_tier == "semantic"`` and ordered by raw similarity score —
        NOT importance-reranked, since drift wants true vector proximity. Returns
        ``[{memory_id, text, confidence, score}]`` (≤ top_k), user_id-filtered.
        """
        if not query:
            return []
        limit = max(top_k * 4, self.search_limit)
        if raise_on_error:
            # Callers that must tell "no neighbour" from "couldn't search" (the Dreaming
            # Engine). A missing collection is still a genuine empty result.
            try:
                response = self._search_memories(query, user_id, limit)
            except Exception as exc:
                if self._is_missing_collection_error(exc):
                    return []
                raise
        else:
            response = self._safe_dreaming_read(user_id, self._search_memories, query, user_id, limit)
        if response is None:
            return []
        out: List[Dict[str, Any]] = []
        for item in self._extract_results(response):
            norm = self._normalize_item(item)
            if str(norm["metadata"].get("cognitive_tier")) != "semantic":
                continue
            out.append(
                {
                    "memory_id": norm["memory_id"],
                    "text": norm["text"],
                    "confidence": float(norm["metadata"].get("confidence", 1.0)),
                    "score": float(norm["score"]),
                    "anchored": bool(norm["metadata"].get("anchored_preference", False)),
                }
            )
        out.sort(key=lambda r: r["score"], reverse=True)
        return out[: max(1, int(top_k))]

    def get_all_for_dreaming(self, user_id: str, limit: int = 1000) -> List[Dict[str, Any]]:
        """Return all of a user's memories (normalized) for batch cognition.

        The Dreaming Engine reads Qdrant directly for raw vectors; this Mem0-path
        helper supplies text + contract metadata (tier/confidence/access_count)
        for the cheap cycles that don't need embeddings. Filtered by ``user_id``.
        Returns [] when the collection doesn't exist yet (no memories).
        """
        response = self._safe_dreaming_read(
            user_id, self._get_all_memories, user_id, max(1, int(limit))
        )
        if response is None:
            return []
        return [self._normalize_item(item) for item in self._extract_results(response)]

    def _direct_qdrant(self) -> tuple[Optional[Any], str]:
        """Reach Mem0's underlying QdrantClient + collection for raw-vector reads
        (Mem0's ``list`` drops vectors). Returns (None, name) when unavailable
        (e.g. the fake client in unit tests) so callers degrade to empty."""
        vector_store = getattr(self._memory, "vector_store", None)
        client = getattr(vector_store, "client", None)
        collection = getattr(vector_store, "collection_name", None) or self.collection_name
        return client, collection

    @staticmethod
    def _scroll_vector(raw: Any) -> Optional[List[float]]:
        """Coerce a Qdrant point's vector (list, or named-vector dict) to a list."""
        if raw is None:
            return None
        if isinstance(raw, dict):
            for value in raw.values():
                if isinstance(value, (list, tuple)):
                    return [float(x) for x in value]
            return None
        if isinstance(raw, (list, tuple)):
            return [float(x) for x in raw]
        return None

    def _scroll_user_points(
        self, user_id: str, *, tier: Optional[str], with_vectors: bool, limit: int
    ) -> List[Any]:
        client, collection = self._direct_qdrant()
        if client is None:
            return []
        try:
            from qdrant_client import models as qmodels

            must = [qmodels.FieldCondition(key="user_id", match=qmodels.MatchValue(value=user_id))]
            if tier is not None:
                must.append(
                    qmodels.FieldCondition(key="cognitive_tier", match=qmodels.MatchValue(value=tier))
                )
            points, _next = client.scroll(
                collection_name=collection,
                scroll_filter=qmodels.Filter(must=must),
                limit=max(1, int(limit)),
                with_payload=True,
                with_vectors=with_vectors,
            )
            return list(points)
        except Exception as exc:  # noqa: BLE001 — engine read is best-effort
            logger.warning("qdrant_direct_scroll_failed", user_id=user_id, error=str(exc))
            return []

    def get_episodic_points_with_vectors(
        self, user_id: str, limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """Direct-Qdrant read of a user's episodic points WITH raw vectors, for
        the promotion cycle's greedy-cosine clustering (Mem0 hides vectors).

        Mem0 flattens custom metadata into the Qdrant payload, so the whole
        payload is treated as metadata. Points without a tier default to episodic.
        """
        out: List[Dict[str, Any]] = []
        for point in self._scroll_user_points(user_id, tier=None, with_vectors=True, limit=limit):
            payload = dict(getattr(point, "payload", None) or {})
            if str(payload.get("cognitive_tier", "episodic")) != "episodic":
                continue
            vector = self._scroll_vector(getattr(point, "vector", None))
            if vector is None:
                continue
            out.append(
                {
                    "memory_id": str(payload.get("memory_id") or getattr(point, "id", "")),
                    "text": str(payload.get("data") or payload.get("memory") or payload.get("text") or ""),
                    "vector": vector,
                    "metadata": payload,
                }
            )
        return out

    def get_semantic_source_sets(self, user_id: str, limit: int = 1000) -> List[List[str]]:
        """The ``source_episodic_ids`` of every existing semantic memory, so the
        promotion cycle can skip clusters it has already covered (idempotency)."""
        sets: List[List[str]] = []
        for point in self._scroll_user_points(user_id, tier="semantic", with_vectors=False, limit=limit):
            payload = dict(getattr(point, "payload", None) or {})
            src = payload.get("source_episodic_ids")
            if isinstance(src, (list, tuple)):
                sets.append([str(s) for s in src])
        return sets

    def count_points(self) -> int:
        """Total point count in the memory collection (admin aggregate; no payloads).
        Returns 0 when the direct Qdrant client is unavailable."""
        client, collection = self._direct_qdrant()
        if client is None:
            return 0
        try:
            result = client.count(collection_name=collection, exact=False)
            return int(getattr(result, "count", result) or 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("qdrant_count_failed", error=str(exc))
            return 0

    def restore_memory(self, user_id: str, *, text: str, metadata: Dict[str, Any]) -> MemoryRecord:
        """Re-insert a previously-deleted memory verbatim (``infer=False``) from its
        audit ``before_state`` — the HITL undo path. The cognitive contract fields
        are preserved/defaulted; a fresh provider id is assigned."""
        payload = dict(metadata or {})
        payload["user_id"] = user_id
        payload.setdefault("cognitive_tier", "episodic")
        now = self._now_iso()
        payload.setdefault("created_at", now)
        payload.setdefault("last_accessed", now)
        payload.setdefault("access_count", 0)
        payload.setdefault("confidence", 1.0)
        try:
            add_response = self._memory.add(
                [{"role": "user", "content": text}],
                user_id=user_id,
                metadata=payload,
                infer=False,
            )
        except Exception as exc:
            logger.error("mem0_restore_failed", user_id=user_id, error=str(exc))
            raise
        payload["memory_id"] = self._extract_added_id(add_response)
        return MemoryRecord(user_id=user_id, text=text, metadata=payload)

    def add_semantic(
        self,
        user_id: str,
        text: str,
        *,
        confidence: float,
        source_episodic_ids: List[str],
    ) -> MemoryRecord:
        """Write an engine-synthesized semantic memory verbatim (``infer=False``
        so Mem0's merge/dedup can't mangle it), carrying the cognitive contract
        plus semantic-only provenance (``source_episodic_ids``, ``epiphany_at``)."""
        now = self._now_iso()
        payload: Dict[str, Any] = {
            "user_id": user_id,
            "cognitive_tier": "semantic",
            "confidence": float(confidence),
            "source_episodic_ids": [str(s) for s in source_episodic_ids],
            "epiphany_at": now,
            "created_at": now,
            "last_accessed": now,
            "access_count": 0,
        }
        try:
            add_response = self._memory.add(
                [{"role": "user", "content": text}],
                user_id=user_id,
                metadata=payload,
                infer=False,
            )
        except Exception as exc:
            logger.error("mem0_add_semantic_failed", user_id=user_id, error=str(exc))
            raise

        payload["memory_id"] = self._extract_added_id(add_response)
        return MemoryRecord(user_id=user_id, text=text, metadata=payload)

    def promote_to_semantic(
        self, user_id: str, memory_id: str, *, confidence: float, anchored: bool = True
    ) -> bool:
        """Flip an existing episodic point to a semantic **belief** in place (the
        Dreaming Engine's preference-consolidation path). Keeps the point's id and
        text; sets the cognitive contract fields for a semantic, marks it
        ``anchored_preference`` (so drift opens a conflict on the first
        contradiction), and self-sources its provenance. No new point is created."""
        now = self._now_iso()
        return self.update_metadata(
            memory_id,
            {
                "cognitive_tier": "semantic",
                "confidence": float(confidence),
                "anchored_preference": bool(anchored),
                "source_episodic_ids": [str(memory_id)],
                "epiphany_at": now,
            },
        )

    def update_metadata(self, memory_id: str, patch: Dict[str, Any]) -> bool:
        """Patch a memory's metadata WITHOUT altering its text.

        ⚠ Mem0's ``update()`` wipes the memory text when ``data`` is omitted, so
        we fetch the existing text first (mirroring ``set_memory_user_rating``)
        and pass it back unchanged. Returns True on a persisted update, False if
        the memory is missing/empty or the update fails.
        """
        fetched = self._fetch_by_id(memory_id)
        if not fetched:
            return False

        text = fetched["text"]
        if not text:
            return False

        merged = dict(fetched["metadata"])
        merged.update(patch or {})
        merged = self._merge_metadata(memory_id, merged)

        try:
            self._memory.update(memory_id=memory_id, data=text, metadata=merged)
            return True
        except Exception as exc:
            logger.warning(
                "mem0_update_metadata_failed",
                memory_id=memory_id,
                error=str(exc),
            )
            return False

    def _maybe_prune_co_occurrences(self) -> None:
        if not self._co_occurrence_tracker:
            return
        now = datetime.now(timezone.utc)
        last = self._last_co_occurrence_prune_at
        if last is not None and (now - last).total_seconds() < self._co_occurrence_prune_interval_seconds:
            return
        try:
            pruned = self._co_occurrence_tracker.prune_old_co_occurrences(current_time=now)
            logger.debug(
                "co_occurrence_prune_maintenance",
                pruned_count=pruned,
                interval_seconds=self._co_occurrence_prune_interval_seconds,
            )
        except Exception as exc:
            logger.warning("co_occurrence_prune_maintenance_failed", error=str(exc))
        finally:
            self._last_co_occurrence_prune_at = now

    def upsert(
        self,
        user_id: str,
        text: str,
        metadata: Optional[dict] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        digest_chain: Optional[List[Dict[str, Any]]] = None,
    ) -> MemoryRecord:
        payload = dict(metadata or {})
        payload.setdefault("user_id", user_id)
        payload.setdefault("created_at", self._now_iso())
        payload.setdefault("access_count", 0)
        # Cognitive-memory contract (concept §6): every write carries the four
        # contract fields. Respond-time writes default to the episodic tier with
        # full confidence; the Dreaming Engine writes semantic memories explicitly.
        payload.setdefault("cognitive_tier", "episodic")
        payload.setdefault("confidence", 1.0)
        payload.setdefault("last_accessed", payload["created_at"])
        if digest_chain:
            trimmed_chain = digest_chain[:5]
            payload.setdefault("digest_chain", trimmed_chain)
            payload.setdefault(
                "digest_chain_ids",
                [d.get("digest_id") for d in trimmed_chain if isinstance(d, dict) and d.get("digest_id")],
            )
            payload.setdefault("digest_chain_length", len(trimmed_chain))

        message_payload = self._normalize_message_payload(messages, text)
        infer_payload = self._build_infer_payload(message_payload, text)

        add_response = None
        if self.infer_enabled:
            try:
                # infer=True: Mem0's LLM extracts, deduplicates and merges facts automatically.
                add_response = self._memory.add(
                    infer_payload,
                    user_id=user_id,
                    metadata=payload,
                    infer=True,
                    prompt=self._extraction_prompt(self._truncate_for_infer(text, 600) if messages else ""),
                )
            except (json.JSONDecodeError, ValueError, KeyError) as exc:
                logger.warning(
                    "mem0_infer_failed",
                    error=str(exc),
                    user_id=user_id,
                    exc_info=True,
                )
            except Exception as exc:
                _err = str(exc).lower()
                if any(kw in _err for kw in ("json", "parse", "decode", "extract", "format", "invalid")):
                    logger.warning("mem0_infer_failed", error=str(exc), user_id=user_id)
                else:
                    raise
        else:
            logger.info("mem0_infer_disabled_storing_verbatim", user_id=user_id)

        if self.infer_enabled and (
            # No answer: extraction failed, so don't store a known message a second time.
            self._already_known(text, user_id)
            if add_response is None
            # An answer without results: the message holds no fact, or none that is new.
            else not self._extract_results(add_response)
        ):
            logger.info("mem0_infer_nothing_new", user_id=user_id)
            payload["memory_id"] = ""
            return MemoryRecord(user_id=user_id, text=text, metadata=payload)

        if add_response is None:
            # Extraction failed or is switched off: keep the text itself.
            if self.infer_enabled:
                logger.warning("mem0_infer_fallback_verbatim", user_id=user_id, reason="failed_inference")
            verbatim_payload = [{"role": "user", "content": text}]
            try:
                add_response = self._memory.add(verbatim_payload, user_id=user_id, metadata=payload, infer=False)
            except Exception as exc:
                logger.error("mem0_verbatim_fallback_failed", error=str(exc), user_id=user_id)
                add_response = {}

        payload["memory_id"] = self._extract_added_id(add_response)

        return MemoryRecord(user_id=user_id, text=text, metadata=payload)

    # Raw vector similarity at which an existing memory counts as "the same fact".
    _VERBATIM_DEDUP_SCORE = 0.9

    def _already_known(self, text: str, user_id: str) -> bool:
        """True when a near-identical memory already exists for this user."""
        try:
            response = self._search_memories(text, user_id, 1)
        except Exception:  # noqa: BLE001 — can't tell → let the verbatim fallback store it
            return False
        for item in self._extract_results(response):
            # The raw score, not _normalize_item's: that defaults a missing score to 1.0,
            # which would make every unscored hit look like an exact duplicate.
            raw = item.get("score") if isinstance(item, dict) else None
            try:
                if raw is not None and float(raw) >= self._VERBATIM_DEDUP_SCORE:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    @staticmethod
    def _extract_added_id(add_response: Any) -> str:
        """Pull the memory id out of Mem0's ``add`` response across its shapes."""
        memory_id = uuid.uuid4().hex[:12]
        if isinstance(add_response, dict):
            if isinstance(add_response.get("id"), str):
                return add_response["id"]
            if isinstance(add_response.get("memory_id"), str):
                return add_response["memory_id"]
            if isinstance(add_response.get("memory_ids"), list) and add_response.get("memory_ids"):
                first_id = add_response.get("memory_ids")[0]
                if isinstance(first_id, str):
                    return first_id
            results = add_response.get("results")
            if isinstance(results, list) and results:
                first = results[0]
                if isinstance(first, dict) and isinstance(first.get("id"), str):
                    return first["id"]
        return memory_id

    def clear(self, user_id: str) -> None:
        self._delete_all_memories(user_id=user_id)

    def read_memory_text(self, memory_id: str) -> Optional[str]:
        """The text of a memory, or None when it no longer exists. Unlike
        ``find_memory_point``, an unreachable store raises instead of looking like "gone"."""
        try:
            response = self._memory.get(memory_id)
        except Exception as exc:
            if self._is_missing_collection_error(exc):
                return None
            raise
        return self._normalize_item(response)["text"] if isinstance(response, dict) else None

    def find_memory_point(self, memory_id: str) -> Optional[dict[str, Any]]:
        normalized = self._fetch_by_id(memory_id)
        if normalized is None:
            return None

        owner_user_id = normalized.get("user_id") or (normalized.get("metadata") or {}).get("user_id")
        return {
            "point_id": normalized["memory_id"],
            "payload": {
                "user_id": owner_user_id,
                "text": normalized["text"],
                "metadata": normalized["metadata"],
            },
        }

    def delete_memory(self, *, memory_id: str, user_id: str) -> None:
        point = self.find_memory_point(memory_id)
        if point is None:
            return

        payload = point.get("payload") or {}
        owner_user_id = payload.get("user_id")
        if owner_user_id and owner_user_id != user_id:
            raise PermissionError("Memory does not belong to user")

        self._memory.delete(memory_id)

    def set_memory_user_rating(
        self,
        *,
        point_id: Any,
        metadata: Optional[dict[str, Any]],
        rating: int,
    ) -> None:
        memory_id = str(point_id)
        updated = dict(metadata or {})
        updated["user_rating"] = int(rating)

        updated = self._merge_metadata(memory_id, updated)

        text: Optional[str] = None
        fetched = self._fetch_by_id(memory_id)
        if fetched:
            text = fetched["text"]

        if not text:
            return

        try:
            self._memory.update(memory_id=memory_id, data=text, metadata=updated)
            return
        except TypeError as exc:
            logger.warning(
                "mem0_rating_persist_signature_mismatch",
                memory_id=memory_id,
                error=str(exc),
            )
        except Exception as exc:
            logger.warning(
                "mem0_rating_persist_failed",
                memory_id=memory_id,
                error=str(exc),
            )
