import asyncio
import hashlib
import json
import logging
import os
import re
import time
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from backend.circuit_breaker import (
    AsyncCircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerOpenError,
    config_from_env,
)
from backend.attachments import MAX_CHAT_ATTACHMENTS, UserWorkspaceFileManager, WorkspaceValidationError
from backend.chat_messages import chat_message
from backend.db import SettingsStore, WorkspaceVersionConflictError
from backend.rate_limit import limiter
from backend.auth import ADMIN_ROLE, CurrentUser, resolve_current_user
from backend.single_user import require_api_access
from backend.workspace_files import (
    EXT_TO_MIME,
    TEXT_EXTENSIONS,
    WORKSPACE_MAX_FILE_BYTES,
    clean_filename,
    unused_filename,
)
from universal_agentic_framework.config import load_core_config
from universal_agentic_framework.llm.provider_registry import normalize_model_id
from universal_agentic_framework.llm.short_call import post_without_reasoning
from universal_agentic_framework.monitoring.metrics import (
    track_profile_id_mismatch,
    track_memory_retrieval_signal,
)
from universal_agentic_framework.orchestration.helpers.text_processing import extract_json_object
from universal_agentic_framework.orchestration.respond.text_cleanup import strip_reasoning_blocks

logger = logging.getLogger(__name__)
LANGGRAPH_URL = os.getenv("LANGGRAPH_URL", "http://langgraph:8000")
PROFILE_ID = os.getenv("PROFILE_ID", "starter")
ACTIVE_PROFILE_ID = os.getenv("ACTIVE_PROFILE_ID", PROFILE_ID)

# Simple in-memory cache for user settings (TTL: 5 minutes)
_settings_cache: Dict[str, tuple[Dict[str, Any], float]] = {}
_SETTINGS_CACHE_TTL = 300  # seconds
# Provider model lists for preferred-model validation, keyed by provider prefix (the
# endpoint is fixed by the profile config for the process lifetime). Without
# it every chat turn paid a /models round-trip (3 s timeout) before reaching LangGraph.
_MODEL_LIST_CACHE: Dict[str, tuple[float, list[str]]] = {}
_MODEL_LIST_CACHE_TTL = 60.0  # seconds

router = APIRouter(prefix="/api", tags=["chat"], dependencies=[Depends(require_api_access)])

# Strong refs for fire-and-forget tasks — the event loop keeps only weak references,
# so an unreferenced task can be garbage-collected before it finishes.
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _spawn_background(coro: Any) -> asyncio.Task[Any]:
    task = asyncio.create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


LANGGRAPH_CIRCUIT_BREAKER = AsyncCircuitBreaker(
    name="langgraph_invoke",
    config=config_from_env(
        "LANGGRAPH_CIRCUIT",
        CircuitBreakerConfig(failure_threshold=5, recovery_timeout_seconds=30.0, half_open_max_calls=1),
    ),
)

MODEL_VALIDATION_CIRCUIT_BREAKER = AsyncCircuitBreaker(
    name="llm_model_validation",
    config=config_from_env(
        "MODEL_VALIDATION_CIRCUIT",
        CircuitBreakerConfig(failure_threshold=5, recovery_timeout_seconds=30.0, half_open_max_calls=1),
    ),
)


_USER_ID_RE = re.compile(r'^[a-zA-Z0-9_@.\-]{1,128}$')
_LANG_RE = re.compile(r'^[a-zA-Z]{2,5}$')
_WORKSPACE_DOC_ID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}\b"
)
_WORKSPACE_DOC_FILENAME_QUOTED_RE = re.compile(r'["`\']([^"`\'\n]{1,255})["`\']')
_WORKSPACE_DOC_FILENAME_HINT_RE = re.compile(
    r"\bworkspace\s+document\s+[\"']?([^\"'\n]{1,255}?)\b(?:\s*\(|\s|$)",
    re.IGNORECASE,
)
_EXPLICIT_EDIT_INTENT_PATTERNS = [
    # English
    re.compile(r"\b(rewrite|revise|edit|redraft|refactor)\b", re.IGNORECASE),
    re.compile(r"\b(create|make)\s+(a\s+)?revised\s+(copy|version)\b", re.IGNORECASE),
    re.compile(r"\bupdate\b.*\b(file|document|attachment|draft|markdown|text)\b", re.IGNORECASE),
    # German
    re.compile(r"\b(uberarbeite|überarbeite|bearbeite|umschreiben|neu\s*fassen|aktualisiere)\b", re.IGNORECASE),
    re.compile(r"\berstelle\b.*\b(uberarbeitete|revidierte)\b.*\b(version|kopie)\b", re.IGNORECASE),
]
_WORKSPACE_SAVE_INTENT_PATTERNS = [
    # English — explicit save/write-back with any object
    re.compile(r"\b(save|write\s+back|overwrite|replace|persist)\b.*\b(workspace|document|file|it|this|version)\b", re.IGNORECASE),
    re.compile(r"\bsave\s+(it|this|the\s+(document|file|text|result|version))\b", re.IGNORECASE),
    re.compile(r"\bsave\s+(and|as)\b", re.IGNORECASE),
    re.compile(r"\bwrite\s+(it\s+)?back\b", re.IGNORECASE),
    re.compile(r"\b(save|store|create|make|generate)\s+(a\s+)?(new|updated|improved|revised)\s+version\b", re.IGNORECASE),
    re.compile(r"\bupdate\s+(the\s+)?(document|file|workspace)\b", re.IGNORECASE),
    # German
    re.compile(r"\b(speicher|speichern|ueberschreibe|überschreibe|aktualisiere|schreib\s+zurück|zurückschreiben)\b", re.IGNORECASE),
    re.compile(r"\b(im\s+workspace\s+speichern|im\s+workspace\s+ueberschreiben|im\s+workspace\s+überschreiben)\b", re.IGNORECASE),
    re.compile(r"\b(neue|aktualisierte|verbesserte)\s+version\s+speichern\b", re.IGNORECASE),
]

# MIME types accepted by the workspace document system (used for intent-check fast path)
_WORKSPACE_MIME_TYPES: frozenset[str] = frozenset({
    "text/plain", "text/markdown", "text/x-markdown",
    "application/json", "application/yaml", "application/x-yaml",
    "text/yaml", "text/x-yaml", "text/csv", "text/html",
    "text/xml", "application/xml",
})

_INTENT_CLASSIFICATION_PROMPT = (
    "You classify workspace document intent. {context}\n"
    "Rules:\n"
    '- "edit": true when the user asks to improve, rewrite, revise, translate, fix, polish, expand, shorten, or otherwise transform the document content, or to add, change or remove something in it.\n'
    '- "save": true when the result should be written back to the document — this includes ANY request to edit/improve/rewrite/translate the document, because the user expects the improved version to replace or version the original. Exception: pure review or feedback requests ("what do you think?", "review this", "give me suggestions") where no new version is expected.\n'
    '- "new_file": true when the user wants content written into a NEW workspace file — e.g. saving an answer, summary, list or table as a file, or saving the result "as a new file" / "into a markdown file". False when an existing document should be updated — also when the user names that file ("add a point to notes.md") — and false when the user just wants content (even a table or code) shown in the chat.\n'
    "Respond with JSON only, no other text.\n\n"
    "Examples:\n"
    'Message: "improve this document" -> {{"edit": true, "save": true, "new_file": false}}\n'
    'Message: "rewrite this in a more professional tone" -> {{"edit": true, "save": true, "new_file": false}}\n'
    'Message: "translate this to German" -> {{"edit": true, "save": true, "new_file": false}}\n'
    'Message: "fix the grammar and save it" -> {{"edit": true, "save": true, "new_file": false}}\n'
    'Message: "improve and save as a new version" -> {{"edit": true, "save": true, "new_file": false}}\n'
    'Message: "improve it and save the result as a new file" -> {{"edit": true, "save": true, "new_file": true}}\n'
    'Message: "add a paragraph about costs to notes.md" -> {{"edit": true, "save": true, "new_file": false}}\n'
    'Message: "Füge in liste.md einen Eintrag hinzu: Milch" -> {{"edit": true, "save": true, "new_file": false}}\n'
    'Message: "remove the second row from data.csv" -> {{"edit": true, "save": true, "new_file": false}}\n'
    'Message: "turn report.csv into a markdown file" -> {{"edit": false, "save": true, "new_file": true}}\n'
    'Message: "what is in notes.md?" -> {{"edit": false, "save": false, "new_file": false}}\n'
    'Message: "save it" -> {{"edit": false, "save": true, "new_file": false}}\n'
    'Message: "write your last answer into a markdown file" -> {{"edit": false, "save": true, "new_file": true}}\n'
    'Message: "save this summary as notes.md" -> {{"edit": false, "save": true, "new_file": true}}\n'
    'Message: "Schreib deine letzte Antwort in eine Markdown-Datei" -> {{"edit": false, "save": true, "new_file": true}}\n'
    'Message: "Speichere die Tabelle als CSV-Datei" -> {{"edit": false, "save": true, "new_file": true}}\n'
    'Message: "create a markdown table of the results" -> {{"edit": false, "save": false, "new_file": false}}\n'
    'Message: "write a short poem about autumn" -> {{"edit": false, "save": false, "new_file": false}}\n'
    'Message: "what do you think of this document?" -> {{"edit": false, "save": false, "new_file": false}}\n'
    'Message: "review this and give me feedback" -> {{"edit": false, "save": false, "new_file": false}}\n'
    'Message: "summarize the key points for me" -> {{"edit": false, "save": false, "new_file": false}}\n\n'
    'User message: "{message}"'
)
_INTENT_CONTEXT_DOCUMENT_OPEN = "A workspace document is open."
_INTENT_CONTEXT_NO_DOCUMENT = (
    "No workspace document is open, so only \"new_file\" can apply."
)

# New-file requests ("write your last answer into a markdown file", "save it as notes.md",
# "Schreib das in eine Datei"). The hint is a cheap pre-gate: without a document in
# context the intent classifier only runs when the message plausibly asks for a file.
_NEW_FILE_EXTENSIONS_RE = r"(?:md|markdown|txt|csv|json|ya?ml|html|xml)"
_NEW_FILE_HINT_RE = re.compile(
    r"\b(?:write|save|put|export|store|dump|create|make|generate|turn|convert|copy|"
    r"schreib\w*|speicher\w*|leg(?:e|t)?|erstell\w*|exportier\w*|pack(?:e|t)?|konvertier\w*|kopier\w*)\b"
    r".*(?:\bfiles?\b|\bdocuments?\b|\bmarkdown\b|\bdatei\w*|\bdokument\w*|"
    rf"\b[\w\-]+\.{_NEW_FILE_EXTENSIONS_RE}\b)",
    re.IGNORECASE | re.DOTALL,
)
# Regex fallback when the classifier is unavailable — stricter than the hint.
_NEW_FILE_INTENT_PATTERNS = [
    # English: "into a (new) markdown file", "as a new document"
    re.compile(
        r"\b(?:in|into|to|as)\s+(?:an?\s+)?(?:new\s+)?"
        r"(?:(?:markdown|md|text|txt|csv|json|yaml|html|xml)[\s-]?)?(?:file|document)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bnew\s+(?:(?:markdown|text|csv|json)[\s-]?)?(?:file|document)\b", re.IGNORECASE),
    # Explicit target name: "save it as notes.md", "write this to report.csv"
    re.compile(rf"\b(?:as|to|into|named|called)\s+[`\"']?[\w\-.]*\w\.{_NEW_FILE_EXTENSIONS_RE}\b", re.IGNORECASE),
    # German: "in eine (neue) (Markdown-)Datei", "als (neue) CSV-Datei", "als notes.md"
    re.compile(
        r"\b(?:in\s+(?:eine|einer|ein)|als)\s+(?:neue[nrs]?\s+)?(?:\w+-)?(?:datei|textdatei|dokument)\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\bals\s+[`\"']?[\w\-.]*\w\.{_NEW_FILE_EXTENSIONS_RE}\b", re.IGNORECASE),
]
# Requested file format → extension. The format word mentioned last wins
# ("convert this JSON into a markdown file" → .md).
_NEW_FILE_FORMAT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:markdown|md)\b", re.IGNORECASE), ".md"),
    (re.compile(r"\bcsv\b", re.IGNORECASE), ".csv"),
    (re.compile(r"\bjson\b", re.IGNORECASE), ".json"),
    (re.compile(r"\bya?ml\b", re.IGNORECASE), ".yaml"),
    (re.compile(r"\bhtml\b", re.IGNORECASE), ".html"),
    (re.compile(r"\bxml\b", re.IGNORECASE), ".xml"),
    (re.compile(r"\b(?:txt|text\s*file|plain\s*text|textdatei)\b", re.IGNORECASE), ".txt"),
]
# A file *named as the target* — after "as/to/into/named/called/als/unter/nach"; the
# last one wins. A name mentioned as the source ("summarize report.csv into a markdown
# file", "what's in notes.md … new file") is deliberately not a target: taking it would
# overwrite the source document. Bare "in" is excluded for the same reason.
_NEW_FILE_TARGET_PREFIX = (
    r"\b(?:as|to|into|named|called|als|unter|nach|namens|(?:dem\s+)?namen)\s+(?:(?:a\s+)?(?:file|datei)\s+)?"
)
# "the file named report.csv" / "die Datei namens report.csv" points at a file that already
# exists, so it is the source — unless something is written *into* it ("in die Datei namens …").
_NAMING_WORD_RE = re.compile(r"(?:named|called|namens|(?:dem\s+)?namen)\b", re.IGNORECASE)
_EXISTING_FILE_RE = re.compile(
    r"(?P<into>\b(?:into|to|as|create|make|als|erstell\w*|in(?=\s+(?:die|das)\b))\s+)?"
    r"\b(?:the|this|that|my|der|die|das|dem|den|dies\w*|mein\w*)\s+"
    r"(?:(?!(?:in|into|to|as|als|an?|the|der|die|das|eine?\w?)\b)[\w\-]+\s+){0,2}?"
    r"(?:file|document|spreadsheet|table|\w*datei|\w*dokument|\w*tabelle)\s+(?:mit\s+)?$",
    re.IGNORECASE,
)
_NEW_FILE_QUOTED_NAME_RE = re.compile(
    rf"{_NEW_FILE_TARGET_PREFIX}[`\"']([^`\"'\n/\\]{{1,120}}\.{_NEW_FILE_EXTENSIONS_RE})[`\"']", re.IGNORECASE
)
_NEW_FILE_BARE_NAME_RE = re.compile(
    rf"{_NEW_FILE_TARGET_PREFIX}([^\W_][\w\-.]{{0,100}}\.{_NEW_FILE_EXTENSIONS_RE})\b", re.IGNORECASE
)
# Any file name — removed before the format-word scan so a source file's extension
# ("turn data.json into a file") doesn't pick the new file's format.
_ANY_FILE_NAME_RE = re.compile(rf"[`\"']?[\w\-. ]*\w\.{_NEW_FILE_EXTENSIONS_RE}\b[`\"']?", re.IGNORECASE)
_NEW_FILE_DEFAULT_EXTENSION = ".md"


def _resolve_chat_endpoint() -> str:
    """Return the chat role's api_base — the endpoint a preferred chat model must exist on."""
    try:
        provider = load_core_config().llm.get_role_provider("chat")
    except Exception as exc:
        raise ValueError(f"Failed to resolve chat endpoint from config: {exc}") from exc
    if not getattr(provider, "api_base", None):
        raise ValueError("No api_base configured for the chat role")
    return str(provider.api_base).rstrip("/")


# The UI checks both limits before sending (frontend/src/lib/chatLimits.ts).
MAX_MESSAGE_CHARS = 32000


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    user_id: str = Field(default="anonymous", max_length=128)
    language: str = Field(default="en", min_length=2, max_length=10)
    conversation_id: Optional[str] = Field(default=None, max_length=36)
    attachment_ids: List[str] = Field(default_factory=list, max_length=MAX_CHAT_ATTACHMENTS)
    document_ids: List[str] = Field(default_factory=list, max_length=MAX_CHAT_ATTACHMENTS)
    preferred_model: Optional[str] = Field(default=None, max_length=256)
    rag_enabled: Optional[bool] = None  # Per-message override; None = use stored user setting
    memory_enabled: Optional[bool] = None  # Per-message override; None = use stored user setting
    cognitive_memory_enabled: Optional[bool] = None  # Blend override; None = use the feature flag
    # Tools the user quick-disabled for *this* chat in the composer. Applied to this
    # inference only (never persisted to the user's saved settings).
    disabled_tools: List[str] = Field(default_factory=list, max_length=100)
    # Regenerate / Edit-and-resend: the persisted user message this turn replaces. It
    # and every later message are deleted, and the model's history is rewound to match.
    replace_from_message_id: Optional[int] = Field(default=None, ge=1)

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, v: str) -> str:
        if not _USER_ID_RE.match(v):
            raise ValueError("user_id contains invalid characters")
        return v

    @field_validator("message", mode="before")
    @classmethod
    def sanitize_message(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("language")
    @classmethod
    def validate_language(cls, v: str) -> str:
        if not _LANG_RE.match(v):
            raise ValueError("Invalid language code")
        return v.lower()


class ChatResponse(BaseModel):
    response: str
    metadata: Dict[str, Any]


def _request_language(user_settings: Dict[str, Any], request_body: ChatRequest) -> str:
    """Language source of truth: user settings → UI language sent by the client → "en"."""
    return user_settings.get("language") or request_body.language or "en"


def _resolve_request_attachments(
    request: Request,
    request_body: ChatRequest,
    effective_user_id: str,
) -> list[dict[str, Any]]:
    attachment_ids = request_body.attachment_ids or []
    if not attachment_ids:
        return []

    if not request_body.conversation_id:
        raise HTTPException(
            status_code=400,
            detail="attachment_ids require conversation_id",
        )

    attachment_store = getattr(request.app.state, "conversation_attachment_store", None)
    if attachment_store is None:
        raise HTTPException(status_code=500, detail="Attachment store unavailable")

    attachments = attachment_store.get_attachments_by_ids(
        request_body.conversation_id,
        attachment_ids,
    )
    if len(attachments) != len(attachment_ids):
        found_ids = {attachment["id"] for attachment in attachments}
        missing_ids = [attachment_id for attachment_id in attachment_ids if attachment_id not in found_ids]
        raise HTTPException(
            status_code=400,
            detail=f"Invalid attachment_ids for conversation: {', '.join(missing_ids)}",
        )

    if any(attachment.get("user_id") != effective_user_id for attachment in attachments):
        raise HTTPException(status_code=403, detail="Attachment does not belong to user")

    return attachments


def _resolve_workspace_documents(
    request: Request,
    request_body: ChatRequest,
    effective_user_id: str,
    attachments: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Resolve workspace document IDs to full document content."""
    explicit_document_ids = list(dict.fromkeys(request_body.document_ids or []))
    document_store = getattr(request.app.state, "workspace_document_store", None)
    if document_store is None:
        if explicit_document_ids:
            raise HTTPException(status_code=500, detail="Workspace document store unavailable")
        return []

    documents_by_id: dict[str, dict[str, Any]] = {}

    if explicit_document_ids:
        explicit_documents = document_store.get_documents_by_ids(
            user_id=effective_user_id,
            document_ids=explicit_document_ids,
        )
        if len(explicit_documents) != len(explicit_document_ids):
            found_ids = {doc["id"] for doc in explicit_documents}
            missing_ids = [doc_id for doc_id in explicit_document_ids if doc_id not in found_ids]
            raise HTTPException(
                status_code=400,
                detail=f"Invalid document_ids: {', '.join(missing_ids)}",
            )
        documents_by_id.update({doc["id"]: doc for doc in explicit_documents})

    inferred_document_ids = _infer_workspace_document_ids_from_message(
        message=request_body.message,
        user_id=effective_user_id,
        document_store=document_store,
    )

    if not inferred_document_ids and attachments:
        attachment_names: list[str] = []
        for attachment in attachments:
            original_name = str(attachment.get("original_name") or "").strip().lower()
            if not original_name or "." not in original_name:
                continue
            if original_name not in attachment_names:
                attachment_names.append(original_name)

        if attachment_names:
            available_documents = document_store.list_documents(user_id=effective_user_id, limit=200, offset=0)
            docs_by_filename = {
                str(doc.get("filename") or "").strip().lower(): doc["id"]
                for doc in available_documents
                if doc.get("filename")
            }
            for attachment_name in attachment_names:
                matched_id = docs_by_filename.get(attachment_name)
                if matched_id and matched_id not in inferred_document_ids:
                    inferred_document_ids.append(matched_id)

    # History is only a fallback for "edit it again"-style turns that name nothing; a
    # document the user explicitly attached this turn must not pull in an older one
    # (that would add unrequested content and make writeback ambiguous).
    if not inferred_document_ids and not explicit_document_ids:
        inferred_document_ids = _infer_workspace_document_ids_from_recent_conversation_context(
            request=request,
            request_body=request_body,
            user_id=effective_user_id,
            document_store=document_store,
        )

    for inferred_id in inferred_document_ids:
        if inferred_id in documents_by_id:
            continue
        inferred_doc = document_store.get_document(document_id=inferred_id, user_id=effective_user_id)
        if inferred_doc:
            documents_by_id[inferred_id] = inferred_doc

    ordered_ids = explicit_document_ids + [doc_id for doc_id in inferred_document_ids if doc_id not in explicit_document_ids]
    if not ordered_ids:
        return []

    return [documents_by_id[doc_id] for doc_id in ordered_ids if doc_id in documents_by_id]


def _infer_workspace_document_ids_from_recent_conversation_context(
    request: Request,
    request_body: ChatRequest,
    user_id: str,
    document_store: Any,
) -> list[str]:
    """Fallback: reuse the most recently used workspace document in the conversation.

    This supports iterative follow-up edits like "elaborate that part and save again"
    when users omit both filename and attachment selection in subsequent turns.
    """
    conversation_id = (request_body.conversation_id or "").strip()
    if not conversation_id:
        return []

    conversation_store = getattr(request.app.state, "conversation_store", None)
    if conversation_store is None or not hasattr(conversation_store, "get_messages"):
        return []

    try:
        messages = conversation_store.get_messages(conversation_id, limit=50, offset=0, latest=True)
    except Exception:
        return []

    for message in reversed(messages or []):
        metadata = message.get("metadata") or {}
        if not isinstance(metadata, dict):
            continue

        writeback = metadata.get("workspace_document_writeback") or {}
        if isinstance(writeback, dict):
            writeback_doc_id = writeback.get("document_id")
            if isinstance(writeback_doc_id, str) and writeback_doc_id:
                doc = document_store.get_document(document_id=writeback_doc_id, user_id=user_id)
                if doc:
                    return [writeback_doc_id]

        documents_used = metadata.get("documents_used") or []
        if isinstance(documents_used, list):
            used_ids = [entry.get("id") for entry in documents_used if isinstance(entry, dict)]
            # All of them: "compare it with the other one" needs both files again.
            still_there = [
                doc_id
                for doc_id in dict.fromkeys(used_ids)
                if isinstance(doc_id, str) and doc_id
                and document_store.get_document(document_id=doc_id, user_id=user_id)
            ]
            if still_there:
                return still_there

    return []


_HAS_POTENTIAL_DOC_REF_RE = re.compile(
    r"[0-9a-fA-F]{8}-"  # UUID fragment
    r"|[`\"'][^`\"'\n]{1,255}\.[a-zA-Z]{1,10}[`\"']"  # quoted filename.ext
    r"|\bworkspace\s+document\b"  # explicit phrase
    r"|[\w\-)]{1,100}\.[a-zA-Z]{2,10}\b",  # bare filename.ext (e.g. flatsplit.md)
    re.IGNORECASE,
)


def _infer_workspace_document_ids_from_message(
    message: str,
    user_id: str,
    document_store: Any,
) -> list[str]:
    text = (message or "").strip()
    if not text:
        return []

    # Fast exit: skip the DB query if no UUID, quoted filename, or explicit phrase found
    if not _HAS_POTENTIAL_DOC_REF_RE.search(text):
        return []

    documents = document_store.list_documents(user_id=user_id, limit=200, offset=0)
    if not documents:
        return []

    docs_by_id = {doc["id"].lower(): doc["id"] for doc in documents}
    docs_by_filename = {str(doc["filename"]).lower(): doc["id"] for doc in documents}

    inferred_ids: list[str] = []

    for raw_id in _WORKSPACE_DOC_ID_RE.findall(text):
        doc_id = docs_by_id.get(raw_id.lower())
        if doc_id and doc_id not in inferred_ids:
            inferred_ids.append(doc_id)

    quoted_candidates = [candidate.strip() for candidate in _WORKSPACE_DOC_FILENAME_QUOTED_RE.findall(text)]
    hinted_candidates = [candidate.strip() for candidate in _WORKSPACE_DOC_FILENAME_HINT_RE.findall(text)]
    for filename in quoted_candidates + hinted_candidates:
        if "." not in filename:
            continue
        doc_id = docs_by_filename.get(filename.lower())
        if doc_id and doc_id not in inferred_ids:
            inferred_ids.append(doc_id)

    text_folded = text.casefold()
    for filename, doc_id in docs_by_filename.items():
        if doc_id in inferred_ids:
            continue
        if "." not in filename:
            continue
        if re.search(rf"(?<!\w){re.escape(filename)}(?!\w)", text_folded, flags=re.IGNORECASE):
            inferred_ids.append(doc_id)

    return inferred_ids


def _serialize_loaded_memories(loaded_memory: Any) -> list[dict[str, Any]]:
    """Convert graph loaded_memory entries into frontend-safe metadata."""
    if not isinstance(loaded_memory, list):
        return []

    out: list[dict[str, Any]] = []
    for item in loaded_memory:
        if not isinstance(item, dict):
            continue
        metadata = item.get("metadata") or {}
        if not isinstance(metadata, dict):
            continue
        memory_id = metadata.get("memory_id")
        if not memory_id:
            continue
        out.append(
            {
                "memory_id": str(memory_id),
                "text": str(item.get("text") or ""),
                "user_rating": metadata.get("user_rating"),
                "importance_score": metadata.get("importance_score"),
                "is_related": bool(metadata.get("is_related", False)),
            }
        )
    return out


def _has_explicit_workspace_edit_intent(message: str) -> bool:
    text = (message or "").strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in _EXPLICIT_EDIT_INTENT_PATTERNS)


def _has_workspace_save_intent(message: str) -> bool:
    text = (message or "").strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in _WORKSPACE_SAVE_INTENT_PATTERNS)


def _has_new_file_hint(message: str) -> bool:
    """Cheap pre-gate: does the message plausibly ask to write something into a file?"""
    return bool(_NEW_FILE_HINT_RE.search((message or "").strip()))


def _has_new_file_intent(message: str) -> bool:
    """Regex fallback for the classifier's ``new_file`` label (stricter than the hint)."""
    text = (message or "").strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in _NEW_FILE_INTENT_PATTERNS)


def _names_an_existing_file(text: str, target: re.Match[str]) -> bool:
    if not _NAMING_WORD_RE.match(target.group(0)):
        return False
    existing = _EXISTING_FILE_RE.search(text[: target.start()])
    return existing is not None and not existing.group("into")


def _requested_new_file_spec(message: str) -> Dict[str, Any]:
    """Target name/format of a new-file request: ``{filename, extension, mime_type}``.

    An explicit ``name.ext`` in the message wins; otherwise the last format word
    mentioned picks the extension (default ``.md``). ``filename`` is None when the
    user named no file — the model then proposes one via its ``FILENAME:`` line.
    """
    text = unicodedata.normalize("NFC", message or "")
    filename: Optional[str] = None
    targets = [
        m
        for pattern in (_NEW_FILE_QUOTED_NAME_RE, _NEW_FILE_BARE_NAME_RE)
        for m in pattern.finditer(text)
        if not _names_an_existing_file(text, m)
    ]
    explicit = max(targets, key=lambda m: m.start()) if targets else None
    if explicit:
        filename = explicit.group(1).strip()
        extension = Path(filename).suffix.lower()
        if extension == ".yml":
            extension = ".yaml"
    else:
        extension = _NEW_FILE_DEFAULT_EXTENSION
        last_pos = -1
        format_text = _ANY_FILE_NAME_RE.sub(" ", text)
        for pattern, ext in _NEW_FILE_FORMAT_PATTERNS:
            for match in pattern.finditer(format_text):
                if match.start() > last_pos:
                    last_pos, extension = match.start(), ext
    if extension == ".markdown":
        extension = ".md"
    if extension not in TEXT_EXTENSIONS:
        extension = _NEW_FILE_DEFAULT_EXTENSION
    return {
        "filename": filename,
        "extension": extension,
        "mime_type": EXT_TO_MIME.get(extension, "text/plain"),
    }


def _should_check_workspace_intent(
    documents: List[Dict[str, Any]],
    attachments: List[Dict[str, Any]],
) -> bool:
    """Return True only when a workspace document or text-format attachment is in context."""
    if documents:
        return True
    return any(a.get("mime_type") in _WORKSPACE_MIME_TYPES for a in attachments)


def _writeback_eligible_documents(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Documents the model may write back to — text only.

    Images are immutable (never edited, never versioned), so a writeback must
    target exactly one *text* document. Used by both the sync and streaming chat
    paths to gate the writeback and pick the target document.
    """
    return [d for d in documents if not str(d.get("mime_type") or "").startswith("image/")]


def _writeback_ineligible_warning(eligible_count: int, language: str) -> Optional[str]:
    """User-facing warning when a save was requested but no single text doc applies.

    Returns None when exactly one eligible document is present (writeback proceeds).
    """
    if eligible_count == 1:
        return None
    key = "save_no_text_document" if eligible_count == 0 else "save_several_documents"
    return chat_message(key, language)


async def _classify_workspace_intent_llm(
    message: str,
    language: str = "en",
    document_open: bool = True,
) -> Dict[str, bool]:
    """Classify workspace intent via a direct HTTP call to the auxiliary LLM provider.

    Uses httpx directly rather than the LangChain chat model: more predictable for
    this single-shot classification and avoids the full LangChain stack overhead.
    Language-agnostic; falls back to regex patterns when the LLM call fails.
    """
    try:
        config = load_core_config()
        provider = config.llm.get_role_provider("auxiliary")
        api_base = str(provider.api_base or "").rstrip("/")
        model_name = config.llm.get_role_model_name("auxiliary", language)
        if not api_base:
            raise ValueError("Auxiliary LLM api_base not configured")
        safe_message = message.replace('"', '\\"')
        prompt = _INTENT_CLASSIFICATION_PROMPT.format(
            message=safe_message,
            context=_INTENT_CONTEXT_DOCUMENT_OPEN if document_open else _INTENT_CONTEXT_NO_DOCUMENT,
        )
        url = f"{api_base}/chat/completions"
        headers = {"Authorization": f"Bearer {provider.api_key or 'no-key'}"}
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            # Room for models that think even when asked not to: a tight cap is spent on
            # reasoning and returns empty content.
            "max_tokens": 512,
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await post_without_reasoning(client, url, payload=payload, headers=headers)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
            parsed = extract_json_object(strip_reasoning_blocks(choice["message"].get("content") or ""))
            if parsed and parsed.get("save") is not None:
                def _to_bool(v: Any) -> bool:
                    if isinstance(v, bool):
                        return v
                    if isinstance(v, str):
                        return v.strip().lower() in ("true", "yes", "1")
                    return bool(v)
                return {
                    "edit": _to_bool(parsed.get("edit", False)),
                    "save": _to_bool(parsed.get("save", False)),
                    "new_file": _to_bool(parsed.get("new_file", False)),
                }
            logger.warning(
                "Workspace intent classifier returned no usable JSON (finish_reason=%s), falling back to regex",
                choice.get("finish_reason"),
            )
    except Exception as exc:
        logger.warning("Workspace intent LLM classification failed, falling back to regex: %s", exc)
    return {
        "edit": _has_explicit_workspace_edit_intent(message),
        "save": _has_workspace_save_intent(message),
        "new_file": _has_new_file_intent(message),
    }


def _created_document_in_replaced_turns(
    request: Request,
    request_body: "ChatRequest",
    effective_user_id: str,
) -> Optional[Dict[str, Any]]:
    """Regenerate / edit-and-resend of a turn that created a document: that document.

    Without this, every regenerate of "save this as a file" would create another copy
    (``notes-2.md``, ``notes-3.md`` …) — the replaced turn's file is updated instead.
    Read-only: runs before ``_apply_rewind`` deletes the replaced messages.
    """
    target = _rewind_target(request, request_body)
    document_store = getattr(request.app.state, "workspace_document_store", None)
    if target is None or document_store is None:
        return None
    store, conversation_id, message_id = target
    try:
        rows = store.get_messages(conversation_id, limit=500, latest=True)
    except Exception:
        return None
    for row in rows or []:
        if row.get("role") != "assistant" or int(row.get("id") or 0) < message_id:
            continue
        writeback = (row.get("metadata") or {}).get("workspace_document_writeback") or {}
        if not isinstance(writeback, dict) or writeback.get("status") != "created":
            continue
        document_id = writeback.get("document_id")
        if isinstance(document_id, str) and document_id:
            doc = document_store.get_document(document_id=document_id, user_id=effective_user_id)
            if doc:
                return doc
    return None


async def _plan_workspace_writeback(
    request: Request,
    request_body: "ChatRequest",
    *,
    effective_user_id: str,
    documents: List[Dict[str, Any]],
    attachments: List[Dict[str, Any]],
    language: str,
) -> Dict[str, Any]:
    """Decide whether this turn writes a workspace document, and which.

    Shared by ``/chat`` and ``/chat/stream``. Returns
    ``{requested, mode, target_doc, new_file, warning}`` where ``mode`` is
    ``"update"`` (overwrite ``target_doc`` as a new version), ``"create"`` (a new
    document described by ``new_file``) or None (no writeback this turn).
    """
    plan: Dict[str, Any] = {
        "requested": False,
        "mode": None,
        "target_doc": None,
        "new_file": None,
        "warning": None,
    }
    message = request_body.message
    document_open = _should_check_workspace_intent(documents, attachments)
    if not (document_open or _has_new_file_hint(message)):
        return plan

    intent = await _classify_workspace_intent_llm(message, language, document_open)
    wants_new_file = bool(intent.get("new_file", False))
    wants_save = bool(intent.get("save", False))
    if not (wants_new_file or wants_save):
        return plan
    plan["requested"] = True
    eligible = _writeback_eligible_documents(documents)
    # "Save this as a file" with no document anywhere in context can only mean a new
    # file — the classifier may still label it save-only.
    if wants_save and not documents:
        wants_new_file = True
    new_file = _requested_new_file_spec(message) if wants_new_file else None

    replaced_doc = await asyncio.to_thread(
        _created_document_in_replaced_turns, request, request_body, effective_user_id
    )
    if replaced_doc is not None and _replaced_document_still_matches(replaced_doc, new_file):
        return {**plan, "mode": "update", "target_doc": replaced_doc}

    if new_file is not None:
        # "Save it as notes.md" when notes.md already exists: a new version of that
        # document (restorable), not a confusing notes-2.md.
        if new_file["filename"]:
            wanted = new_file["filename"].casefold()
            existing = next(
                (d for d in eligible if str(d.get("filename") or "").casefold() == wanted),
                None,
            )
            if existing is not None:
                return {**plan, "mode": "update", "target_doc": existing}
        return {**plan, "mode": "create", "new_file": new_file}

    # A writeback can only target exactly one text document.
    if len(eligible) == 1:
        return {**plan, "mode": "update", "target_doc": eligible[0]}
    return {**plan, "warning": _writeback_ineligible_warning(len(eligible), language)}


def _replaced_document_still_matches(doc: Dict[str, Any], new_file: Optional[Dict[str, Any]]) -> bool:
    """Whether a regenerated/edited turn should rewrite the document its original created.

    Not when the new request asks for another format or names a different file
    ("…as a markdown file" edited to "…as notes.csv") — that is a different file.
    """
    if new_file is None:
        return True
    filename = str(doc.get("filename") or "")
    if new_file["filename"]:
        return Path(new_file["filename"]).stem.casefold() == Path(filename).stem.casefold() and (
            Path(filename).suffix.lower() == new_file["extension"]
        )
    return Path(filename).suffix.lower() == new_file["extension"]


def _writeback_state_document(plan: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The ``workspace_writeback_document`` GraphState payload for a writeback plan."""
    if plan["mode"] == "update":
        doc = plan["target_doc"]
        return {
            "mode": "update",
            "id": doc["id"],
            "filename": doc["filename"],
            "mime_type": doc.get("mime_type", ""),
            "content_text": doc["content_text"],
            "version": doc["version"],
        }
    if plan["mode"] == "create":
        new_file = plan["new_file"]
        return {
            "mode": "create",
            "id": None,
            "filename": new_file["filename"],
            "extension": new_file["extension"],
            "mime_type": new_file["mime_type"],
        }
    return None


def _writeback_pending_event(plan: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``writeback_pending`` SSE payload — sent before any token so the UI goes compact."""
    if plan["mode"] == "update":
        doc = plan["target_doc"]
        return {
            "mode": "update",
            "document_id": doc["id"],
            "filename": doc["filename"],
            "version": doc["version"],
        }
    if plan["mode"] == "create":
        return {
            "mode": "create",
            "document_id": None,
            "filename": plan["new_file"]["filename"],
            "version": None,
        }
    return None


# Turn count at which the auto-generated title is upgraded once using the fuller
# conversation context (a turn = one user message).
TITLE_UPGRADE_TURNS = 3


def _sanitize_title(raw: str) -> str:
    """Clean an LLM-produced title: drop wrapper quotes/markdown/labels, clamp length."""
    if not raw:
        return ""
    # Drop a reasoning block some models inline into the content (<think>…</think>);
    # an unterminated/truncated block means we only got reasoning, so it collapses
    # to empty and no title is written.
    cleaned = strip_reasoning_blocks(raw)
    # First line only — models sometimes append an explanation on later lines.
    lines = cleaned.strip().splitlines()
    title = lines[0].strip() if lines else ""
    # Drop a leading "Title:" / "Title -" label.
    title = re.sub(r"^\s*title\s*[:\-]\s*", "", title, flags=re.IGNORECASE)
    # Remove markdown emphasis / code markers anywhere (never valid in a title),
    # so wrappers like *a* b collapse cleanly rather than leaving a stray marker.
    title = title.replace("*", "").replace("`", "")
    # Strip surrounding quotes / leftover markers / whitespace.
    title = title.strip(" \t\"'_#")
    # Collapse internal whitespace.
    title = re.sub(r"\s+", " ", title).strip()
    # Clamp to a sane length (≤8 words, ≤60 chars).
    words = title.split(" ")
    if len(words) > 8:
        title = " ".join(words[:8])
    if len(title) > 60:
        title = title[:60].rstrip()
    # Drop trailing punctuation.
    return title.rstrip(" .,;:!?-–—").strip()


async def maybe_generate_conversation_title(
    conversation_id: str,
    user_id: str,
    conv_store,
) -> None:
    """Generate or upgrade a conversation title via the auxiliary model. Fails silently.

    Two self-gating stages keyed on ``metadata.title_stage`` so the title stays stable:
      • Stage 1 — after the first exchange, a concise topic title.
      • Stage 2 — once at ``TITLE_UPGRADE_TURNS`` turns, re-summarized from the fuller
        context.
    Never overwrites a manually-renamed title (``title_source == "user"``); the
    ``set_auto_title`` write enforces both that lock and stage monotonicity, so this
    function is safe to schedule on every turn (after a title is final it does a single
    cheap read and returns). Pre-provenance (legacy) conversations already past the
    upgrade window are also left untouched.
    """
    try:
        # Store calls are blocking psycopg; offload so the title task (run via
        # asyncio.create_task on the streaming path) never stalls the event loop.
        conv = await asyncio.to_thread(conv_store.get_conversation, conversation_id, user_id)
        if not conv:
            return
        metadata = conv.get("metadata") or {}
        if metadata.get("title_source") == "user":
            return
        try:
            current_stage = int(metadata.get("title_stage") or 0)
        except (TypeError, ValueError):
            current_stage = 0
        if current_stage >= 2:
            return

        msgs = await asyncio.to_thread(
            conv_store.get_messages, conversation_id, limit=TITLE_UPGRADE_TURNS * 2 + 2
        )
        convo = [m for m in msgs if m.get("role") in ("user", "assistant")]
        turns = sum(1 for m in convo if m.get("role") == "user")

        if current_stage < 1 and turns >= 1:
            target_stage = 1
        elif current_stage < 2 and turns >= TITLE_UPGRADE_TURNS:
            target_stage = 2
        else:
            return

        config = load_core_config()
        provider = config.llm.get_role_provider("auxiliary")
        api_base = str(provider.api_base or "").rstrip("/")
        if not api_base:
            return
        model_name = config.llm.get_role_model_name("auxiliary", "en")

        if target_stage == 1:
            first_user = next((str(m.get("content", "")) for m in convo if m.get("role") == "user"), "")
            first_assistant = next(
                (str(m.get("content", "")) for m in convo if m.get("role") == "assistant"), ""
            )
            prompt = (
                "Generate a short title (maximum 6 words, no punctuation) that captures "
                "the topic of this conversation. Output ONLY the title.\n\n"
                f"User: {first_user[:300]}\n"
                f"Assistant: {first_assistant[:200]}"
            )
        else:
            transcript = "\n".join(
                f"{'User' if m.get('role') == 'user' else 'Assistant'}: {str(m.get('content', ''))[:200]}"
                for m in convo[: TITLE_UPGRADE_TURNS * 2]
            )
            prompt = (
                "Summarize what this conversation is about as a short title "
                "(max 6 words, no punctuation, no quotes). Output ONLY the title.\n\n"
                f"{transcript}"
            )

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await post_without_reasoning(
                client,
                f"{api_base}/chat/completions",
                payload={
                    "model": model_name,
                    # Room for models that think even when asked not to: a tight cap is
                    # spent on reasoning and leaves `content` empty.
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
                headers={"Authorization": f"Bearer {provider.api_key or 'no-key'}"},
            )
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
            title = _sanitize_title(choice["message"].get("content") or "")
            if not title:
                logger.warning(
                    "Auto-title: model returned no usable title (finish_reason=%s)",
                    choice.get("finish_reason"),
                )
            else:
                await asyncio.to_thread(
                    conv_store.set_auto_title, conversation_id, user_id, title, stage=target_stage
                )
                logger.debug(
                    "Auto-title (stage %s) for conversation %s: %s",
                    target_stage,
                    conversation_id,
                    title,
                )
    except Exception as exc:
        logger.warning(
            "Auto-title generation failed (non-critical): %s", str(exc) or type(exc).__name__
        )


def _extract_writeback_summary(content: str) -> Optional[str]:
    """Extract the SUMMARY: section from a structured writeback response."""
    m = re.search(
        r"^\s*SUMMARY:[ \t]*\n?(.*?)(?:\n\s*DOCUMENT:|\Z)",
        (content or "").strip(),
        flags=re.DOTALL | re.MULTILINE,
    )
    if m:
        return m.group(1).strip() or None
    return None


def _build_writeback_chat_message(
    writeback: Dict[str, Any],
    assistant_content: str,
    language: str = "en",
) -> str:
    """Compose the clean chat message shown/persisted after a successful writeback.

    Replaces the raw FILENAME:/SUMMARY:/DOCUMENT: blob with a concise confirmation plus
    the model's SUMMARY text (when present). Both the sync path and the streamed
    `writeback` SSE payload use this so the visible bubble matches what is stored.
    """
    german = str(language or "en").lower().startswith("de")
    wb_filename = writeback.get("filename", "document")
    summary = _extract_writeback_summary(assistant_content)
    summary_line = f"\n\n{summary}" if summary else ""
    if writeback.get("status") == "created":
        if german:
            return f"`{wb_filename}` im Workspace erstellt.{summary_line}"
        return f"Created `{wb_filename}` in your workspace.{summary_line}"
    wb_version = writeback.get("version")
    wb_prev = (int(wb_version) - 1) if isinstance(wb_version, int) else "?"
    if german:
        return (
            f"`{wb_filename}` als Version {wb_version} gespeichert (vorher v{wb_prev}).{summary_line}\n\n"
            "Frühere Versionen kannst du im Verlauf-Tab der Seitenleiste ansehen und wiederherstellen."
        )
    return (
        f"Saved `{wb_filename}` as version {wb_version} (previously v{wb_prev}).{summary_line}\n\n"
        "You can view and restore previous versions in the sidebar History tab."
    )


def _documents_used_after_writeback(
    documents_used: List[Dict[str, Any]],
    writeback: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """After a save/create, the turn's document is the one written (at its new version)."""
    if not writeback or writeback.get("status") not in ("saved", "created"):
        return documents_used
    return [
        {
            "id": writeback["document_id"],
            "filename": writeback["filename"],
            "version": writeback["version"],
        }
    ]


_WRITEBACK_SECTION_RE = re.compile(r"^\s*(?:SUMMARY|DOCUMENT):", re.MULTILINE)


def _extract_writeback_filename(content: str) -> Optional[str]:
    """The ``FILENAME:`` value of a create-mode response (same line or the next one).

    Only the header before ``SUMMARY:``/``DOCUMENT:`` is searched, so a "FILENAME:"
    inside the document body is never mistaken for it.
    """
    text = (content or "").strip()
    section = _WRITEBACK_SECTION_RE.search(text)
    head = text[: section.start()] if section else text[:500]
    match = re.search(r"^\s*FILENAME:[ \t]*(.*)$", head, flags=re.MULTILINE)
    if not match:
        return None
    value = match.group(1).strip()
    if not value:
        rest = head[match.end():].strip().splitlines()
        value = rest[0].strip() if rest else ""
    value = value.strip("`'\"* ")
    return value or None


def _extract_document_section(text: str) -> Optional[str]:
    """Everything after the ``DOCUMENT:`` marker (content may start on the same line),
    with a single fence wrapping the whole body unwrapped. None when there is no marker."""
    doc_match = re.search(r"^\s*DOCUMENT:[ \t]*\n?(.*)", text, flags=re.DOTALL | re.MULTILINE)
    if not doc_match:
        return None
    body = doc_match.group(1).strip()
    fenced = re.fullmatch(r"```[\w+-]*[ \t]*\n(.*?)\n?```", body, flags=re.DOTALL)
    if fenced and "```" not in fenced.group(1):
        body = fenced.group(1).strip()
    return body


def _extract_create_document_body(content: str) -> str:
    """The file content of a create-mode response.

    Primary path: everything after ``DOCUMENT:``. When the model ignored the format,
    keep the whole answer minus any ``FILENAME:``/``SUMMARY:`` header — unlike the
    update path, never cut it down to the first code fence, which would drop most of
    a mixed prose + code answer.
    """
    text = (content or "").strip()
    if not text:
        return ""
    body = _extract_document_section(text)
    if body is not None:
        return body
    text = re.sub(r"\A\s*FILENAME:[^\n]*\n+", "", text)
    text = re.sub(r"\A\s*SUMMARY:[ \t]*\n?", "", text)
    return text.strip()


def _normalize_workspace_writeback_content(content: str) -> str:
    text = (content or "").strip()
    if not text:
        return ""

    # Structured SUMMARY:/DOCUMENT: format (primary path for new writeback mode)
    body = _extract_document_section(text)
    if body is not None:
        return body

    # re.search instead of re.fullmatch so preamble prose before the fence is handled
    fenced_match = re.search(r"```(?:[a-zA-Z0-9_-]*)?\n?(.*?)\n?```", text, flags=re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()

    # Strip common single-line LLM preamble before the actual document content (EN + DE)
    _preamble_re = re.compile(
        r"^(?:"
        # English
        r"here\s+(?:is|are)\s+(?:the\s+)?(?:improved|revised|updated|rewritten|enhanced|polished|corrected)"
        r"\s+(?:document|version|content|text)[:\s]*"
        r"|i(?:'ve|\s+have)\s+(?:improved|revised|updated|rewritten|enhanced|corrected)[^.]*\.\s*"
        r"|(?:improved|revised|updated|rewritten|enhanced|corrected)\s+(?:version|document|content)[:\s]*"
        # German
        r"|hier\s+(?:ist|sind)\s+(?:das|die|der)\s+(?:verbesserte|überarbeitete|aktualisierte|korrigierte|optimierte)"
        r"\s+(?:dokument|version|text|inhalt)[:\s]*"
        r"|ich\s+habe\s+(?:das|die|den)[^.]*(?:verbessert|überarbeitet|aktualisiert|korrigiert)[^.]*\.\s*"
        r"|(?:verbesserte|überarbeitete|aktualisierte|korrigierte|optimierte)\s+(?:version|dokument|text|inhalt)[:\s]*"
        r")\n+",
        re.IGNORECASE,
    )
    text = _preamble_re.sub("", text, count=1)
    return text.strip()


def _get_user_workspace_file_manager(request: Request) -> UserWorkspaceFileManager:
    manager = getattr(request.app.state, "user_workspace_file_manager", None)
    if manager is None:
        raise HTTPException(status_code=500, detail="Workspace file manager unavailable")
    return manager


def _write_response_back_to_workspace_document(
    request: Request,
    *,
    effective_user_id: str,
    document: dict[str, Any],
    content_text: str,
    expected_version: Optional[int] = None,
) -> dict[str, Any]:
    document_store = getattr(request.app.state, "workspace_document_store", None)
    if document_store is None:
        raise HTTPException(status_code=500, detail="Workspace document store unavailable")

    file_manager = _get_user_workspace_file_manager(request)
    normalized_content = _normalize_workspace_writeback_content(content_text)
    if not normalized_content:
        raise HTTPException(status_code=400, detail="Refusing to save empty workspace document content")

    try:
        updated_document = document_store.update_document_content(
            document_id=str(document["id"]),
            user_id=effective_user_id,
            content_text=normalized_content,
            size_bytes=len(normalized_content.encode("utf-8")),
            sha256=hashlib.sha256(normalized_content.encode("utf-8")).hexdigest(),
            expected_version=expected_version,
            source="assistant",
        )
        # Only touch the file on disk once the DB write (and its version check) wins,
        # so a stale-version conflict cannot leave the file ahead of the record.
        if updated_document:
            file_manager.update_document_file(
                user_id=effective_user_id,
                document_id=str(document["id"]),
                stored_path=str(document["stored_path"]),
                content=normalized_content.encode("utf-8"),
            )
    except WorkspaceVersionConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Document changed during generation (now at version {exc.current_version}).",
        ) from exc
    except WorkspaceValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not updated_document:
        raise HTTPException(status_code=404, detail="Workspace document not found for writeback")

    return {
        "status": "saved",
        "document_id": updated_document["id"],
        "filename": updated_document["filename"],
        "version": updated_document["version"],
        "size_bytes": updated_document["size_bytes"],
    }


def _resolve_new_document_filename(
    document_store: Any,
    *,
    user_id: str,
    requested_name: Optional[str],
    extension: str,
) -> str:
    """A safe, unused filename with the planned extension.

    Cleaned like an uploaded name, the extension forced to the requested format, and
    de-duplicated against the user's documents (``notes.md`` → ``notes-2.md``).
    """
    raw = Path(requested_name or "").name.strip()
    suffix = Path(raw).suffix.lower()
    stem = raw[: -len(suffix)] if suffix in TEXT_EXTENSIONS else raw
    if not stem:
        stem = f"note-{datetime.now(timezone.utc):%Y-%m-%d}"
    name = clean_filename(f"{stem[:80].strip(' ._-')}{extension}", default=f"note{extension}")
    return unused_filename(document_store, user_id=user_id, filename=name)


def _create_workspace_document_from_response(
    request: Request,
    *,
    effective_user_id: str,
    new_file: Dict[str, Any],
    content_text: str,
) -> dict[str, Any]:
    """Store a create-mode response as a new workspace document (version 1, 'assistant')."""
    document_store = getattr(request.app.state, "workspace_document_store", None)
    if document_store is None:
        raise HTTPException(status_code=500, detail="Workspace document store unavailable")
    file_manager = _get_user_workspace_file_manager(request)

    body = _extract_create_document_body(content_text)
    if not body:
        raise HTTPException(status_code=400, detail="Refusing to create an empty workspace document")
    data = body.encode("utf-8")
    if len(data) > WORKSPACE_MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Generated document exceeds the workspace file size limit")

    extension = str(new_file.get("extension") or ".md")
    filename = _resolve_new_document_filename(
        document_store,
        user_id=effective_user_id,
        requested_name=new_file.get("filename") or _extract_writeback_filename(content_text),
        extension=extension,
    )
    document_id = str(uuid.uuid4())
    try:
        stored = file_manager.store_document_file(
            user_id=effective_user_id,
            document_id=document_id,
            filename=filename,
            content=data,
        )
    except WorkspaceValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        created = document_store.create_document(
            document_id=document_id,
            user_id=effective_user_id,
            filename=filename,
            stored_path=str(stored["stored_path"]),
            mime_type=str(new_file.get("mime_type") or EXT_TO_MIME.get(extension, "text/plain")),
            size_bytes=int(stored["size_bytes"]),
            sha256=str(stored["sha256"]),
            content_text=body,
            source="assistant",
        )
    except Exception:
        # No orphaned file on disk when the record could not be written.
        try:
            Path(str(stored["stored_path"])).unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return {
        "status": "created",
        "document_id": created["id"],
        "filename": created["filename"],
        "version": created["version"],
        "size_bytes": created["size_bytes"],
        "mime_type": created["mime_type"],
    }


def _apply_workspace_writeback(
    request: Request,
    *,
    effective_user_id: str,
    plan: Dict[str, Any],
    content_text: str,
    finish_reason: Optional[str],
    language: str,
) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Run the planned save/create for a finished answer. Returns ``(result, warning)``.

    ``result`` is the ``workspace_document_writeback`` metadata (``saved``/``created``,
    or ``conflict`` when the document changed during generation) or None; ``warning``
    is a user-facing message when nothing was written. A truncated answer
    (``finish_reason == "length"``) is never written — it would save a cut-off file.
    """
    mode = plan.get("mode")
    if mode is None:
        return None, None
    if finish_reason == "length":
        return None, chat_message("save_truncated", language)
    if mode == "create":
        try:
            return (
                _create_workspace_document_from_response(
                    request,
                    effective_user_id=effective_user_id,
                    new_file=plan["new_file"],
                    content_text=content_text,
                ),
                None,
            )
        except HTTPException as exc:
            logger.warning("workspace create failed: %s", exc.detail)
        except Exception as exc:
            logger.warning("workspace create unexpected error: %s", exc)
        return None, chat_message("create_failed", language)

    target_doc = plan["target_doc"]
    try:
        return (
            _write_response_back_to_workspace_document(
                request,
                effective_user_id=effective_user_id,
                document=target_doc,
                content_text=content_text,
                expected_version=target_doc.get("version"),
            ),
            None,
        )
    except HTTPException as exc:
        logger.warning("workspace writeback failed: %s", exc.detail)
        if exc.status_code == 409:
            return (
                {
                    "status": "conflict",
                    "document_id": target_doc["id"],
                    "filename": target_doc["filename"],
                },
                chat_message("save_conflict", language),
            )
    except Exception as exc:
        logger.warning("workspace writeback unexpected error: %s", exc)
    return None, chat_message("save_failed", language)


def _resolve_memory_enabled(request_body: ChatRequest, user_settings: Dict[str, Any]) -> bool:
    """Whether this turn uses memory: the request decides, else the stored setting (on by default)."""
    if request_body.memory_enabled is not None:
        return request_body.memory_enabled
    preferences = user_settings.get("analytics_preferences") or {}
    return preferences.get("memory_enabled") is not False


def _get_cached_settings(user_id: str, settings_store: SettingsStore) -> Dict[str, Any]:
    """Load user settings with cache (5min TTL).

    Returns a copy: callers adjust the settings per request (validated preferred model,
    RAG/tool overlays), which must never leak into the shared cache entry.
    """
    now = time.time()
    
    # Check cache
    if user_id in _settings_cache:
        settings, timestamp = _settings_cache[user_id]
        if now - timestamp < _SETTINGS_CACHE_TTL:
            return dict(settings)
    
    # Cache miss or expired - load from DB
    settings = settings_store.get_user_settings(user_id)
    if settings is None:
        # Return defaults
        settings = {
            "tool_toggles": {},
            "rag_config": {"collection": "", "top_k": 5, "enabled": True},
            "preferred_model": None,
            "theme": "auto",
            "language": None,
        }
    
    # Cache it
    _settings_cache[user_id] = (settings, now)
    return dict(settings)


def _resolve_allowed_tools(request: Request, current_user: CurrentUser) -> Optional[List[str]]:
    """Resolve the role's tool allowlist for server-side enforcement in the graph.

    Returns ``None`` (no restriction) for administrators or when no role-tool store
    is wired (defensive — some unit/dev setups). For other roles returns the stored
    allowlist, or ``[]`` (block all) when the role has no row — fail-closed.
    """
    if current_user.role == ADMIN_ROLE:
        return None
    store = getattr(request.app.state, "role_tool_store", None)
    if store is None:
        return None
    allowed = store.get_allowed_tools(current_user.role)
    return allowed if allowed is not None else []


def _clear_invalid_chat_model_preference(
    user_id: str,
    settings_store: SettingsStore,
    user_settings: Dict[str, Any],
) -> None:
    """Remove a stale chat-model override after endpoint validation rejects it."""
    preferred_models = dict(user_settings.get("preferred_models") or {})
    preferred_models.pop("chat", None)

    updated_settings = settings_store.upsert_user_settings(
        user_id=user_id,
        tool_toggles=user_settings.get("tool_toggles") or {},
        rag_config=user_settings.get("rag_config") or {"collection": "", "top_k": 5},
        analytics_preferences=user_settings.get("analytics_preferences") or {},
        preferred_model=None,
        preferred_models=preferred_models,
        theme=user_settings.get("theme") or "auto",
        display_sidebar_visible=bool(user_settings.get("display_sidebar_visible", True)),
        display_compact_mode=bool(user_settings.get("display_compact_mode", False)),
        language=user_settings.get("language"),
        notifications_enabled=bool(user_settings.get("notifications_enabled", True)),
        notifications_sound=bool(user_settings.get("notifications_sound", True)),
    )
    _settings_cache[user_id] = (updated_settings, time.time())


def _get_latest_llm_capability_probes(request: Request) -> list[dict[str, Any]]:
    """Load latest persisted probe results grouped by provider.

    Returns most recent rows for provider+model pairs for the active profile.
    """
    probe_store = getattr(request.app.state, "llm_capability_probe_store", None)
    if probe_store is None:
        return []

    profile_id = ACTIVE_PROFILE_ID or PROFILE_ID
    try:
        rows = probe_store.list_probe_results(profile_id=profile_id, limit=100)
    except Exception as exc:
        logger.warning("Failed to load LLM capability probes", extra={"error": str(exc)})
        return []

    latest_by_model: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        provider_id = str(row.get("provider_id") or "").strip()
        model_name = str(row.get("model_name") or "").strip()
        key = (provider_id, model_name)
        if not provider_id or not model_name or key in latest_by_model:
            continue
        latest_by_model[key] = {
            "provider_id": provider_id,
            "model_name": model_name,
            "configured_tool_calling_mode": row.get("configured_tool_calling_mode"),
            "supports_bind_tools": row.get("supports_bind_tools"),
            "supports_tool_schema": row.get("supports_tool_schema"),
            "capability_mismatch": bool(row.get("capability_mismatch", False)),
            "status": row.get("status"),
            "error_message": row.get("error_message"),
            "probed_at": row.get("probed_at"),
            # Forwarded so the compression node can resolve the real context window
            # (kept in sync with the per-model window the /api/system-config ring uses).
            "context_window_tokens": (row.get("metadata") or {}).get("context_window_tokens"),
        }

    return list(latest_by_model.values())


async def _validate_preferred_model(
    model_name: Optional[str], language: str = "en"
) -> tuple[Optional[str], Optional[str]]:
    """Check a preferred chat model against the chat endpoint's ``/models`` list.

    IDs are compared verbatim — they are the endpoint's own IDs. Returns
    (validated_model, warning); fails open when the endpoint can't be reached.
    """
    if not model_name or not str(model_name).strip():
        return None, None
    requested = normalize_model_id(model_name)

    async def _fetch_models(base: str) -> list[str]:
        api_key = load_core_config().llm.get_role_provider("chat").api_key
        headers = {"Authorization": f"Bearer {api_key or 'no-key'}"}
        async with httpx.AsyncClient(timeout=3.0, headers=headers) as client:
            resp = await client.get(f"{base}/models")
            resp.raise_for_status()
            return [m.get("id") for m in resp.json().get("data", []) if m.get("id")]

    try:
        base = _resolve_chat_endpoint()
        cached = _MODEL_LIST_CACHE.get(base)
        if cached is not None and time.monotonic() - cached[0] < _MODEL_LIST_CACHE_TTL:
            available_models = cached[1]
        else:
            available_models = await MODEL_VALIDATION_CIRCUIT_BREAKER.call(_fetch_models, base)
            _MODEL_LIST_CACHE[base] = (time.monotonic(), available_models)
        if requested in available_models:
            return requested, None

        logger.warning("Preferred model '%s' not found at configured LLM endpoint. Using default.", requested)
        return None, chat_message("model_not_found", language, model=requested)
    except CircuitBreakerOpenError as exc:
        logger.warning("Model validation circuit breaker open: %s", exc)
        # Fail open: do not block request flow when model endpoint is flaky.
        return requested, None
    except Exception as e:
        logger.error(f"Failed to validate model against OpenAI-compatible endpoint: {e}")
        # Fail open - assume model is valid if we can't reach endpoint
        return requested, None


def _require_conversation_ownership(request: Request, conversation_id: Optional[str], user_id: str) -> None:
    """Reject a request whose conversation_id is not owned by the authenticated user.

    A provided conversation_id becomes the LangGraph checkpoint thread (its history is
    merged into the prompt) and the persistence target, so it must belong to the caller —
    otherwise another user's history could be read or written via a known conversation id.
    Empty/absent ids are ephemeral and allowed.
    """
    cid = (conversation_id or "").strip()
    if not cid:
        return
    store = getattr(request.app.state, "conversation_store", None)
    if store is None:
        return
    if store.get_conversation(cid, user_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")


def _rewind_target(request: Request, request_body: "ChatRequest") -> tuple[Any, str, int] | None:
    message_id = request_body.replace_from_message_id
    conversation_id = (request_body.conversation_id or "").strip()
    if not message_id or not conversation_id:
        return None
    store = getattr(request.app.state, "conversation_store", None)
    if store is None or not hasattr(store, "delete_messages_from"):
        return None
    return store, conversation_id, int(message_id)


def _plan_rewind(request: Request, request_body: "ChatRequest") -> int:
    """``replace_from_message_id``: how many user turns the replacement removes — sent
    to LangGraph (``rewind_user_turns``) so the checkpointed history rewinds in step.
    Read-only; the caller already verified conversation ownership."""
    target = _rewind_target(request, request_body)
    if target is None:
        return 0
    store, conversation_id, message_id = target
    if hasattr(store, "count_user_messages_from"):
        return int(store.count_user_messages_from(conversation_id, message_id) or 0)
    rows = store.get_messages(conversation_id, limit=500, latest=True)
    if not any(r.get("id") == message_id for r in rows):
        return 0
    return sum(1 for r in rows if r.get("role") == "user" and int(r.get("id") or 0) >= message_id)


def _interrupted_answer(request: Request, request_body: "ChatRequest") -> Optional[str]:
    """The visible part of the previous answer when that turn was stopped or failed ("" if
    nothing had arrived yet), else None. LangGraph's history only has the question."""
    conversation_id = (request_body.conversation_id or "").strip()
    store = getattr(request.app.state, "conversation_store", None)
    if not conversation_id or store is None:
        return None
    replaced_from = request_body.replace_from_message_id
    rows = store.get_messages(conversation_id, limit=500 if replaced_from else 1, latest=True)
    if replaced_from:
        rows = [r for r in rows if int(r.get("id") or 0) < replaced_from]
    if not rows:
        return None
    last = rows[-1]
    if last.get("role") == "user":
        return ""
    if last.get("role") == "assistant" and (last.get("metadata") or {}).get("stopped"):
        return str(last.get("content") or "")
    return None


def _apply_rewind(request: Request, request_body: "ChatRequest") -> None:
    """Delete the replaced message and everything after it. Called only once LangGraph
    has accepted the turn, so a request that fails up front leaves history intact."""
    target = _rewind_target(request, request_body)
    if target is None:
        return
    store, conversation_id, message_id = target
    try:
        store.delete_messages_from(conversation_id, message_id)
    except Exception as exc:  # noqa: BLE001 — the new turn still runs; old rows stay visible
        logger.warning("Failed to delete replaced messages in %s: %s", conversation_id, exc)


@router.post("/chat", response_model=ChatResponse)
@limiter.limit("30/minute")
async def chat(
    request: Request,
    request_body: ChatRequest,
    background_tasks: BackgroundTasks,
    current_user: CurrentUser = Depends(resolve_current_user),
) -> ChatResponse:
    """Route a chat request to the LangGraph container."""
    start_time = time.time()
    effective_user_id = current_user.user_id
    _require_conversation_ownership(request, request_body.conversation_id, effective_user_id)

    # Load user settings (with cache)
    settings_store = getattr(request.app.state, "settings_store", None)
    user_settings = {}
    model_warning = None
    
    if settings_store:
        user_settings = _get_cached_settings(effective_user_id, settings_store)
        
        # Validate preferred model if set
        if user_settings.get("preferred_model"):
            validated_model, warning = await _validate_preferred_model(
                user_settings["preferred_model"], _request_language(user_settings, request_body)
            )
            if warning:
                model_warning = warning
            if warning and validated_model is None:
                try:
                    _clear_invalid_chat_model_preference(effective_user_id, settings_store, user_settings)
                except Exception as exc:
                    logger.warning("Failed to clear invalid preferred model override: %s", exc)
            # Update settings with validated model (or None if invalid)
            user_settings["preferred_model"] = validated_model
    
    # Per-message RAG toggle: merge into user_settings before forwarding to LangGraph
    if request_body.rag_enabled is not None:
        user_settings = dict(user_settings)
        rag_cfg = dict(user_settings.get("rag_config") or {})
        rag_cfg["enabled"] = request_body.rag_enabled
        user_settings["rag_config"] = rag_cfg

    # Per-chat quick-disabled tools: overlay onto tool_toggles for THIS inference only
    # (the role gate still runs first; this never re-enables a disallowed tool, and is
    # never persisted to the user's saved settings).
    if request_body.disabled_tools:
        user_settings = dict(user_settings)
        toggles = dict(user_settings.get("tool_toggles") or {})
        for tool_id in request_body.disabled_tools:
            toggles[tool_id] = False
        user_settings["tool_toggles"] = toggles

    effective_language = _request_language(user_settings, request_body)
    attachments = _resolve_request_attachments(request, request_body, effective_user_id)
    documents = _resolve_workspace_documents(request, request_body, effective_user_id, attachments=attachments)
    writeback_plan = await _plan_workspace_writeback(
        request,
        request_body,
        effective_user_id=effective_user_id,
        documents=documents,
        attachments=attachments,
        language=effective_language,
    )
    llm_capability_probes = _get_latest_llm_capability_probes(request)
    rewind_user_turns = _plan_rewind(request, request_body)
    interrupted_answer = await asyncio.to_thread(_interrupted_answer, request, request_body)
    state = {
        "messages": [{"role": "user", "content": request_body.message}],
        "user_id": effective_user_id,
        "language": effective_language,
        "user_settings": user_settings,  # Forward settings to LangGraph
        "allowed_tools": _resolve_allowed_tools(request, current_user),  # role tool gate (None = all)
        "llm_capability_probes": llm_capability_probes,
        **({"session_id": request_body.conversation_id} if request_body.conversation_id else {}),
        "rewind_user_turns": rewind_user_turns,
        "interrupted_answer": interrupted_answer,
        "attachments": [
            {
                "id": attachment["id"],
                "original_name": attachment["original_name"],
                "mime_type": attachment["mime_type"],
                "size_bytes": attachment["size_bytes"],
                "extracted_text": attachment["extracted_text"],
                "stored_path": attachment.get("stored_path", ""),
            }
            for attachment in attachments
        ],
        "workspace_documents": [
            {
                "id": doc["id"],
                "filename": doc["filename"],
                "stored_path": doc["stored_path"],
                "mime_type": doc["mime_type"],
                "size_bytes": doc["size_bytes"],
                "version": doc["version"],
                "content_text": doc["content_text"],
            }
            for doc in documents
        ],
        "workspace_writeback_requested": writeback_plan["requested"],
        "workspace_writeback_document": _writeback_state_document(writeback_plan),
        "memory_enabled": _resolve_memory_enabled(request_body, user_settings),
        # None = let node_load_memory fall back to the cognitive_memory_enabled feature flag.
        "cognitive_memory_enabled": request_body.cognitive_memory_enabled,
    }

    logger.info(f"Routing chat request to {LANGGRAPH_URL}/invoke", extra={
        "user_id": effective_user_id,
        "message_length": len(request_body.message),
        "language": effective_language,
        "has_preferred_model": bool(user_settings.get("preferred_model")),
        "probe_result_count": len(llm_capability_probes),
        "attachment_count": len(attachments),
        "document_count": len(documents),
    })

    result: dict[str, Any] = {}
    try:
        headers: Dict[str, str] = {}

        async def _invoke_langgraph() -> dict[str, Any]:
            async with httpx.AsyncClient(timeout=900.0) as client:
                response = await client.post(f"{LANGGRAPH_URL}/invoke", json=state, headers=headers)
                response.raise_for_status()
                return response.json()

        result = await LANGGRAPH_CIRCUIT_BREAKER.call(_invoke_langgraph)
        if rewind_user_turns:
            await asyncio.to_thread(_apply_rewind, request, request_body)
    except CircuitBreakerOpenError as exc:
        logger.error("LangGraph circuit breaker open: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="LangGraph temporarily unavailable (circuit breaker open). Please retry shortly.",
        ) from exc
    except httpx.RequestError as exc:
        logger.error(f"LangGraph HTTP request failed: {exc}", exc_info=True)
        raise HTTPException(status_code=502, detail=f"LangGraph request failed: {str(exc)}") from exc
    except httpx.HTTPStatusError as exc:
        logger.error(f"LangGraph HTTP error {exc.response.status_code}: {exc.response.text}", exc_info=True)
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"LangGraph error: {exc.response.text}",
        ) from exc
    except Exception as exc:
        logger.error(f"Unexpected error calling LangGraph: {exc}", exc_info=True)
        raise HTTPException(status_code=502, detail=f"Unexpected error: {str(exc)}") from exc

    messages = result.get("messages", [])
    assistant_msg = _extract_assistant_message(messages)

    tokens_used = result.get("tokens_used", 0)
    input_tokens = result.get("input_tokens", 0)
    output_tokens = result.get("output_tokens", 0)
    provider_used = result.get("provider_used", "unknown")
    model_used = result.get("model_used", "unknown")
    raw_profile_id = result.get("profile_id")
    profile_id = raw_profile_id or ACTIVE_PROFILE_ID
    if raw_profile_id and raw_profile_id != ACTIVE_PROFILE_ID:
        logger.warning(
            "Profile ID mismatch between adapter and LangGraph response",
            extra={
                "active_profile_id": ACTIVE_PROFILE_ID,
                "reported_profile_id": raw_profile_id,
                "profile_name": PROFILE_ID,
            },
        )
        track_profile_id_mismatch(
            profile_name=PROFILE_ID,
            active_profile_id=ACTIVE_PROFILE_ID,
            reported_profile_id=str(raw_profile_id),
        )
    tools_executed = list((result.get("tool_results") or {}).keys())

    # If knowledge base (RAG) returned results, track it as a tool invocation
    knowledge_context = result.get("knowledge_context") or []
    if knowledge_context:
        tools_executed.append("knowledge_base")

    sources = result.get("sources") or []
    rag_attempted = result.get("rag_attempted", False)
    rag_doc_count = result.get("rag_doc_count", 0)
    attachments_used = [
        {
            "id": attachment["id"],
            "original_name": attachment["original_name"],
        }
        for attachment in attachments
    ]
    documents_used = [
        {
            "id": doc["id"],
            "filename": doc["filename"],
            "version": doc["version"],
        }
        for doc in documents
    ]
    memories_used = _serialize_loaded_memories(result.get("loaded_memory"))

    # Emit retrieval-quality feedback signals for each memory served in this response.
    for _mem in memories_used:
        try:
            track_memory_retrieval_signal(PROFILE_ID, _mem.get("user_rating"))
        except Exception:
            pass

    # Save/create the planned workspace document. On a failure (conflict, truncated
    # answer, create error) the model's answer is kept and the failure surfaces as a
    # warning — never a fabricated save message.
    workspace_document_writeback, writeback_failure_warning = await asyncio.to_thread(
        _apply_workspace_writeback,
        request,
        effective_user_id=effective_user_id,
        plan=writeback_plan,
        content_text=assistant_msg,
        finish_reason=result.get("finish_reason"),
        language=effective_language,
    )
    if workspace_document_writeback and workspace_document_writeback.get("status") in ("saved", "created"):
        assistant_msg = _build_writeback_chat_message(
            workspace_document_writeback, assistant_msg, effective_language
        )
    documents_used = _documents_used_after_writeback(documents_used, workspace_document_writeback)

    logger.info("Chat request completed successfully", extra={
        "tokens_used": tokens_used,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "model_used": model_used,
        "attachment_count_sent": len(attachments),
        "attachment_count_used": len(attachments_used),
        "attachment_delivery_success": len(attachments) > 0 and len(attachments_used) > 0,
        "document_count_sent": len(documents),
        "document_count_used": len(documents_used),
    })

    # Persist messages to conversation if conversation_id was provided
    conversation_id = request_body.conversation_id
    if conversation_id:
        try:
            conv_store = request.app.state.conversation_store
            # Save user message
            conv_store.add_message(
                conversation_id=conversation_id,
                role="user",
                content=request_body.message,
                metadata={
                    "attachment_ids": request_body.attachment_ids,
                    "document_ids": request_body.document_ids,
                },
            )
            # Save assistant message with metadata
            conv_store.add_message(
                conversation_id=conversation_id,
                role="assistant",
                content=assistant_msg,
                tokens_used=tokens_used,
                model_name=model_used,
                tools_used=[{"name": t, "status": "success"} for t in tools_executed] if tools_executed else None,
                metadata={
                    "attachments_used": attachments_used,
                    "documents_used": documents_used,
                    "memories_used": memories_used,
                    "workspace_document_writeback": workspace_document_writeback,
                    "profile_id": profile_id,
                    "input_tokens": input_tokens or None,
                    "output_tokens": output_tokens or None,
                    "sources": sources or [],
                    "rag_attempted": rag_attempted,
                    "rag_doc_count": rag_doc_count,
                    **({"map_data": result.get("map_data")} if result.get("map_data") else {}),
                },
            )
            # Auto-title: generate after the first exchange, upgrade once at
            # TITLE_UPGRADE_TURNS turns. The task self-gates on conversation metadata.
            background_tasks.add_task(
                maybe_generate_conversation_title,
                conversation_id=conversation_id,
                user_id=effective_user_id,
                conv_store=conv_store,
            )
        except Exception as exc:
            # Don't fail the chat request if persistence fails
            logger.warning(f"Failed to persist messages to conversation {conversation_id}: {exc}")

    # Log analytics event
    try:
        analytics_store = getattr(request.app.state, "analytics_store", None)
        if analytics_store:
            request_duration_seconds = time.time() - start_time
            analytics_store.log_event(
                user_id=effective_user_id,
                event_type="chat_request",
                model_name=model_used,
                tokens_used=tokens_used,
                request_duration_seconds=request_duration_seconds,
                status="success",
                profile_name=PROFILE_ID,
            )
    except Exception as exc:
        # Don't fail the request if analytics logging fails
        logger.warning(f"Failed to log analytics event: {exc}")

    return ChatResponse(
        response=assistant_msg,
        metadata={
            "tokens_used": tokens_used,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "provider_used": provider_used,
            "model_used": model_used,
            "profile_id": profile_id,
            "tools_executed": tools_executed,
            "sources": sources,
            "rag_attempted": rag_attempted,
            "rag_doc_count": rag_doc_count,
            "attachments_used": attachments_used,
            "documents_used": documents_used,
            "memories_used": memories_used,
            "workspace_document_writeback": workspace_document_writeback,
            "model_warning": model_warning,
            "workspace_warning": writeback_plan["warning"] or writeback_failure_warning,
            "circuit_breakers": {
                "langgraph_invoke": LANGGRAPH_CIRCUIT_BREAKER.status(),
                "llm_model_validation": MODEL_VALIDATION_CIRCUIT_BREAKER.status(),
            },
        },
    )


@router.post("/chat/stream", response_model=None)
@limiter.limit("30/minute")
async def chat_stream(
    request: Request,
    request_body: ChatRequest,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Stream a chat request to LangGraph as Server-Sent Events.

    Workspace writeback is performed inline once the stream completes: tokens are
    accumulated, and on ``[DONE]`` the document is saved and a ``writeback`` event
    is emitted before the terminator.

    SSE event types: turn, token, tool_call, node, metadata, warning,
    writeback_pending, writeback, error. Terminates with ``data: [DONE]``.
    """
    start_time = time.time()
    effective_user_id = current_user.user_id
    _require_conversation_ownership(request, request_body.conversation_id, effective_user_id)

    # ── Pre-processing (identical to chat()) ────────────────────────────
    settings_store = getattr(request.app.state, "settings_store", None)
    user_settings: Dict[str, Any] = {}
    model_warning = None

    if settings_store:
        user_settings = _get_cached_settings(effective_user_id, settings_store)
        if user_settings.get("preferred_model"):
            validated_model, warning = await _validate_preferred_model(
                user_settings["preferred_model"], _request_language(user_settings, request_body)
            )
            if warning:
                model_warning = warning
            if warning and validated_model is None:
                try:
                    _clear_invalid_chat_model_preference(effective_user_id, settings_store, user_settings)
                except Exception as exc:
                    logger.warning("Failed to clear invalid preferred model override: %s", exc)
            user_settings["preferred_model"] = validated_model

    if request_body.rag_enabled is not None:
        user_settings = dict(user_settings)
        rag_cfg = dict(user_settings.get("rag_config") or {})
        rag_cfg["enabled"] = request_body.rag_enabled
        user_settings["rag_config"] = rag_cfg

    # Per-chat quick-disabled tools: overlay onto tool_toggles for THIS inference only
    # (the role gate still runs first; this never re-enables a disallowed tool, and is
    # never persisted to the user's saved settings).
    if request_body.disabled_tools:
        user_settings = dict(user_settings)
        toggles = dict(user_settings.get("tool_toggles") or {})
        for tool_id in request_body.disabled_tools:
            toggles[tool_id] = False
        user_settings["tool_toggles"] = toggles

    effective_language = _request_language(user_settings, request_body)
    attachments = _resolve_request_attachments(request, request_body, effective_user_id)
    documents = _resolve_workspace_documents(request, request_body, effective_user_id, attachments=attachments)

    writeback_plan = await _plan_workspace_writeback(
        request,
        request_body,
        effective_user_id=effective_user_id,
        documents=documents,
        attachments=attachments,
        language=effective_language,
    )

    llm_capability_probes = _get_latest_llm_capability_probes(request)
    conversation_id = request_body.conversation_id
    # Unique id for this turn, stored in the metadata of its question and answer. The
    # client gets it as the ``turn`` event and finds the saved rows by it. LangGraph gets
    # it so the background drain can write the complete node trace (incl. post-response
    # nodes) back to *this* exact answer — robust against a follow-up/queued turn
    # inserting a newer assistant row during the ~43 s drain.
    turn_id = str(uuid.uuid4())

    rewind_user_turns = _plan_rewind(request, request_body)
    interrupted_answer = await asyncio.to_thread(_interrupted_answer, request, request_body)

    state: Dict[str, Any] = {
        "messages": [{"role": "user", "content": request_body.message}],
        "user_id": effective_user_id,
        "language": effective_language,
        "user_settings": user_settings,
        "allowed_tools": _resolve_allowed_tools(request, current_user),  # role tool gate (None = all)
        "llm_capability_probes": llm_capability_probes,
        **({"session_id": conversation_id} if conversation_id else {}),
        "rewind_user_turns": rewind_user_turns,
        "interrupted_answer": interrupted_answer,
        "turn_id": turn_id,
        "attachments": [
            {
                "id": a["id"],
                "original_name": a["original_name"],
                "mime_type": a["mime_type"],
                "size_bytes": a["size_bytes"],
                "extracted_text": a["extracted_text"],
                "stored_path": a.get("stored_path", ""),
            }
            for a in attachments
        ],
        "workspace_documents": [
            {
                "id": doc["id"],
                "filename": doc["filename"],
                "stored_path": doc["stored_path"],
                "mime_type": doc["mime_type"],
                "size_bytes": doc["size_bytes"],
                "version": doc["version"],
                "content_text": doc["content_text"],
            }
            for doc in documents
        ],
        "workspace_writeback_requested": writeback_plan["requested"],
        "workspace_writeback_document": _writeback_state_document(writeback_plan),
        "memory_enabled": _resolve_memory_enabled(request_body, user_settings),
        # None = let node_load_memory fall back to the cognitive_memory_enabled feature flag.
        "cognitive_memory_enabled": request_body.cognitive_memory_enabled,
    }

    logger.info(
        "Routing streaming chat request to %s/stream",
        LANGGRAPH_URL,
        extra={
            "user_id": effective_user_id,
            "message_length": len(request_body.message),
            "language": effective_language,
            "attachment_count": len(attachments),
            "document_count": len(documents),
        },
    )

    attachments_used = [{"id": a["id"], "original_name": a["original_name"]} for a in attachments]
    documents_used = [{"id": d["id"], "filename": d["filename"], "version": d["version"]} for d in documents]

    async def _proxy_stream() -> AsyncGenerator[str, None]:
        _metadata: Dict[str, Any] = {}
        _accumulated_tokens: list[str] = []
        _incomplete_chunk = ""
        _done_emitted = False
        _persisted = False
        _aborted = False
        # LangGraph accepted the turn (200). Only then does a turn that ends without
        # [DONE] get persisted as "stopped": a request rejected up front (breaker open,
        # upstream error) never reached the model's history, so saving its question
        # would leave an orphan row on every retry.
        _upstream_started = False
        # [DONE] persistence was dispatched to a thread; the finally must not persist again.
        _done_persist_dispatched = False
        _writeback_result: dict | None = None
        # LangGraph emitted an ``error`` event: it still terminates with [DONE], but the
        # turn failed — no writeback of the partial answer, and persist it as stopped.
        _upstream_error = False
        # Breaker bookkeeping: a request admitted by allow_request() must end in a
        # verdict (record_success/record_failure) or release() its half-open probe slot.
        _breaker_admitted = False
        _breaker_verdict = False

        def _answer_text() -> str:
            """The assistant answer: the graph's ``final_content`` (post-processed by the
            respond node — error message, URL filter, retries) when the metadata carried
            it, else the streamed tokens (stopped/errored turns have no metadata)."""
            final = _metadata.get("final_content")
            if isinstance(final, str):
                return final
            return "".join(_accumulated_tokens)

        def _error_event(key: str) -> str:
            """``rejected``: the turn never reached the model and nothing was stored, so the
            UI gives the user their message back."""
            payload = {
                "message": chat_message(key, effective_language),
                "rejected": not _upstream_started,
            }
            return f"event: error\ndata: {json.dumps(payload)}\n\n"

        def _do_writeback() -> tuple[dict | None, str | None]:
            """Save/create the planned workspace document after the stream completes.

            Returns ``(result, warning)``. On a failure (version conflict, truncated
            answer, create error) the model's answer is still streamed and persisted
            unchanged and ``warning`` tells the user nothing was written.
            """
            return _apply_workspace_writeback(
                request,
                effective_user_id=effective_user_id,
                plan=writeback_plan,
                content_text=_answer_text(),
                finish_reason=_metadata.get("finish_reason"),
                language=effective_language,
            )

        def _run_persistence(
            writeback: dict | None = None,
            persisted_content: str | None = None,
            *,
            stopped: bool = False,
            stop_reason: str = "cancelled",
        ) -> None:
            """Persist user + assistant messages. Called as soon as [DONE] arrives.

            `persisted_content` is the exact text to store as the assistant message
            (the clean writeback confirmation when a save succeeded); when omitted it
            defaults to the raw accumulated tokens. ``stopped`` marks a turn that ended
            without [DONE] (user Stop, upstream error): the user message is still kept,
            plus whatever partial answer streamed (flagged ``stopped``), so the UI log
            doesn't silently lose the turn the model may already have checkpointed.
            """
            nonlocal _persisted
            if not conversation_id or _persisted:
                return
            _persisted = True
            assistant_content = _answer_text()
            memories_used = _serialize_loaded_memories(_metadata.get("loaded_memory", []))
            tools_executed = list((_metadata.get("tool_results") or {}).keys())
            if _metadata.get("knowledge_context"):
                tools_executed.append("knowledge_base")

            if persisted_content is None:
                persisted_content = assistant_content

            try:
                conv_store = request.app.state.conversation_store
                conv_store.add_message(
                    conversation_id=conversation_id,
                    role="user",
                    content=request_body.message,
                    metadata={
                        "attachment_ids": request_body.attachment_ids,
                        "document_ids": request_body.document_ids,
                        "turn_id": turn_id,
                    },
                )
                if stopped and not persisted_content.strip():
                    return  # nothing streamed yet — keep the question, no empty answer row
                conv_store.add_message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=persisted_content,
                    tokens_used=int(_metadata.get("tokens_used", 0)),
                    model_name=_metadata.get("model_used") or None,
                    response_time_ms=int((time.time() - start_time) * 1000),
                    tools_used=[{"name": t, "status": "success"} for t in tools_executed] if tools_executed else None,
                    metadata={
                        "attachments_used": attachments_used,
                        "documents_used": _documents_used_after_writeback(documents_used, writeback),
                        "memories_used": memories_used,
                        "workspace_document_writeback": writeback,
                        "profile_id": _metadata.get("profile_id", ACTIVE_PROFILE_ID),
                        "input_tokens": int(_metadata.get("input_tokens", 0)) or None,
                        "output_tokens": int(_metadata.get("output_tokens", 0)) or None,
                        "sources": _metadata.get("sources") or [],
                        "rag_attempted": bool(_metadata.get("rag_attempted", False)),
                        "rag_doc_count": int(_metadata.get("rag_doc_count", 0)),
                        # Keyed so the LangGraph post-response drain can target this exact
                        # row when it writes the full node trace back (see server.py).
                        "turn_id": turn_id,
                        **({"stopped": True, "stop_reason": stop_reason} if stopped else {}),
                        **({
                            "thinking_content": _metadata["thinking_content"]
                        } if _metadata.get("thinking_content") else {}),
                        **({
                            "map_data": _metadata["map_data"]
                        } if _metadata.get("map_data") else {}),
                        **({
                            "weather_data": _metadata["weather_data"]
                        } if _metadata.get("weather_data") else {}),
                        **({
                            "node_trace": _metadata["node_trace"]
                        } if _metadata.get("node_trace") else {}),
                        **({
                            "tool_results_detail": _metadata["tool_results_detail"]
                        } if _metadata.get("tool_results_detail") else {}),
                    },
                )
            except Exception as exc:
                logger.warning("Failed to persist streamed messages to conversation %s: %s", conversation_id, exc)

            # Memory retrieval quality signals (feeds analytics dashboard)
            for _mem in memories_used:
                try:
                    track_memory_retrieval_signal(PROFILE_ID, _mem.get("user_rating"))
                except Exception:
                    pass

            # Profile ID mismatch tracking
            raw_profile_id = _metadata.get("profile_id")
            if raw_profile_id and raw_profile_id != ACTIVE_PROFILE_ID:
                try:
                    track_profile_id_mismatch(
                        profile_name=PROFILE_ID,
                        active_profile_id=ACTIVE_PROFILE_ID,
                        reported_profile_id=str(raw_profile_id),
                    )
                except Exception:
                    pass

            try:
                analytics_store = getattr(request.app.state, "analytics_store", None)
                if analytics_store:
                    analytics_store.log_event(
                        user_id=effective_user_id,
                        event_type="chat_request",
                        model_name=str(_metadata.get("model_used", "unknown")),
                        tokens_used=int(_metadata.get("tokens_used", 0)),
                        request_duration_seconds=time.time() - start_time,
                        status="success",
                        profile_name=PROFILE_ID,
                    )
            except Exception as exc:
                logger.warning("Failed to log stream analytics event: %s", exc)

        try:
            if not LANGGRAPH_CIRCUIT_BREAKER.allow_request():
                yield _error_event("assistant_unavailable")
                return
            _breaker_admitted = True

            if model_warning:
                yield f"event: warning\ndata: {json.dumps({'message': model_warning})}\n\n"

            # Save was requested but isn't applicable (no/multiple eligible docs) —
            # tell the user up front; the model still answers without saving.
            if writeback_plan["warning"]:
                yield f"event: warning\ndata: {json.dumps({'message': writeback_plan['warning']})}\n\n"

            # Deterministic compact-mode switch for the UI: a save/create is coming, so
            # the client can show the summary + 'Updating/Creating document…' instead of
            # the raw blob.
            _wb_pending = _writeback_pending_event(writeback_plan)
            if _wb_pending:
                yield f"event: writeback_pending\ndata: {json.dumps(_wb_pending)}\n\n"

            async with httpx.AsyncClient(timeout=900.0) as client:
                async with client.stream(
                    "POST",
                    f"{LANGGRAPH_URL}/stream",
                    json=state,
                ) as upstream:
                    if upstream.status_code != 200:
                        if upstream.status_code >= 500:
                            LANGGRAPH_CIRCUIT_BREAKER.record_failure()
                            _breaker_verdict = True
                        err_body = await upstream.aread()
                        msg = err_body.decode("utf-8", errors="replace")[:500]
                        logger.error("LangGraph error %s: %s", upstream.status_code, msg)
                        yield _error_event("assistant_unavailable")
                        return
                    LANGGRAPH_CIRCUIT_BREAKER.record_success()
                    _breaker_verdict = True
                    _upstream_started = True
                    if rewind_user_turns:
                        await asyncio.to_thread(_apply_rewind, request, request_body)

                    # Lets the client recognise the rows this turn is stored as.
                    yield f"event: turn\ndata: {json.dumps({'turn_id': turn_id})}\n\n"

                    async for raw_chunk in upstream.aiter_text():
                        if not raw_chunk:
                            continue

                        _incomplete_chunk += raw_chunk
                        blocks = _incomplete_chunk.split("\n\n")
                        _incomplete_chunk = blocks.pop()  # last may be incomplete

                        for block in blocks:
                            stripped = block.strip()
                            if not stripped:
                                continue

                            # [DONE] received — do writeback (if requested), persist,
                            # emit optional writeback event, then forward [DONE].
                            if stripped == "data: [DONE]" and _upstream_error:
                                # The graph failed mid-turn: never save its partial answer
                                # into the document; keep the turn, flagged as errored.
                                _done_persist_dispatched = True
                                await asyncio.to_thread(
                                    _run_persistence, stopped=True, stop_reason="error"
                                )
                                yield "data: [DONE]\n\n"
                                _done_emitted = True
                                return

                            if stripped == "data: [DONE]":
                                # Sync DB/file work runs off the event loop so one slow
                                # write can't stall every other open stream.
                                _writeback_result, _writeback_warning = await asyncio.to_thread(_do_writeback)
                                _writeback_written = bool(
                                    _writeback_result
                                    and _writeback_result.get("status") in ("saved", "created")
                                )
                                # The visible/persisted bubble is the clean confirmation when
                                # a save/create succeeded — never the raw FILENAME:/SUMMARY:/
                                # DOCUMENT: blob.
                                _persisted_content = None
                                if _writeback_written:
                                    _persisted_content = _build_writeback_chat_message(
                                        _writeback_result, _answer_text(), effective_language
                                    )
                                _done_persist_dispatched = True
                                await asyncio.to_thread(
                                    _run_persistence,
                                    writeback=_writeback_result,
                                    persisted_content=_persisted_content,
                                )
                                # Auto-title: generate after the first exchange, upgrade
                                # once at TITLE_UPGRADE_TURNS turns (the task self-gates).
                                if conversation_id:
                                    try:
                                        _spawn_background(
                                            maybe_generate_conversation_title(
                                                conversation_id=conversation_id,
                                                user_id=effective_user_id,
                                                conv_store=request.app.state.conversation_store,
                                            )
                                        )
                                    except Exception:
                                        pass
                                if _writeback_written:
                                    _wb_event = {
                                        **_writeback_result,
                                        "summary": _extract_writeback_summary(_answer_text()),
                                        "persisted_content": _persisted_content,
                                    }
                                    yield f"event: writeback\ndata: {json.dumps(_wb_event)}\n\n"
                                elif _writeback_warning:
                                    yield f"event: warning\ndata: {json.dumps({'message': _writeback_warning})}\n\n"
                                yield "data: [DONE]\n\n"
                                _done_emitted = True
                                return

                            # Side-channel parse for persistence data
                            block_event = ""
                            block_data = ""
                            for line in stripped.split("\n"):
                                if line.startswith("event: "):
                                    block_event = line[7:].strip()
                                elif line.startswith("data: "):
                                    block_data = line[6:].strip()

                            if block_event == "error":
                                _upstream_error = True
                                logger.error("LangGraph failed during the turn: %s", block_data[:500])
                                yield _error_event("answer_failed")
                                continue
                            elif block_event == "metadata" and block_data:
                                try:
                                    _metadata = json.loads(block_data)
                                except Exception:
                                    pass
                            elif block_event == "token" and block_data:
                                try:
                                    delta = json.loads(block_data).get("delta", "")
                                    if delta:
                                        _accumulated_tokens.append(delta)
                                except Exception:
                                    pass

                            yield block + "\n\n"

        except (asyncio.CancelledError, GeneratorExit):
            # Client went away (Stop / closed tab). Never yield after this.
            _aborted = True
            raise
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            if isinstance(exc, httpx.RequestError):
                LANGGRAPH_CIRCUIT_BREAKER.record_failure()
                _breaker_verdict = True
            logger.error("LangGraph stream HTTP error: %s", exc)
            yield _error_event("answer_failed" if _upstream_started else "assistant_unavailable")
        except Exception as exc:
            logger.error("Unexpected stream error: %s", exc, exc_info=True)
            yield _error_event("answer_failed")
        finally:
            if _breaker_admitted and not _breaker_verdict:
                LANGGRAPH_CIRCUIT_BREAKER.release()
            if not _done_emitted:
                if _upstream_started and not _done_persist_dispatched:
                    # Client abort (Stop / closed tab) vs. the upstream ending or failing
                    # without [DONE] — the UI shows a different marker for each.
                    _run_persistence(stopped=True, stop_reason="cancelled" if _aborted else "error")
                if not _aborted:
                    yield "data: [DONE]\n\n"

    return StreamingResponse(
        _proxy_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _extract_assistant_message(messages: list[dict[str, Any]]) -> str:
    """Extract the last assistant message content from a messages list."""
    def _sanitize_content(text: str) -> str:
        cleaned = re.sub(r"<\|tool_call_start\|>.*?<\|tool_call_end\|>", "", text, flags=re.DOTALL)
        cleaned = re.sub(r"<\|[^|>]+\|>", "", cleaned)
        cleaned = cleaned.strip()
        return cleaned or "Sorry, no readable response was generated."

    if not messages:
        return ""

    for message in reversed(messages):
        role = message.get("role")
        if role == "assistant":
            return _sanitize_content(str(message.get("content") or ""))

    last = messages[-1]
    return _sanitize_content(str(last.get("content") or ""))
