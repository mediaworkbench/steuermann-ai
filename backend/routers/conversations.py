"""Conversations REST API – CRUD for conversations and messages."""

from __future__ import annotations

import logging
import uuid
import os
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel, Field

from backend.uploads import read_upload_capped
from backend.attachments import MAX_CHAT_ATTACHMENTS, AttachmentValidationError
from backend.auth import CurrentUser, resolve_current_user
from backend.errors import coded_error
from backend.single_user import require_api_access
from backend.workspace_files import clean_filename, unused_filename

try:
    from universal_agentic_framework.monitoring.metrics import track_message_feedback as _track_message_feedback
except Exception:
    _track_message_feedback = None  # type: ignore[assignment]

_PROFILE_ID = os.getenv("PROFILE_ID", "starter")

logger = logging.getLogger(__name__)

# A chat is loaded from its end; the UI fetches earlier pages on request.
MESSAGE_PAGE_SIZE = 500

router = APIRouter(
    prefix="/api/conversations",
    tags=["conversations"],
    dependencies=[Depends(require_api_access)],
)


# ── Request / Response Models ────────────────────────────────────────────

class CreateConversationRequest(BaseModel):
    # Identity is derived from the authenticated session, never from the request body.
    title: str = Field(default="New conversation")
    language: str = Field(default="en")
    profile_name: Optional[str] = None


class UpdateConversationRequest(BaseModel):
    title: Optional[str] = None
    pinned: Optional[bool] = None
    language: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    # Set by genuine user renames (not the auto-placeholder rename) to lock the
    # title against further auto-generation. Request-only; never persisted as-is.
    title_manual: Optional[bool] = None


class AddMessageRequest(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., min_length=1)
    tokens_used: Optional[int] = None
    model_name: Optional[str] = None
    response_time_ms: Optional[int] = None
    tools_used: Optional[List[Dict[str, Any]]] = None
    metadata: Optional[Dict[str, Any]] = None


class MessageFeedbackRequest(BaseModel):
    feedback: Optional[str] = Field(None, pattern="^(up|down)$")


class ConversationResponse(BaseModel):
    id: str
    user_id: str
    title: str
    language: str
    profile_name: Optional[str] = None
    pinned: bool
    metadata: Dict[str, Any] = {}
    last_message: Optional[str] = None
    message_count: Optional[int] = None
    match_snippet: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class MessageResponse(BaseModel):
    id: int
    conversation_id: str
    role: str
    content: str
    tokens_used: Optional[int] = None
    model_name: Optional[str] = None
    response_time_ms: Optional[int] = None
    tools_used: Optional[List[Dict[str, Any]]] = None
    feedback: Optional[str] = None
    metadata: Dict[str, Any] = {}
    created_at: Optional[str] = None


class ConversationListResponse(BaseModel):
    conversations: List[ConversationResponse]
    total: int
    limit: int
    offset: int


class MessagePageResponse(BaseModel):
    messages: List[MessageResponse]
    has_earlier: bool = False


class ConversationDetailResponse(MessagePageResponse):
    conversation: ConversationResponse


class AttachmentResponse(BaseModel):
    id: str
    conversation_id: str
    user_id: str
    original_name: str
    mime_type: str
    size_bytes: int
    status: str
    created_at: Optional[str] = None
    expires_at: Optional[str] = None


class AttachmentUploadResponse(BaseModel):
    attachment: AttachmentResponse


class AttachmentListResponse(BaseModel):
    attachments: List[AttachmentResponse]


class AttachFromWorkspaceRequest(BaseModel):
    document_id: str


# ── Helper ────────────────────────────────────────────────────────────


def _get_store(request: Request):
    return request.app.state.conversation_store


def _get_attachment_store(request: Request):
    return request.app.state.conversation_attachment_store


def _get_attachment_manager(request: Request):
    return request.app.state.chat_attachment_manager


def _require_room_for_attachment(store: Any, conversation_id: str, document_id: Optional[str] = None) -> None:
    """Every file of a chat goes with every message, so one file too many would make each
    further message fail."""
    attached = store.attached_document_ids(conversation_id)
    if document_id not in attached and len(attached) >= MAX_CHAT_ATTACHMENTS:
        raise coded_error(
            409,
            "too_many_files",
            f"A chat can have at most {MAX_CHAT_ATTACHMENTS} files.",
            max=MAX_CHAT_ATTACHMENTS,
        )


# ── Endpoints ─────────────────────────────────────────────────────────


@router.post("", response_model=ConversationResponse, status_code=201)
def create_conversation(
    body: CreateConversationRequest,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Create a new conversation."""
    store = _get_store(request)
    conversation_id = str(uuid.uuid4())
    effective_user_id = current_user.user_id
    try:
        conv = store.create_conversation(
            conversation_id=conversation_id,
            user_id=effective_user_id,
            title=body.title,
            language=body.language,
            profile_name=body.profile_name,
        )
        return conv
    except Exception as exc:
        logger.error(f"Failed to create conversation: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("", response_model=ConversationListResponse)
def list_conversations(
    request: Request,
    q: Optional[str] = Query(default=None, description="Substring search over title + message content"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """List conversations for a user (pinned first, then most-recently updated).

    When ``q`` is provided, results are filtered to conversations whose title or any
    message content matches (case-insensitive substring) and each carries a
    ``match_snippet`` of the matching message.
    """
    store = _get_store(request)
    effective_user_id = current_user.user_id
    conversations, total = store.list_conversations(
        user_id=effective_user_id,
        q=q,
        limit=limit,
        offset=offset,
    )
    return {
        "conversations": conversations,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


def _newest_messages(store: Any, conversation_id: str, **where: Any) -> Dict[str, Any]:
    """The newest page of messages, and whether there are earlier ones."""
    rows = store.get_messages(conversation_id, limit=MESSAGE_PAGE_SIZE + 1, latest=True, **where)
    return {"messages": rows[-MESSAGE_PAGE_SIZE:], "has_earlier": len(rows) > MESSAGE_PAGE_SIZE}


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation(
    conversation_id: str,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Get a conversation with its newest messages (``has_earlier``: there are more)."""
    store = _get_store(request)
    conv = store.get_conversation(conversation_id, current_user.user_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"conversation": conv, **_newest_messages(store, conversation_id)}


@router.get("/{conversation_id}/messages", response_model=MessagePageResponse)
def get_earlier_messages(
    conversation_id: str,
    request: Request,
    before_id: int = Query(description="Return the messages before this one"),
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """The messages before ``before_id``, for chats longer than one page."""
    store = _get_store(request)
    if not store.get_conversation(conversation_id, current_user.user_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return _newest_messages(store, conversation_id, before_id=before_id)


@router.patch("/{conversation_id}", response_model=ConversationResponse)
def update_conversation(
    conversation_id: str,
    body: UpdateConversationRequest,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Update conversation fields (title, pinned, language, metadata)."""
    store = _get_store(request)
    updates = body.model_dump(exclude_unset=True)
    manual = updates.pop("title_manual", None)
    # A genuine user rename locks the title against auto-(re)generation by marking
    # its provenance as "user" in metadata (merged so other keys survive).
    if manual and "title" in updates:
        existing = store.get_conversation(conversation_id, current_user.user_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Conversation not found")
        merged = {**(existing.get("metadata") or {}), **(updates.get("metadata") or {})}
        merged["title_source"] = "user"
        updates["metadata"] = merged
    if not updates:
        conv = store.get_conversation(conversation_id, current_user.user_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conv
    conv = store.update_conversation(conversation_id, current_user.user_id, **updates)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.delete("/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: str,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Delete a conversation and all its messages."""
    store = _get_store(request)
    deleted = store.delete_conversation(conversation_id, current_user.user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return Response(status_code=204)


# ── Attachments ───────────────────────────────────────────────────────


@router.post(
    "/{conversation_id}/attachments",
    response_model=AttachmentUploadResponse,
    status_code=201,
)
async def upload_attachment(
    conversation_id: str,
    request: Request,
    file: UploadFile = File(...),
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Upload a text attachment for a conversation.

    The uploaded file is persisted directly as a workspace document and the
    conversation stores only a reference to that canonical document.
    """
    store = _get_store(request)
    attachment_store = _get_attachment_store(request)
    attachment_manager = _get_attachment_manager(request)
    file_manager = getattr(request.app.state, "user_workspace_file_manager", None)
    document_store = getattr(request.app.state, "workspace_document_store", None)

    resolved_user_id = current_user.user_id
    conv = store.get_conversation(conversation_id, resolved_user_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    if file_manager is None or document_store is None:
        raise HTTPException(status_code=500, detail="Workspace document services are unavailable")
    _require_room_for_attachment(attachment_store, conversation_id)

    try:
        content = await read_upload_capped(file, attachment_manager.config.max_file_bytes)
        safe_name, mime_type = attachment_manager.validate_upload(
            file.filename or "attachment.txt",
            content,
            file.content_type,
        )
        extracted_text = ""
        if not mime_type.startswith("image/"):
            extracted_text = attachment_manager.extract_text(content)
            content = extracted_text.encode("utf-8")  # tools read the stored copy as UTF-8

        attachment_id = str(uuid.uuid4())
        display_name = unused_filename(
            document_store,
            user_id=resolved_user_id,
            filename=clean_filename(file.filename or "", default="attachment.txt"),
        )
        stored_doc = file_manager.store_document_file(
            user_id=resolved_user_id,
            document_id=attachment_id,
            filename=safe_name,
            content=content,
        )
        document_store.create_document(
            document_id=attachment_id,
            user_id=resolved_user_id,
            filename=display_name,
            stored_path=str(stored_doc["stored_path"]),
            mime_type=mime_type,
            size_bytes=int(stored_doc["size_bytes"]),
            sha256=str(stored_doc["sha256"]),
            content_text=extracted_text,
        )
        attachment = attachment_store.create_attachment(
            attachment_id=attachment_id,
            conversation_id=conversation_id,
            user_id=resolved_user_id,
            original_name=display_name,
            stored_path=str(stored_doc["stored_path"]),
            mime_type=mime_type,
            size_bytes=int(stored_doc["size_bytes"]),
            sha256=str(stored_doc["sha256"]),
            extracted_text=extracted_text,
            expires_at=None,
        )

        return {"attachment": attachment}
    except HTTPException:
        raise
    except AttachmentValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    except Exception as exc:
        logger.error(f"Failed to upload attachment: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/{conversation_id}/attachments", response_model=AttachmentListResponse)
def list_attachments(
    conversation_id: str,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """List active attachments for a conversation."""
    store = _get_store(request)
    attachment_store = _get_attachment_store(request)

    conv = store.get_conversation(conversation_id, current_user.user_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return {"attachments": attachment_store.list_attachments(conversation_id)}


@router.delete("/{conversation_id}/attachments/{attachment_id}", status_code=204)
def delete_attachment(
    conversation_id: str,
    attachment_id: str,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Remove a document reference from a conversation."""
    store = _get_store(request)
    attachment_store = _get_attachment_store(request)

    conv = store.get_conversation(conversation_id, current_user.user_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    attachment = attachment_store.get_attachment(attachment_id, conversation_id=conversation_id)
    if not attachment:
        raise HTTPException(status_code=404, detail="Attachment not found")

    try:
        attachment_store.mark_attachment_deleted(attachment_id, conversation_id=conversation_id)
        return Response(status_code=204)
    except AttachmentValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    except Exception as exc:
        logger.error(f"Failed to delete attachment: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post(
    "/{conversation_id}/attachments/from-workspace",
    response_model=AttachmentUploadResponse,
    status_code=201,
)
def attach_from_workspace(
    conversation_id: str,
    body: AttachFromWorkspaceRequest,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Link an existing workspace document to a conversation as an attachment.

    No file copy is made — the attachment record points to the same stored file.
    Deleting the conversation attachment only soft-deletes the reference; the
    workspace document and its file are untouched.
    """
    store = _get_store(request)
    attachment_store = _get_attachment_store(request)
    document_store = getattr(request.app.state, "workspace_document_store", None)
    if document_store is None:
        raise HTTPException(status_code=500, detail="Workspace document store not initialized")

    effective_user_id = current_user.user_id
    conv = store.get_conversation(conversation_id, effective_user_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    doc = document_store.get_document(document_id=body.document_id, user_id=effective_user_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Workspace document not found")
    _require_room_for_attachment(attachment_store, conversation_id, document_id=doc["id"])

    try:
        # Pass the workspace document's own ID — create_attachment inserts this as
        # chat_document_refs.document_id (FK → workspace_documents.id), so it must
        # be the existing document ID, not a freshly generated UUID.
        attachment = attachment_store.create_attachment(
            attachment_id=doc["id"],
            conversation_id=conversation_id,
            user_id=effective_user_id,
            original_name=doc["filename"],
            stored_path=doc["stored_path"],
            mime_type=doc["mime_type"],
            size_bytes=doc["size_bytes"],
            sha256=doc["sha256"],
            extracted_text=doc.get("content_text", ""),
            expires_at=None,
        )
        return {"attachment": attachment}
    except Exception as exc:
        logger.error(f"Failed to attach workspace document: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── Messages ──────────────────────────────────────────────────────────


@router.post(
    "/{conversation_id}/messages",
    response_model=MessageResponse,
    status_code=201,
)
def add_message(
    conversation_id: str,
    body: AddMessageRequest,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Add a message to an existing conversation."""
    store = _get_store(request)
    conv = store.get_conversation(conversation_id, current_user.user_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    try:
        msg = store.add_message(
            conversation_id=conversation_id,
            role=body.role,
            content=body.content,
            tokens_used=body.tokens_used,
            model_name=body.model_name,
            response_time_ms=body.response_time_ms,
            tools_used=body.tools_used,
            metadata=body.metadata,
        )
        return msg
    except Exception as exc:
        logger.error(f"Failed to add message: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.patch(
    "/{conversation_id}/messages/{message_id}/feedback",
    response_model=MessageResponse,
)
def set_message_feedback(
    conversation_id: str,
    message_id: int,
    body: MessageFeedbackRequest,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Set feedback (thumbs up/down) on a message."""
    store = _get_store(request)
    conv = store.get_conversation(conversation_id, current_user.user_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    try:
        msg = store.update_message_feedback(message_id, body.feedback, conversation_id=conversation_id)
        if not msg:
            raise HTTPException(status_code=404, detail="Message not found")
        if _track_message_feedback is not None:
            _track_message_feedback(_PROFILE_ID, body.feedback if body.feedback else "removed")
        return msg
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── Compact ───────────────────────────────────────────────────────────


_LANGGRAPH_URL = os.getenv("LANGGRAPH_URL", "http://langgraph:8000")


@router.post("/{conversation_id}/compact")
async def compact_conversation(
    conversation_id: str,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Manually compress the LangGraph checkpoint for a conversation.

    Calls the LangGraph service's /compact endpoint, which force-runs the
    summarization step and saves a compressed checkpoint.  The ConversationStore
    (displayed message history) is left unchanged by design — only the checkpoint
    (what the LLM receives next turn) is updated.

    Returns ``{"status": "ok", "estimated_tokens": N}`` on success, or
    ``{"status": "skipped", ...}`` if the conversation is too short to compress.
    """
    store = _get_store(request)
    user_id = current_user.user_id
    conv = store.get_conversation(conversation_id, user_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            resp = await client.post(
                f"{_LANGGRAPH_URL}/compact",
                json={"session_id": conversation_id, "user_id": user_id},
            )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=exc.response.status_code, detail=str(exc)) from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail=f"LangGraph service unavailable: {exc}") from exc


# ── Export ────────────────────────────────────────────────────────────


@router.get("/{conversation_id}/export")
def export_conversation(
    conversation_id: str,
    request: Request,
    fmt: str = Query(default="json", pattern="^(json|markdown)$"),
    language: str = Query(default="en", pattern="^(en|de)$", description="Language of the labels in the Markdown file"),
    current_user: CurrentUser = Depends(resolve_current_user),
):
    """Export a conversation as JSON or Markdown."""
    store = _get_store(request)
    result = store.export_conversation(conversation_id, current_user.user_id, fmt=fmt, language=language)
    if result is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    if fmt == "markdown":
        return Response(
            content=result,
            media_type="text/markdown",
            headers={
                "Content-Disposition": f'attachment; filename="conversation-{conversation_id}.md"'
            },
        )
    return result
