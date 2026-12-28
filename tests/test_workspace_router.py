from __future__ import annotations

import hashlib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from backend.attachments import UserWorkspaceFileManager, WorkspaceManagerConfig
from backend.db import WorkspaceVersionConflictError
from backend.rate_limit import limiter
from backend.routers import chat as chat_module
from backend.routers.chat import router as chat_router
from backend.routers.workspace import router as workspace_router


class FakeSettingsStore:
    def get_user_settings(self, user_id: str) -> Dict[str, Any] | None:
        return {
            "tool_toggles": {},
            "rag_config": {"collection": "", "top_k": 5},
            "preferred_model": None,
            "theme": "auto",
            "language": "en",
        }


class FakeConversationStore:
    def __init__(self) -> None:
        self._conversations: Dict[str, Dict[str, Any]] = {}
        self.messages: list[Dict[str, Any]] = []

    def create_conversation(self, conversation_id: str, user_id: str) -> None:
        self._conversations[conversation_id] = {"id": conversation_id, "user_id": user_id}

    def get_conversation(self, conversation_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        conv = self._conversations.get(conversation_id)
        if conv is None or (user_id is not None and conv["user_id"] != user_id):
            return None
        return conv

    def get_messages(
        self, conversation_id: str, limit: int = 500, offset: int = 0, *, latest: bool = False
    ) -> list[Dict[str, Any]]:
        rows = [row for row in self.messages if row.get("conversation_id") == conversation_id]
        return rows[-limit:] if latest else rows[offset : offset + limit]

    def add_message(self, **kwargs) -> Dict[str, Any]:
        self.messages.append(kwargs)
        return kwargs


class FakeAttachmentStore:
    def get_attachments_by_ids(self, conversation_id: str, attachment_ids: list[str], include_inactive: bool = False):
        return []


class FakeWorkspaceDocumentStore:
    def __init__(self) -> None:
        self._docs: Dict[str, Dict[str, Any]] = {}
        # document_id -> list of version snapshots (pre-update content)
        self._versions: Dict[str, list[Dict[str, Any]]] = {}

    def create_document(
        self,
        document_id: str,
        user_id: str,
        filename: str,
        stored_path: str,
        mime_type: str,
        size_bytes: int,
        sha256: str,
        content_text: str,
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        row = {
            "id": document_id,
            "user_id": user_id,
            "filename": filename,
            "stored_path": stored_path,
            "mime_type": mime_type,
            "size_bytes": size_bytes,
            "sha256": sha256,
            "content_text": content_text,
            "version": 1,
            "last_source": "user",
            "created_at": now,
            "updated_at": now,
        }
        self._docs[document_id] = row
        self._versions[document_id] = []
        return dict(row)

    def get_document(self, document_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        row = self._docs.get(document_id)
        if not row or row["user_id"] != user_id:
            return None
        return dict(row)

    def list_documents(self, user_id: str, limit: int = 200, offset: int = 0) -> list[Dict[str, Any]]:
        docs = [dict(row) for row in self._docs.values() if row["user_id"] == user_id]
        docs.sort(key=lambda row: row["updated_at"], reverse=True)
        return docs[offset : offset + limit]

    def count_documents(self, user_id: str) -> int:
        return sum(1 for row in self._docs.values() if row["user_id"] == user_id)

    def get_documents_by_ids(self, user_id: str, document_ids: list[str]) -> list[Dict[str, Any]]:
        docs: list[Dict[str, Any]] = []
        for document_id in document_ids:
            row = self._docs.get(document_id)
            if row and row["user_id"] == user_id:
                docs.append(dict(row))
        return docs

    def update_document_content(
        self,
        document_id: str,
        user_id: str,
        content_text: str,
        size_bytes: int,
        sha256: str,
        expected_version: Optional[int] = None,
        source: str = "user",
    ) -> Optional[Dict[str, Any]]:
        row = self._docs.get(document_id)
        if not row or row["user_id"] != user_id:
            return None
        if expected_version is not None and row["version"] != expected_version:
            raise WorkspaceVersionConflictError(row["version"], expected_version)

        # Snapshot the PRE-update state, tagging it with the document's current author.
        self._versions.setdefault(document_id, []).append(
            {
                "id": f"ver-{document_id}-{row['version']}",
                "document_id": document_id,
                "version": row["version"],
                "content_text": row["content_text"],
                "size_bytes": row["size_bytes"],
                "sha256": row["sha256"],
                "source": row.get("last_source", "user"),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

        row["content_text"] = content_text
        row["size_bytes"] = size_bytes
        row["sha256"] = sha256
        row["version"] += 1
        row["last_source"] = source
        row["updated_at"] = datetime.now(timezone.utc).isoformat()
        return dict(row)

    def list_document_versions(self, *, document_id: str, user_id: str, limit: int = 50) -> list[Dict[str, Any]]:
        row = self._docs.get(document_id)
        if not row or row["user_id"] != user_id:
            return []
        versions = sorted(self._versions.get(document_id, []), key=lambda v: v["version"], reverse=True)
        return [dict(v) for v in versions[:limit]]

    def get_document_version(self, *, document_id: str, user_id: str, version: int) -> Optional[Dict[str, Any]]:
        row = self._docs.get(document_id)
        if not row or row["user_id"] != user_id:
            return None
        for v in self._versions.get(document_id, []):
            if v["version"] == version:
                return dict(v)
        return None

    def rename_document(self, document_id, user_id, filename, mime_type=None):
        doc = self.get_document(document_id=document_id, user_id=user_id)
        if doc is None:
            return None
        doc["filename"] = filename
        doc["mime_type"] = mime_type or doc["mime_type"]
        return doc

    def delete_document(self, document_id: str, user_id: str) -> bool:
        row = self._docs.get(document_id)
        if not row or row["user_id"] != user_id:
            return False
        del self._docs[document_id]
        self._versions.pop(document_id, None)
        return True


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("AUTH_USERNAME", "u1")
    monkeypatch.delenv("CHAT_ACCESS_TOKEN", raising=False)

    @asynccontextmanager
    async def _noop_lifespan(app: FastAPI):
        yield

    async def _fake_cb_call(func):
        return await func()

    class _FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> Dict[str, Any]:
            return {
                "messages": [{"role": "assistant", "content": "workspace-aware answer"}],
                "tokens_used": 20,
                "input_tokens": 11,
                "output_tokens": 9,
                "model_used": "test-model",
                "tool_results": {},
                "sources": [],
            }

    class _FakeAsyncClient:
        last_request_json: Dict[str, Any] | None = None

        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def post(self, url: str, json: Dict[str, Any], headers: Dict[str, str]):
            if "workspace_documents" in json:  # the graph request, not the auto-title one
                _FakeAsyncClient.last_request_json = json
            return _FakeResponse()

    monkeypatch.setattr(chat_module.LANGGRAPH_CIRCUIT_BREAKER, "call", _fake_cb_call)
    monkeypatch.setattr(
        chat_module,
        "httpx",
        type(
            "_HttpxModule",
            (),
            {"AsyncClient": _FakeAsyncClient, "RequestError": Exception, "HTTPStatusError": Exception},
        ),
    )

    app = FastAPI(lifespan=_noop_lifespan)
    app.state.limiter = limiter
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(workspace_router)
    app.include_router(chat_router)

    conversation_store = FakeConversationStore()
    conversation_store.create_conversation("conv-1", "u1")

    app.state.conversation_store = conversation_store
    app.state.settings_store = FakeSettingsStore()
    app.state.conversation_attachment_store = FakeAttachmentStore()
    app.state.workspace_document_store = FakeWorkspaceDocumentStore()
    app.state.user_workspace_file_manager = UserWorkspaceFileManager(
        config=WorkspaceManagerConfig(root_dir=tmp_path / "chat-workspaces")
    )

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client, _FakeAsyncClient


def test_workspace_upload_rejects_binary_content(client) -> None:
    test_client, _ = client

    response = test_client.post(
        "/api/workspace/documents",
        files={"file": ("payload.md", b"abc\x00def", "text/markdown")},
    )

    assert response.status_code == 400
    assert "Binary content" in response.json()["detail"]["message"]


def test_workspace_upload_rejects_unsupported_extension(client) -> None:
    test_client, _ = client

    response = test_client.post(
        "/api/workspace/documents",
        files={"file": ("payload.pdf", b"not allowed", "application/pdf")},
    )

    assert response.status_code == 400
    assert "not supported" in response.json()["detail"]["message"]


@pytest.mark.parametrize(
    ("filename", "browser_type", "stored_type"),
    [
        ("sales.csv", "application/vnd.ms-excel", "text/csv"),  # Windows with Excel installed
        ("config.yaml", "application/octet-stream", "application/yaml"),  # type unknown to the system
        ("notes.md", "text/markdown; charset=utf-8", "text/markdown"),
    ],
)
def test_workspace_upload_accepts_the_types_browsers_really_send(client, filename, browser_type, stored_type) -> None:
    test_client, _ = client

    response = test_client.post(
        "/api/workspace/documents", files={"file": (filename, b"a;b\n1;2\n", browser_type)}
    )

    assert response.status_code == 201, response.text
    assert response.json()["document"]["mime_type"] == stored_type


def test_workspace_upload_converts_windows_text_to_utf8(client) -> None:
    test_client, _ = client

    response = test_client.post(
        "/api/workspace/documents",
        files={"file": ("umsatz.csv", "Müller;5 €".encode("cp1252"), "application/vnd.ms-excel")},
    )

    document_id = response.json()["document"]["id"]
    stored = test_client.app.state.workspace_document_store._docs[document_id]
    assert stored["content_text"] == "Müller;5 €"
    assert Path(stored["stored_path"]).read_text(encoding="utf-8") == "Müller;5 €"


def test_thumbnail_of_a_portrait_photo_is_upright(client) -> None:
    from io import BytesIO

    from PIL import Image

    test_client, _ = client
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, to be turned by 90 degrees
    photo = BytesIO()
    Image.new("RGB", (400, 200)).save(photo, "JPEG", exif=exif)
    document_id = test_client.post(
        "/api/workspace/documents", files={"file": ("photo.jpg", photo.getvalue(), "image/jpeg")}
    ).json()["document"]["id"]

    thumbnail = test_client.get(f"/api/workspace/documents/{document_id}/thumbnail")

    width, height = Image.open(BytesIO(thumbnail.content)).size
    assert width < height


def test_workspace_upload_rejects_disallowed_mime_type(client) -> None:
    test_client, _ = client

    response = test_client.post(
        "/api/workspace/documents",
        files={"file": ("payload.md", b"hello", "application/json")},
    )

    assert response.status_code == 400
    assert "not allowed" in response.json()["detail"]["message"]


def test_workspace_operations_return_404_for_missing_document(client) -> None:
    test_client, _ = client

    get_response = test_client.get("/api/workspace/documents/missing-doc")
    assert get_response.status_code == 404

    update_response = test_client.put(
        "/api/workspace/documents/missing-doc",
        files={"file": ("notes.md", b"updated", "text/markdown")},
    )
    assert update_response.status_code == 404

    delete_response = test_client.delete("/api/workspace/documents/missing-doc")
    assert delete_response.status_code == 404

    download_response = test_client.get("/api/workspace/documents/missing-doc/download")
    assert download_response.status_code == 404


def test_chat_rejects_invalid_workspace_document_ids(client) -> None:
    test_client, _ = client

    response = test_client.post(
        "/api/chat",
        json={
            "message": "Use this missing document",
            "user_id": "u1",
            "language": "en",
            "conversation_id": "conv-1",
            "document_ids": ["missing-doc"],
        },
    )

    assert response.status_code == 400
    assert "Invalid document_ids" in response.json()["detail"]


def test_workspace_requires_api_token_when_configured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AUTH_USERNAME", "u1")
    monkeypatch.setenv("CHAT_ACCESS_TOKEN", "secret-token")

    @asynccontextmanager
    async def _noop_lifespan(app: FastAPI):
        yield

    app = FastAPI(lifespan=_noop_lifespan)
    app.state.limiter = limiter
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(workspace_router)

    app.state.workspace_document_store = FakeWorkspaceDocumentStore()
    app.state.user_workspace_file_manager = UserWorkspaceFileManager(
        config=WorkspaceManagerConfig(root_dir=tmp_path / "chat-workspaces")
    )

    with TestClient(app, raise_server_exceptions=False) as test_client:
        unauthorized = test_client.get("/api/workspace/documents")
        assert unauthorized.status_code == 401

        authorized = test_client.get(
            "/api/workspace/documents",
            headers={"x-chat-token": "secret-token"},
        )
        assert authorized.status_code == 200


def test_workspace_end_to_end_upload_attach_overwrite_reopen_download(client) -> None:
    test_client, fake_async_client = client

    upload_response = test_client.post(
        "/api/workspace/documents",
        files={"file": ("notes.md", b"Original content", "text/markdown")},
    )
    assert upload_response.status_code == 201
    uploaded_document = upload_response.json()["document"]
    document_id = uploaded_document["id"]

    chat_response = test_client.post(
        "/api/chat",
        json={
            "message": "Use this document",
            "user_id": "u1",
            "language": "en",
            "conversation_id": "conv-1",
            "document_ids": [document_id],
        },
    )
    assert chat_response.status_code == 200
    assert fake_async_client.last_request_json is not None
    forwarded_docs = fake_async_client.last_request_json["workspace_documents"]
    assert [doc["id"] for doc in forwarded_docs] == [document_id]
    assert forwarded_docs[0]["content_text"] == "Original content"

    updated_content = b"Edited content for QA"
    update_response = test_client.put(
        f"/api/workspace/documents/{document_id}",
        files={"file": ("notes.md", updated_content, "text/markdown")},
    )
    assert update_response.status_code == 200
    assert update_response.json()["document"]["version"] == 2
    assert update_response.json()["document"]["sha256"] == hashlib.sha256(updated_content).hexdigest()

    reopen_response = test_client.get(f"/api/workspace/documents/{document_id}")
    assert reopen_response.status_code == 200
    reopened = reopen_response.json()
    assert reopened["content_text"] == "Edited content for QA"

    download_response = test_client.get(f"/api/workspace/documents/{document_id}/download")
    assert download_response.status_code == 200
    assert download_response.content == updated_content
    assert "attachment; filename=\"notes.md\"" in download_response.headers.get("content-disposition", "")


def test_workspace_update_recreates_missing_file_from_existing_metadata(client) -> None:
    test_client, _ = client

    upload_response = test_client.post(
        "/api/workspace/documents",
        files={"file": ("draft.md", b"Original draft", "text/markdown")},
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["document"]["id"]

    existing_doc = test_client.app.state.workspace_document_store.get_document(document_id, "u1")
    assert existing_doc is not None
    stored_path = Path(existing_doc["stored_path"])
    assert stored_path.exists()

    stored_path.unlink()
    assert not stored_path.exists()

    update_response = test_client.put(
        f"/api/workspace/documents/{document_id}",
        files={"file": ("draft.md", b"Recovered content", "text/markdown")},
    )
    assert update_response.status_code == 200
    assert update_response.json()["document"]["version"] == 2
    assert stored_path.exists()
    assert stored_path.read_text(encoding="utf-8") == "Recovered content"


def _upload_text_doc(test_client, filename: str = "notes.md", content: bytes = b"Original") -> str:
    response = test_client.post(
        "/api/workspace/documents",
        files={"file": (filename, content, "text/markdown")},
    )
    assert response.status_code == 201
    return response.json()["document"]["id"]


def test_put_with_stale_expected_version_returns_409(client) -> None:
    test_client, _ = client
    document_id = _upload_text_doc(test_client)

    # First edit succeeds (doc is at v1, we pass expected_version=1 → v2).
    ok = test_client.put(
        f"/api/workspace/documents/{document_id}",
        files={"file": ("notes.md", b"first edit", "text/markdown")},
        data={"expected_version": "1"},
    )
    assert ok.status_code == 200
    assert ok.json()["document"]["version"] == 2

    # Second edit with the now-stale version 1 must conflict.
    conflict = test_client.put(
        f"/api/workspace/documents/{document_id}",
        files={"file": ("notes.md", b"stale edit", "text/markdown")},
        data={"expected_version": "1"},
    )
    assert conflict.status_code == 409


def test_put_on_image_document_is_rejected(client) -> None:
    test_client, _ = client
    upload = test_client.post(
        "/api/workspace/documents",
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\n" + b"0" * 32, "image/png")},
    )
    assert upload.status_code == 201
    document_id = upload.json()["document"]["id"]

    response = test_client.put(
        f"/api/workspace/documents/{document_id}",
        files={"file": ("photo.png", b"text pretending to be png", "text/markdown")},
    )
    assert response.status_code == 400
    assert "Images cannot be edited" in response.json()["detail"]


def test_rename_cannot_change_type_category(client) -> None:
    test_client, _ = client
    document_id = _upload_text_doc(test_client, filename="notes.md")

    response = test_client.patch(
        f"/api/workspace/documents/{document_id}",
        json={"filename": "notes.png"},
    )
    assert response.status_code == 400
    assert "text and image" in response.json()["detail"]["message"]


def test_versions_list_includes_source(client) -> None:
    test_client, _ = client
    document_id = _upload_text_doc(test_client)

    # Two edits create two pre-update snapshots (v1 and v2), both authored by 'user'.
    for body in (b"edit one", b"edit two"):
        resp = test_client.put(
            f"/api/workspace/documents/{document_id}",
            files={"file": ("notes.md", body, "text/markdown")},
        )
        assert resp.status_code == 200

    versions = test_client.get(f"/api/workspace/documents/{document_id}/versions")
    assert versions.status_code == 200
    rows = versions.json()
    assert [r["version"] for r in rows] == [2, 1]
    assert all(r["source"] == "user" for r in rows)


def test_list_total_reflects_full_count(client) -> None:
    test_client, _ = client
    _upload_text_doc(test_client, filename="a.md")
    _upload_text_doc(test_client, filename="b.md")

    listed = test_client.get("/api/workspace/documents?limit=1")
    assert listed.status_code == 200
    body = listed.json()
    assert len(body["documents"]) == 1
    assert body["total"] == 2


def test_rename_updates_the_type_of_text_documents_only(client) -> None:
    test_client, _ = client
    upload = test_client.post(
        "/api/workspace/documents", files={"file": ("list.csv", b"a,b\n1,2\n", "text/csv")}
    )
    document_id = upload.json()["document"]["id"]
    renamed = test_client.patch(f"/api/workspace/documents/{document_id}", json={"filename": "notes.md"})
    assert renamed.json()["mime_type"] == "text/markdown"

    upload = test_client.post(
        "/api/workspace/documents",
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\n" + b"0" * 32, "image/png")},
    )
    image_id = upload.json()["document"]["id"]
    renamed = test_client.patch(f"/api/workspace/documents/{image_id}", json={"filename": "photo.jpg"})
    assert renamed.json()["mime_type"] == "image/png"
