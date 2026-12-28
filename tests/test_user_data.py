"""Deleting one user's data: files, database failures, language default, metrics gate."""
from __future__ import annotations

from contextlib import contextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import user_data
from backend.routers.analytics import router as analytics_router
from backend.routers.metrics import router as metrics_router
from backend.single_user import require_api_access


class _Cursor:
    rowcount = 1

    def __init__(self, fail):
        self.fail = fail

    def execute(self, sql, params=None):
        if self.fail and sql.startswith("DELETE FROM workspace_documents"):
            raise RuntimeError("connection lost")

    def fetchone(self):
        return ("x",)

    def fetchall(self):
        return [("conv-1",)]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Pool:
    def __init__(self, fail=False):
        self.fail = fail

    @contextmanager
    def connection(self):
        pool = self

        class _Conn:
            def cursor(self):
                return _Cursor(pool.fail)

            def commit(self):
                pass

        yield _Conn()


@pytest.fixture
def folders(monkeypatch, tmp_path):
    monkeypatch.setenv("CHAT_ATTACHMENTS_ROOT", str(tmp_path / "att"))
    monkeypatch.setenv("CHAT_WORKSPACE_ROOT", str(tmp_path / "ws"))
    made = {
        "attachment": tmp_path / "att" / "conv-1",
        "documents": tmp_path / "ws" / "user-workspaces" / "u-1",
        "other": tmp_path / "ws" / "user-workspaces" / "u-2",
    }
    for folder in made.values():
        folder.mkdir(parents=True)
        (folder / "f.txt").write_text("hello")

    class _Backend:
        def _delete_all_memories(self, *, user_id):
            assert user_id == "u-1"

    monkeypatch.setattr(
        "universal_agentic_framework.memory.factory.build_memory_backend", lambda cfg: _Backend()
    )
    monkeypatch.setattr(user_data, "load_core_config", lambda: None)
    return made


def test_purge_removes_only_this_users_files(folders):
    result = user_data.purge_user_data(_Pool(), "u-1")
    assert result["status"] == "ok"
    assert result["files"]["bytes_freed"] == 10
    assert not folders["attachment"].exists()
    assert not folders["documents"].exists()
    assert folders["other"].exists()


def test_files_stay_when_the_database_rows_do(folders):
    result = user_data.purge_user_data(_Pool(fail=True), "u-1")
    assert result["status"] == "partial"
    assert folders["attachment"].exists() and folders["documents"].exists()


@pytest.mark.parametrize("role,allowed", [("user", False), ("researcher", False), ("administrator", True)])
@pytest.mark.parametrize(
    "path",
    [
        "/api/metrics",
        "/api/analytics/memory-trends",
        "/api/analytics/memory-retrieval-quality",
        "/api/analytics/usage-trends",
        "/api/analytics/token-consumption",
        "/api/analytics/latency-analysis",
        "/api/analytics/cost-projection",
        "/api/analytics/message-quality",
    ],
)
def test_system_wide_figures_are_admin_only(monkeypatch, path, role, allowed):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("PROMETHEUS_URL", "http://127.0.0.1:1")
    app = FastAPI()
    app.include_router(metrics_router)
    app.include_router(analytics_router)
    app.dependency_overrides[require_api_access] = lambda: None
    client = TestClient(app, raise_server_exceptions=False)
    response = client.get(
        path, headers={"x-authenticated-user-id": "u-1", "x-authenticated-role": role}
    )
    assert (response.status_code != 403) is allowed


def test_language_is_open_until_the_user_picks_one():
    from backend.db import _normalize_settings_row
    from backend.routers.settings import UserSettings

    assert UserSettings().language is None
    assert _normalize_settings_row({"user_id": "u-1", "language": ""})["language"] is None
    assert _normalize_settings_row({"user_id": "u-1", "language": "de"})["language"] == "de"
