"""Delete everything one user owns: conversations, workspace documents, memories, files.

Used by "Delete my data" (the user picks categories) and by deleting a user (everything).
Failures are collected instead of raised, so one unreachable service doesn't stop the rest;
callers decide what a partial result means.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from backend.db import DatabasePool, delete_checkpoint_threads, existing_tables
from universal_agentic_framework.config import load_core_config
from universal_agentic_framework.orchestration.procedural_node import invalidate_procedural_cache

logger = logging.getLogger(__name__)

# Per-user rows deleted together with the user's memories.
USER_MEMORY_TABLES = [
    "co_occurrence_edges",
    "memory_audit_log",
    "memory_conflicts",
    "procedural_overrides",
    "heartbeat_runs",
]


def _remove_tree(path: Path) -> int:
    """Delete a directory if it exists and return the bytes freed."""
    if not path.exists():
        return 0
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    shutil.rmtree(path)
    return size


def purge_user_data(
    db_pool: Optional[DatabasePool],
    user_id: str,
    *,
    conversations: bool = True,
    workspace: bool = True,
    memories: bool = True,
) -> Dict[str, Any]:
    """Delete the selected data of one user.

    Never touches other users' rows or system-wide tables. Returns the per-service results
    plus ``status`` (``ok`` | ``partial``) and ``errors``.
    """
    errors: list[str] = []
    results: Dict[str, Any] = {
        "postgres": {"status": "ok", "deleted": {}},
        "qdrant": {"status": "ok", "memories_deleted": False},
        "files": {"status": "ok", "bytes_freed": 0},
    }
    deleted = results["postgres"]["deleted"]
    conversation_ids: list[str] = []

    # ── 1. Postgres ───────────────────────────────────────────────────────────
    if db_pool is None:
        errors.append("postgres: db_pool unavailable")
        results["postgres"]["status"] = "error"
    else:
        try:
            with db_pool.connection() as conn:
                with conn.cursor() as cur:
                    if conversations:
                        # The ids are needed for the checkpoints and the attachment folders.
                        cur.execute("SELECT id FROM conversations WHERE user_id = %s;", (user_id,))
                        conversation_ids = [row[0] for row in cur.fetchall()]
                        cur.execute("DELETE FROM conversations WHERE user_id = %s;", (user_id,))
                        deleted["conversations"] = cur.rowcount
                        deleted["checkpoint_rows"] = delete_checkpoint_threads(cur, conversation_ids)
                    if workspace:
                        cur.execute("DELETE FROM workspace_documents WHERE user_id = %s;", (user_id,))
                        deleted["workspace_documents"] = cur.rowcount
                    if memories:
                        for table in existing_tables(cur, USER_MEMORY_TABLES):
                            cur.execute(f"DELETE FROM {table} WHERE user_id = %s;", (user_id,))  # noqa: S608
                            deleted[table] = cur.rowcount
                conn.commit()
        except Exception as exc:
            errors.append(f"postgres: {exc}")
            results["postgres"]["status"] = "error"

    # ── 2. Memories in Qdrant ─────────────────────────────────────────────────
    if memories:
        invalidate_procedural_cache(user_id)
        try:
            from universal_agentic_framework.memory.factory import build_memory_backend

            backend = build_memory_backend(load_core_config())
            if hasattr(backend, "_delete_all_memories"):
                backend._delete_all_memories(user_id=user_id)
                results["qdrant"]["memories_deleted"] = True
            else:
                errors.append("qdrant: memory backend does not support bulk delete")
                results["qdrant"]["status"] = "error"
        except Exception as exc:
            errors.append(f"qdrant: {exc}")
            results["qdrant"]["status"] = "error"

    # ── 3. Files (kept while their database rows still exist) ─────────────────
    if results["postgres"]["status"] != "ok":
        return {"status": "partial", "errors": errors, **results}
    try:
        from backend.attachments import AttachmentManagerConfig, WorkspaceManagerConfig

        folders: list[Path] = []
        if conversation_ids:
            attachments_root = AttachmentManagerConfig.from_env().root_dir
            folders.extend(attachments_root / str(conv_id) for conv_id in conversation_ids)
        if workspace:
            folders.append(WorkspaceManagerConfig.from_env().root_dir / "user-workspaces" / user_id)
        for folder in folders:
            try:
                results["files"]["bytes_freed"] += _remove_tree(folder)
            except OSError as exc:
                errors.append(f"files: {exc}")
                results["files"]["status"] = "error"
    except Exception as exc:
        errors.append(f"files: {exc}")
        results["files"]["status"] = "error"

    return {"status": "partial" if errors else "ok", "errors": errors, **results}
