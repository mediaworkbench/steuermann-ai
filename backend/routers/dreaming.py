"""Human-in-the-loop API for the cognitive memory Dreaming Engine (Phase 6).

Two audiences, strictly separated by privacy posture:

- **User-scoped** (`current_user_id`): the signed-in user resolves their own
  dissonance conflicts, approves/rejects proposed procedural rules, and undoes
  recent engine actions within the 7-day window. ``user_id`` always comes from the
  authenticated identity — **never** from the request body — and every store call
  filters on it, so user A can never see or mutate user B's data.
- **Admin-aggregated** (`require_admin`): `GET /api/admin/dreaming-metrics` calls
  only the stores' ``aggregate_metrics`` / ``aggregate_task_stats`` (COUNT/GROUP BY,
  no text/user_id/payload columns) → structurally PII-safe (concept §5A).
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from backend.auth import current_user_id, require_admin
from backend.single_user import require_api_access
from universal_agentic_framework.config import load_core_config
from universal_agentic_framework.memory.factory import build_memory_backend
from universal_agentic_framework.orchestration.procedural_node import invalidate_procedural_cache

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api",
    tags=["dreaming"],
    dependencies=[Depends(require_api_access)],
)

DREAMING_TASK_NAME = "dreaming"

# Undoable actions that changed a memory which is still there (unlike delete/promote).
_IN_PLACE_ACTIONS = ("lower_confidence", "anchor")

# Lazily-built memory backend for the Qdrant mutations of resolve/undo. Built once
# per process (connecting per request would be wasteful for these rare actions).
_backend: Any = None


def _get_backend() -> Any:
    global _backend
    if _backend is None:
        _backend = build_memory_backend(load_core_config())
    return _backend


def _store(request: Request, name: str) -> Any:
    store = getattr(request.app.state, name, None)
    if store is None:
        raise HTTPException(status_code=503, detail=f"{name} unavailable")
    return store


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class ResolveConflictRequest(BaseModel):
    choice: Literal["keep_old", "accept_new", "depends"]


def _memory_text(backend: Any, item: Dict[str, Any]) -> Any:
    """What an undo entry is about. Confidence and belief changes don't store a copy of the
    text, so it is read from the memory itself; None when that memory no longer exists."""
    for state in (item.get("before_state"), item.get("after_state")):
        if (state or {}).get("text"):
            return str(state["text"])
    return backend.read_memory_text(str(item["target_id"])) if item.get("target_id") else None


def _require_persisted(ok: Any) -> None:
    """``update_metadata`` reports failure as False rather than raising."""
    if ok is False:
        raise RuntimeError("memory update was not persisted")


# --------------------------------------------------------------------------- #
# Dissonance conflicts
# --------------------------------------------------------------------------- #
@router.get("/memory/dreaming/conflicts")
def list_conflicts(request: Request, user_id: str = Depends(current_user_id)) -> Dict[str, Any]:
    rows = _store(request, "memory_conflict_store").list_open(user_id)
    conflicts = [
        {
            "conflict_id": r["conflict_id"],
            "semantic_text": r.get("semantic_text", ""),
            "contradiction_text": r.get("contradiction_text", ""),
            "prior_confidence": r.get("prior_confidence"),
            "new_confidence": r.get("new_confidence"),
            "choices": r.get("choices") or [],
            "created_at": r.get("created_at"),
        }
        for r in rows
    ]
    return {"conflicts": conflicts}


@router.post("/memory/dreaming/conflicts/{conflict_id}/resolve")
def resolve_conflict(
    conflict_id: str,
    body: ResolveConflictRequest,
    request: Request,
    user_id: str = Depends(current_user_id),
) -> Dict[str, Any]:
    conflict_store = _store(request, "memory_conflict_store")
    audit_store = _store(request, "memory_audit_store")

    # resolve() is user-scoped (WHERE conflict_id AND user_id AND status='open') and
    # returns the row, so a non-owner / unknown / already-resolved id yields None → 404
    # (no cross-user resolution, and a double-click can't apply two choices).
    resolved = conflict_store.resolve(
        conflict_id=conflict_id,
        user_id=user_id,
        resolution={"choice": body.choice},
        status="resolved",
    )
    if resolved is None:
        raise HTTPException(status_code=404, detail="Conflict not found or already resolved")

    semantic_id = resolved.get("semantic_memory_id")
    prior_conf = resolved.get("prior_confidence")
    also_closed: List[str] = []
    try:
        if body.choice != "depends" and semantic_id:
            backend = _get_backend()
            # Raises when the store is unreachable; None = the user deleted the memory.
            exists = backend.read_memory_text(str(semantic_id)) is not None
            if exists and body.choice == "accept_new":
                # The new info wins → the semantic was wrong; drop it.
                backend.delete_memory(memory_id=str(semantic_id), user_id=user_id)
                exists = False
            elif exists and prior_conf is not None:
                # The established memory wins → restore its pre-drift confidence.
                _require_persisted(
                    backend.update_metadata(str(semantic_id), {"confidence": float(prior_conf)})
                )
            if not exists:
                also_closed = conflict_store.close_for_memory(
                    user_id=user_id, semantic_memory_id=str(semantic_id)
                )
        # "depends" → leave the semantic as-is; the resolution row records the review.
    except Exception as exc:  # noqa: BLE001 — release the claim so the user can retry
        conflict_store.reopen(conflict_id=conflict_id, user_id=user_id)
        raise HTTPException(
            status_code=502, detail="Memory store unavailable — the conflict is still open"
        ) from exc

    audit_store.record(
        user_id=user_id,
        cycle="drift",
        action="resolve_conflict",
        target_kind="semantic",
        target_id=str(semantic_id) if semantic_id else None,
        after_state={"choice": body.choice},
    )
    return {"status": "resolved", "choice": body.choice, "also_closed": also_closed}


# --------------------------------------------------------------------------- #
# Procedural approvals
# --------------------------------------------------------------------------- #
@router.get("/memory/dreaming/procedural")
def list_procedural(request: Request, user_id: str = Depends(current_user_id)) -> Dict[str, Any]:
    rows = _store(request, "procedural_store").list_for_user(user_id)
    rules = [
        {
            "rule_key": r["rule_key"],
            "rule_text": r.get("rule_text", ""),
            "tier": r.get("tier"),
            "status": r.get("status"),
            "confidence": r.get("confidence"),
            "evidence": r.get("evidence") or {},
            "updated_at": r.get("updated_at"),
        }
        for r in rows
    ]
    return {"rules": rules}


def _set_procedural_status(
    request: Request, user_id: str, rule_key: str, new_status: str
) -> Dict[str, Any]:
    store = _store(request, "procedural_store")
    existing = store.get(user_id, rule_key)
    if existing is None:
        raise HTTPException(status_code=404, detail="Rule not found")
    # Only a surfaced (proposed) rule can be approved/rejected — never an immature
    # observing candidate or an already-decided rule.
    if existing.get("status") != "proposed":
        raise HTTPException(status_code=409, detail="Rule is not awaiting approval")
    updated = store.set_status(user_id=user_id, rule_key=rule_key, status=new_status)
    invalidate_procedural_cache(user_id)  # active set changed → drop the prompt cache
    return {"status": (updated or {}).get("status", new_status), "rule_key": rule_key}


@router.post("/memory/dreaming/procedural/{rule_key}/approve")
def approve_procedural(
    rule_key: str, request: Request, user_id: str = Depends(current_user_id)
) -> Dict[str, Any]:
    return _set_procedural_status(request, user_id, rule_key, "active")


@router.post("/memory/dreaming/procedural/{rule_key}/reject")
def reject_procedural(
    rule_key: str, request: Request, user_id: str = Depends(current_user_id)
) -> Dict[str, Any]:
    return _set_procedural_status(request, user_id, rule_key, "rejected")


# --------------------------------------------------------------------------- #
# Undo feed
# --------------------------------------------------------------------------- #
@router.get("/memory/dreaming/audit")
def list_audit(request: Request, user_id: str = Depends(current_user_id)) -> Dict[str, Any]:
    rows = _store(request, "memory_audit_store").list_reversible(user_id=user_id)
    items = []
    for r in rows:
        try:
            text = _memory_text(_get_backend(), r)
        except Exception as exc:  # noqa: BLE001 — store unreachable: show the entry without its text
            logger.warning("Undo entry text unavailable: %s", exc)
            text = ""
        # A changed memory that was deleted since then has nothing left to undo.
        if text is None and r.get("action") in _IN_PLACE_ACTIONS:
            continue
        items.append({
            "audit_id": r["audit_id"],
            "text": text or "",
            "cycle": r.get("cycle"),
            "action": r.get("action"),
            "target_kind": r.get("target_kind"),
            "target_id": r.get("target_id"),
            "before_state": r.get("before_state"),  # the user's own data — safe to show
            "after_state": r.get("after_state"),
            "created_at": r.get("created_at"),
            "reversible_until": r.get("reversible_until"),
        })
    return {"reversible": items}


@router.post("/memory/dreaming/audit/{audit_id}/undo")
def undo_action(
    audit_id: str, request: Request, user_id: str = Depends(current_user_id)
) -> Dict[str, Any]:
    audit_store = _store(request, "memory_audit_store")
    row = audit_store.get(audit_id=audit_id, user_id=user_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Audit entry not found")

    reversible_until = row.get("reversible_until")
    if reversible_until is None:
        raise HTTPException(status_code=409, detail="Action is not reversible")
    if isinstance(reversible_until, datetime):
        ru = reversible_until if reversible_until.tzinfo else reversible_until.replace(tzinfo=timezone.utc)
        if ru <= datetime.now(timezone.utc):
            raise HTTPException(status_code=410, detail="Undo window has expired")

    before = row.get("before_state") or {}
    after = row.get("after_state") or {}
    action = row.get("action")
    target_id = row.get("target_id")

    # Claim first (atomic: guarded on reversible_until IS NOT NULL) so two concurrent
    # undos can't both restore; release the claim if the reversal itself fails.
    if not audit_store.mark_undone(audit_id=audit_id, user_id=user_id):
        raise HTTPException(status_code=409, detail="Action was already undone")

    try:
        backend = _get_backend()
        if (
            action in _IN_PLACE_ACTIONS
            and target_id
            and backend.read_memory_text(str(target_id)) is None
        ):
            # Stays claimed, so the entry leaves the list.
            raise HTTPException(status_code=410, detail="The memory no longer exists")
        if action == "delete":
            # Re-insert the forgotten memory verbatim from its snapshot.
            text = str(before.get("text") or "")
            if text:
                backend.restore_memory(user_id, text=text, metadata=before.get("metadata") or {})
        elif action == "lower_confidence" and target_id:
            _require_persisted(
                backend.update_metadata(
                    str(target_id), {"confidence": float(before.get("confidence", 1.0))}
                )
            )
        elif action == "promote" and target_id:
            backend.delete_memory(memory_id=str(target_id), user_id=user_id)
            _store(request, "memory_conflict_store").close_for_memory(
                user_id=user_id, semantic_memory_id=str(target_id)
            )
            for src in after.get("source_episodic_ids") or []:
                backend.update_metadata(str(src), {"epiphany_contributor": False})
        elif action == "anchor" and target_id:
            # Revert a bootstrapped preference belief (Cycle E) to a plain episodic.
            patch: Dict[str, Any] = {
                "cognitive_tier": before.get("cognitive_tier", "episodic"),
                "anchored_preference": False,
                "source_episodic_ids": [],
                "epiphany_at": None,
            }
            if before.get("confidence") is not None:
                patch["confidence"] = float(before["confidence"])
            _require_persisted(backend.update_metadata(str(target_id), patch))
        elif action == "propose" and target_id:
            # Revert a matured procedural rule.
            procedural = getattr(request.app.state, "procedural_store", None)
            if procedural is not None:
                procedural.set_status(user_id=user_id, rule_key=str(target_id), status="reverted")
                invalidate_procedural_cache(user_id)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 — keep the undo window open for a retry
        audit_store.restore_reversible(
            audit_id=audit_id, user_id=user_id, reversible_until=reversible_until
        )
        raise HTTPException(
            status_code=502, detail="Memory store unavailable — nothing was undone"
        ) from exc

    audit_store.record(
        user_id=user_id,
        cycle=str(row.get("cycle") or "drift"),
        action="undo",
        target_kind=row.get("target_kind"),
        target_id=target_id,
        before_state={"undid_audit_id": audit_id, "undid_action": action},
    )
    return {"status": "undone", "audit_id": audit_id}


# --------------------------------------------------------------------------- #
# Admin-aggregated metrics (PII-safe)
# --------------------------------------------------------------------------- #
@router.get("/admin/dreaming-metrics")
def admin_dreaming_metrics(request: Request, _admin=Depends(require_admin)) -> Dict[str, Any]:
    conflict_store = _store(request, "memory_conflict_store")
    procedural_store = _store(request, "procedural_store")
    audit_store = _store(request, "memory_audit_store")
    run_store = _store(request, "heartbeat_run_store")

    run_stats = run_store.aggregate_task_stats(DREAMING_TASK_NAME)
    conflict_metrics = conflict_store.aggregate_metrics()
    procedural_metrics = procedural_store.aggregate_metrics()
    audit_metrics = audit_store.aggregate_metrics()

    cycles_run = int(run_stats.get("count", 0))
    total_tokens = int(run_stats.get("total_tokens", 0))
    open_conflicts = int(conflict_metrics.get("open", 0))
    proposed_procedural = int(procedural_metrics.get("proposed_pending", 0))
    by_action = audit_metrics.get("by_action", {})

    try:
        vector_count = _get_backend().count_points()
    except Exception:  # noqa: BLE001
        vector_count = 0

    return {
        "cycles_run": cycles_run,
        "vector_count": vector_count,
        "total_tokens": total_tokens,
        "avg_tokens_per_cycle": round(total_tokens / cycles_run, 1) if cycles_run else 0,
        "pending_resolutions": {
            "open_conflicts": open_conflicts,
            "proposed_procedural": proposed_procedural,
            "total": open_conflicts + proposed_procedural,
        },
        "deletion_count": int(by_action.get("delete", 0)),
        "promotion_count": int(by_action.get("promote", 0)),
        "run_status": run_stats.get("by_status", {}),
    }
