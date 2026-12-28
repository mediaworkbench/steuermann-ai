"""Several parts of the app open the database at the same moment after a start."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from backend import db


@pytest.fixture
def own_pools(monkeypatch, isolated_db_dsn):
    monkeypatch.setenv("DATABASE_URL", isolated_db_dsn)
    monkeypatch.setattr(db, "_shared_pools", {})
    yield
    for pool in db._shared_pools.values():
        pool.close()


def test_simultaneous_schema_setup_does_not_deadlock(isolated_db_dsn):
    """Separate pools stand for separate processes (LangGraph and FastAPI)."""
    workers = 4
    barrier = Barrier(workers)

    def connect(_):
        barrier.wait()
        db.DatabasePool(db.DatabaseConfig(dsn=isolated_db_dsn, minconn=1, maxconn=2)).close()

    with ThreadPoolExecutor(workers) as executor:
        for _ in range(3):
            list(executor.map(connect, range(workers)))  # raises if one was cancelled


def test_one_process_shares_one_pool(own_pools):
    with ThreadPoolExecutor(4) as executor:
        pools = list(executor.map(lambda _: db.init_db_pool(), range(4)))
    assert len({id(pool) for pool in pools}) == 1

    pools[0].close()
    assert db.init_db_pool() is not pools[0]


def test_failed_connection_is_tried_again(monkeypatch):
    from universal_agentic_framework.orchestration import procedural_node
    from universal_agentic_framework.orchestration.helpers import tool_calling_mode

    monkeypatch.setattr(procedural_node, "_procedural_store", None)
    monkeypatch.setattr(tool_calling_mode, "_probe_store", None)

    def unreachable():
        raise RuntimeError("database unreachable")

    monkeypatch.setattr(db, "init_db_pool", unreachable)
    assert procedural_node._get_store() is None
    assert tool_calling_mode._get_probe_store() is None

    monkeypatch.setattr(db, "init_db_pool", object)
    assert procedural_node._get_store() is not None
    assert tool_calling_mode._get_probe_store() is not None
