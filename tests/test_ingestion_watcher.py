"""The watcher must follow added, changed, renamed and deleted files."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from qdrant_client import QdrantClient

from universal_agentic_framework.ingestion import IngestionConfig, IngestionService
from universal_agentic_framework.ingestion.watcher import DirectorySync

GREEN = "The lighthouse in the small harbour town was painted green many years ago."
VIOLET = "The lighthouse in the small harbour town was painted violet only last summer."


class _Embedder:
    def __init__(self):
        self.fail = False

    def encode(self, texts, **_):
        if self.fail:
            raise RuntimeError("embedding provider unreachable")
        return np.array([[0.1] * 8 for _ in ([texts] if isinstance(texts, str) else texts)])


@pytest.fixture
def make_service():
    """Services that share one real (in-memory) Qdrant, so filters are really evaluated."""
    client = QdrantClient(":memory:")
    embedder = _Embedder()

    def build(source: Path) -> IngestionService:
        service = IngestionService(
            IngestionConfig(
                source_path=source,
                file_patterns=["**/*.md", "**/*.txt"],
                collection_name="corpus",
                collection_description="",
                target_language="en",
                embedding_model="test",
                embedding_dimension=8,
            )
        )
        service.test_embedder = embedder
        return service

    with (
        patch("universal_agentic_framework.ingestion.service.QdrantClient", return_value=client),
        patch("universal_agentic_framework.ingestion.service.build_embedding_provider", return_value=embedder),
    ):
        yield build


def _entries(service) -> dict[str, str]:
    points, _ = service.qdrant.scroll("corpus", limit=100)
    return {p.payload["file_path"]: p.payload["text"] for p in points}


def _watch(service) -> DirectorySync:
    sync = DirectorySync(service, settle=0)
    sync.initial_sync()
    return sync


def test_follows_added_changed_renamed_and_deleted_files(tmp_path, make_service):
    service = make_service(tmp_path)
    (tmp_path / "keep.md").write_text(GREEN)
    sync = _watch(service)

    (tmp_path / "a.md").write_text(GREEN)
    sync.sync_once()
    assert "green" in _entries(service)["a.md"]

    (tmp_path / "a.md").write_text(VIOLET)
    sync.sync_once()
    assert "violet" in _entries(service)["a.md"]

    (tmp_path / "a.md").rename(tmp_path / "b.md")
    sync.sync_once()
    assert set(_entries(service)) == {"keep.md", "b.md"}

    (tmp_path / "b.md").unlink()
    sync.sync_once()
    assert set(_entries(service)) == {"keep.md"}


def test_follows_a_renamed_folder(tmp_path, make_service):
    service = make_service(tmp_path)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "a.md").write_text(GREEN)
    sync = _watch(service)

    (tmp_path / "old").rename(tmp_path / "new")
    sync.sync_once()
    assert set(_entries(service)) == {"new/a.md"}


def test_unchanged_files_are_not_processed_again(tmp_path, make_service):
    service = make_service(tmp_path)
    (tmp_path / "a.md").write_text(GREEN)
    sync = _watch(service)
    with patch.object(service, "ingest_file") as ingest:
        sync.sync_once()
    ingest.assert_not_called()


def test_failed_ingestion_is_retried(tmp_path, make_service):
    service = make_service(tmp_path)
    (tmp_path / "a.md").write_text(GREEN)
    service.test_embedder.fail = True
    sync = _watch(service)
    assert _entries(service) == {}

    sync.sync_once()
    assert _entries(service) == {}

    service.test_embedder.fail = False
    sync.sync_once()
    assert set(_entries(service)) == {"a.md"}


def test_file_that_is_still_being_written_waits_for_the_next_pass(tmp_path, make_service):
    service = make_service(tmp_path)
    (tmp_path / "keep.md").write_text(GREEN)
    sync = _watch(service)
    doc = tmp_path / "a.md"
    doc.write_text("partial")

    with patch(
        "universal_agentic_framework.ingestion.watcher.time.sleep",
        side_effect=lambda _s: doc.write_text(GREEN),
    ):
        sync.sync_once()
    assert "a.md" not in _entries(service)
    assert sync._wake.is_set()

    sync.sync_once()
    assert "green" in _entries(service)["a.md"]


def test_start_removes_entries_of_files_deleted_while_stopped(tmp_path, make_service):
    (tmp_path / "keep.md").write_text(GREEN)
    (tmp_path / "gone.md").write_text(GREEN)
    _watch(make_service(tmp_path))
    (tmp_path / "gone.md").unlink()

    service = make_service(tmp_path)
    assert DirectorySync(service).initial_sync()["removed"] == 1
    assert set(_entries(service)) == {"keep.md"}


def test_start_keeps_documents_ingested_from_another_directory(tmp_path, make_service):
    corpus, other = tmp_path / "corpus", tmp_path / "other"
    corpus.mkdir()
    other.mkdir()
    (corpus / "keep.md").write_text(GREEN)
    (other / "extra.md").write_text(GREEN)
    make_service(other).ingest_directory()

    service = make_service(corpus)
    _watch(service)
    assert set(_entries(service)) == {"keep.md", "extra.md"}


def test_start_takes_over_documents_first_ingested_through_another_path(tmp_path, make_service):
    """Ingested from the host, then watched in the container: same files, other mount."""
    host, container = tmp_path / "host", tmp_path / "container"
    host.mkdir()
    (host / "keep.md").write_text(GREEN)
    (host / "gone.md").write_text(GREEN)
    make_service(host).ingest_directory()
    host.rename(container)

    _watch(make_service(container))
    (container / "gone.md").unlink()
    service = make_service(container)
    _watch(service)
    assert set(_entries(service)) == {"keep.md"}


def test_missing_or_empty_directory_never_empties_the_knowledge_base(tmp_path, make_service):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text(GREEN)
    service = make_service(corpus)
    sync = _watch(service)

    (corpus / "a.md").rename(tmp_path / "aside.md")
    _watch(make_service(corpus))  # restart with an empty mount
    assert set(_entries(service)) == {"a.md"}

    corpus.rmdir()
    sync.sync_once()  # directory vanished while running
    assert set(_entries(service)) == {"a.md"}


@pytest.mark.parametrize("collection_deleted", [True, False])
def test_reads_everything_again_after_the_knowledge_base_was_emptied(tmp_path, make_service, collection_deleted):
    (tmp_path / "a.md").write_text(GREEN)
    service = make_service(tmp_path)
    sync = _watch(service)

    service.qdrant.delete_collection("corpus")
    if not collection_deleted:
        service._ensure_collection()
    (tmp_path / "b.md").write_text(VIOLET)
    sync.sync_once()

    assert _entries(service) == {"a.md": GREEN, "b.md": VIOLET}


def test_notices_that_the_knowledge_base_was_emptied_during_a_pass(tmp_path, make_service):
    (tmp_path / "a.md").write_text(GREEN)
    service = make_service(tmp_path)
    sync = _watch(service)
    (tmp_path / "b.md").write_text(VIOLET)

    def emptied_right_after(path, signature, ingest=sync._ingest):
        ingest(path, signature)
        service.clear_collection()

    with patch.object(sync, "_ingest", emptied_right_after):
        sync.sync_once()
    sync.sync_once()

    assert _entries(service) == {"a.md": GREEN, "b.md": VIOLET}


def test_documents_without_text_are_not_read_again_on_every_pass(tmp_path, make_service):
    (tmp_path / "blank.md").write_text("  ")
    service = make_service(tmp_path)
    sync = _watch(service)
    sync.sync_once()
    with patch.object(service, "ingest_file") as ingest:
        sync.sync_once()
    ingest.assert_not_called()


def test_unreadable_file_is_not_treated_as_missing(tmp_path):
    with patch.object(Path, "stat", side_effect=PermissionError):
        assert IngestionService.is_missing(tmp_path / "a.md") is False
    assert IngestionService.is_missing(tmp_path / "a.md") is True


def test_reading_a_file_does_not_wake_the_loop(tmp_path, make_service):
    sync = DirectorySync(make_service(tmp_path))
    for kind in ("opened", "closed_no_write"):
        sync.dispatch(SimpleNamespace(event_type=kind))
    assert not sync._wake.is_set()
    for kind in ("created", "modified", "moved", "deleted"):
        sync._wake.clear()
        sync.dispatch(SimpleNamespace(event_type=kind))
        assert sync._wake.is_set()


def test_single_files_do_not_replace_each_other(tmp_path, make_service):
    for name in ("one.md", "two.md"):
        (tmp_path / name).write_text(GREEN)
        make_service(tmp_path / name).ingest_directory()
    service = make_service(tmp_path)
    assert set(_entries(service)) == {"one.md", "two.md"}


def test_validate_command_needs_no_services(tmp_path, monkeypatch):
    """It only parses: no Qdrant, no embedding provider, exit code 0 for good files."""
    from universal_agentic_framework.cli import ingest as cli

    monkeypatch.setenv("PROFILE_ID", "starter")
    (tmp_path / "a.md").write_text(GREEN)
    parser = cli.create_parser()
    with (
        patch("universal_agentic_framework.ingestion.service.QdrantClient") as qdrant,
        patch("universal_agentic_framework.ingestion.service.build_embedding_provider") as embedder,
    ):
        args = parser.parse_args(["validate", "--source", str(tmp_path)])
        assert args.func(args) == 0
    qdrant.assert_not_called()
    embedder.assert_not_called()
