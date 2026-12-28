"""Keep the knowledge base in step with a watched document directory."""

from pathlib import Path
import threading
import time
from typing import Dict, List, Tuple

from universal_agentic_framework.ingestion.service import IngestionService
from universal_agentic_framework.monitoring.logging import get_logger

logger = get_logger(__name__)

# (mtime_ns, size): cheap enough to compare for every file on every pass.
FileSignature = Tuple[int, int]

# Reading a file also raises events (opened, closed_no_write); reacting to those would
# make every pass trigger the next one.
_CHANGE_EVENTS = frozenset({"created", "modified", "moved", "deleted", "closed"})


class DirectorySync:
    """Compares the directory with what was last ingested and applies the difference.

    Filesystem events only wake the loop. Every pass looks at the whole directory, so
    added, changed, renamed and deleted files (and folders) take the same path, and an
    event that got lost — common on network and Docker Desktop mounts — is caught by the
    next periodic pass.
    """

    def __init__(self, service: IngestionService, *, interval: float = 30.0, settle: float = 1.0):
        self.service = service
        self.interval = interval
        self.settle = settle
        self._known: Dict[Path, FileSignature] = {}
        self._had_entries = False
        self._wake = threading.Event()

    def dispatch(self, event) -> None:
        """Watchdog handler entry point."""
        if event.event_type in _CHANGE_EVENTS:
            self._wake.set()

    def initial_sync(self) -> Dict:
        """Ingest what is there and drop entries whose file went away while not watching."""
        before = self._scan()
        stats = self.service.ingest_directory()
        done = {r["file"] for r in stats["files"] if r["status"] in ("success", "skipped")}
        # Anything that failed stays unknown, so the next pass tries it again.
        self._known = {path: sig for path, sig in before.items() if str(path) in done}
        if before:
            self.service.claim_files(list(before))
            stats["removed"] = self.service.remove_missing_files()
        else:
            logger.warning("No documents in the source directory; keeping existing entries")
        self._had_entries = self.service.has_entries()
        return stats

    def run_forever(self) -> None:
        while True:
            self._wake.wait(timeout=self.interval)
            self._wake.clear()
            try:
                self.sync_once()
            except Exception as exc:  # noqa: BLE001 — one bad pass must not end the watcher
                logger.error("Directory sync failed", error=str(exc))

    def sync_once(self) -> None:
        """Apply the changes since the last pass."""
        if not self.service.config.source_path.is_dir():
            logger.warning("Source directory unavailable; keeping existing entries")
            return

        if not self.service.has_entries() and self._had_entries:
            self._had_entries = False
            if self._known:
                logger.warning("The knowledge base was emptied; ingesting all documents again")
                self._known.clear()

        current = self._scan()
        changed = [path for path, sig in current.items() if self._known.get(path) != sig]
        if changed:
            # Leave files that are still being written for the next pass.
            time.sleep(self.settle)
            for path in changed:
                if self._signature(path) == current[path]:
                    self._ingest(path, current[path])
                else:
                    self._wake.set()

        # After ingesting, so a renamed document is never missing in between.
        for path in [p for p in self._known if p not in current]:
            if self.service.is_missing(path):
                if self.service.delete_file_from_collection(path)["status"] == "success":
                    del self._known[path]

        # Never reset here: entries that vanished during this pass must count as lost in the next.
        if changed and not self._had_entries:
            self._had_entries = self.service.has_entries()

    def _ingest(self, path: Path, signature: FileSignature) -> None:
        try:
            result = self.service.ingest_file(path)
        except Exception as exc:  # noqa: BLE001 — e.g. embedding provider offline
            logger.error("Auto-ingestion failed; will retry", file=str(path), error=str(exc))
            return
        # A file that cannot be parsed is remembered too: retrying is pointless until it changes.
        self._known[path] = signature
        logger.info("Auto-ingestion finished", file=str(path), status=result["status"])

    def _scan(self) -> Dict[Path, FileSignature]:
        files: List[Path] = self.service._find_files()
        return {path: sig for path in files if (sig := self._signature(path)) is not None}

    @staticmethod
    def _signature(path: Path) -> FileSignature | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size
