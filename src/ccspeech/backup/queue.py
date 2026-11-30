"""One background upload worker with at most one pending/in-flight snapshot."""
from __future__ import annotations

import threading


class BackupBacklog(RuntimeError):
    """Raised when a second snapshot is submitted while one is pending."""


class UploadWorker:
    def __init__(self, publish):
        self._publish = publish
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.pending: str | None = None
        self.error: BaseException | None = None
        self.completed: list[str] = []

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def submit(self, snapshot_dir) -> None:
        with self._lock:
            if self.error is not None:
                raise RuntimeError("A previous backup failed; resolve it before new uploads") from self.error
            if self._thread is not None and self._thread.is_alive():
                raise BackupBacklog(f"Upload already pending: {self.pending}")
            self.pending = str(snapshot_dir)
            self._thread = threading.Thread(target=self._run, args=(snapshot_dir,), daemon=True)
            self._thread.start()

    def _run(self, snapshot_dir) -> None:
        try:
            self._publish(snapshot_dir)
            with self._lock:
                self.completed.append(str(snapshot_dir))
        except BaseException as error:  # Surfaced by wait()/submit(); blocks admission.
            with self._lock:
                self.error = error
        finally:
            with self._lock:
                self.pending = None

    def wait(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                raise TimeoutError("Upload still in flight")
        if self.error is not None:
            raise RuntimeError("Backup upload failed") from self.error

    def clear_error(self) -> None:
        """Allow an explicit retry after the operator has inspected the failure."""
        with self._lock:
            self.error = None
