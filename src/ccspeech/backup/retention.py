"""Verified local eviction, crash recovery and hash-verified restoration.

Eviction applies only to explicit inactive files of a completed job whose
completion snapshot is verified and whose archived SHA256 equals the local
bytes. Pinned source weights/memories, active jobs, symlinks and paths outside
the campaign are refused. The archive locator is persisted BEFORE unlinking;
``recover_evictions`` completes or reconciles interrupted evictions. Nothing
here touches remote files.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import uuid

from .snapshot import BackupError, safe_relative, sha256_file, verify_reference_chain
from .space import MINIMUM_RESERVE_BYTES, ensure_space


class RetentionError(RuntimeError):
    pass


class RestoreError(RuntimeError):
    pass


def _job_lock_free(directory: Path) -> bool:
    lock_path = directory / ".run.lock"
    if not lock_path.exists():
        return True
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(lock, fcntl.LOCK_UN)
        return True


@contextmanager
def retention_lock(ledger):
    """Campaign-wide lock serializing eviction and eviction recovery."""
    path = ledger.path.parent / "retention.lock"
    with path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _eligibility(root: Path, data: dict, job_key: str, relative: str, remote, *, job_directory: str) -> dict:
    """Raise RetentionError unless ``relative`` may be evicted now."""
    job = data["jobs"].get(job_key)
    if job is None:
        raise RetentionError(f"Unknown job: {job_key}")
    if job.get("active"):
        raise RetentionError("Refusing to evict files of an active job")
    if not (job["status"].get("trained") and job["status"].get("evaluated") and job["status"].get("backed_up")):
        raise RetentionError("Only trained, evaluated and verified-backed-up jobs may be evicted")
    completion = job.get("completion_snapshot")
    if not completion or data["snapshots"].get(completion, {}).get("state") != "verified":
        raise RetentionError("The job's completion snapshot is not verified")
    try:
        directory = safe_relative(root, job_directory)
        path = safe_relative(root, relative)
    except BackupError as error:
        raise RetentionError(str(error)) from error
    if not _job_lock_free(directory):
        raise RetentionError("The job directory is locked by a live process")
    if relative in set(data.get("pinned", [])):
        raise RetentionError(f"Refusing to evict pinned artifact: {relative}")
    if not relative.startswith(job_directory.rstrip("/") + "/"):
        raise RetentionError(f"Path is outside the job directory: {relative}")
    if path.is_symlink():
        raise RetentionError(f"Refusing symlink: {relative}")
    completion_files = {entry["path"]: entry for entry in data["snapshots"][completion]["manifest"]["files"]}
    record = job["files"].get(relative)
    if relative not in completion_files or record is None or "archive" not in record:
        raise RetentionError(f"No verified completion archive for {relative}")
    if record["sha256"] != completion_files[relative]["sha256"]:
        raise RetentionError(f"Archive locator differs from the completion snapshot: {relative}")
    try:
        # Receipt, manifest AND the origin payload's remote hash must check out.
        verify_reference_chain(data, remote, record["archive"]["snapshot_id"], record["archive"]["path"],
                               record["sha256"])
    except BackupError as error:
        raise RetentionError(f"Archive is not restorable: {error}") from error
    return record


def evict(root: Path, ledger, job_key: str, paths: list[str], *, job_directory: str, remote,
          crash_hook=None) -> list[str]:
    """Evict verified local copies; returns the evicted relative paths."""
    root = Path(root).resolve()
    evicted = []
    with retention_lock(ledger):
        for relative in paths:
            data = ledger.read()
            record = _eligibility(root, data, job_key, relative, remote, job_directory=job_directory)
            if record.get("residency") == "evicted":
                continue
            path = safe_relative(root, relative)
            if not path.is_file():
                raise RetentionError(f"Local file missing but not recorded as evicted: {relative}")
            if sha256_file(path) != record["sha256"]:
                raise RetentionError(f"Local bytes differ from the verified archive: {relative}")
            with ledger.transaction() as live:
                live["jobs"][job_key]["files"][relative]["residency"] = "evicting"
            if crash_hook:
                crash_hook("before_unlink", relative)
            path.unlink()
            if crash_hook:
                crash_hook("after_unlink", relative)
            with ledger.transaction() as live:
                live["jobs"][job_key]["files"][relative]["residency"] = "evicted"
            evicted.append(relative)
    return evicted


def recover_evictions(root: Path, ledger, remote=None) -> dict:
    """Reconcile interrupted evictions, revalidating every protection.

    A still-present file is unlinked only if it remains eligible now (inactive,
    unpinned, unlocked, verified, restorable, same bytes); otherwise it is kept
    and marked local again. A missing file is recorded as evicted only when its
    archive is restorable; otherwise recovery is blocked.
    """
    root = Path(root).resolve()
    result = {"completed": [], "reconciled_missing": [], "kept_local": []}
    with retention_lock(ledger):
        data = ledger.read()
        for job_key, job in data["jobs"].items():
            for relative, record in job["files"].items():
                if record.get("residency") != "evicting":
                    continue
                path = safe_relative(root, relative)
                try:
                    if remote is None:
                        raise RetentionError("No remote available to revalidate the archive")
                    if not job.get("directory"):
                        raise RetentionError("Job directory unknown; cannot revalidate protections")
                    _eligibility(root, data, job_key, relative, remote, job_directory=job["directory"])
                    eligible = True
                except RetentionError:
                    eligible = False
                if path.is_file():
                    if eligible and sha256_file(path) == record["sha256"]:
                        path.unlink()
                        state = "evicted"
                        result["completed"].append(relative)
                    else:
                        state = "local"
                        result["kept_local"].append(relative)
                else:
                    if not eligible:
                        raise RestoreError(f"Interrupted eviction lost {relative} and its archive is not "
                                           "currently verifiable; recovery is blocked")
                    state = "evicted"
                    result["reconciled_missing"].append(relative)
                with ledger.transaction() as live:
                    live["jobs"][job_key]["files"][relative]["residency"] = state
    return result


def restore_files(root: Path, ledger, remote, job_key: str, paths: list[str], *, staging_root: Path,
                  reserve_bytes: int = MINIMUM_RESERVE_BYTES,
                  minimum_reserve: int = MINIMUM_RESERVE_BYTES) -> list[str]:
    """Restore archived files after verifying receipt, manifest and SHA256.

    A missing or corrupted archive raises :class:`RestoreError`; callers must
    treat that as a recovery blocker, never as a reason to retrain.
    """
    root = Path(root).resolve()
    restored = []
    data = ledger.read()
    job = data["jobs"].get(job_key)
    if job is None:
        raise RestoreError(f"Unknown job: {job_key}")
    for relative in paths:
        record = job["files"].get(relative)
        if record is None or "archive" not in record:
            raise RestoreError(f"No archive locator for {relative}")
        destination = safe_relative(root, relative)
        if destination.is_file():
            if sha256_file(destination) != record["sha256"]:
                raise RestoreError(f"Refusing to overlay mismatching local file: {relative}")
            continue
        locator = record["archive"]
        try:
            origin = verify_reference_chain(data, remote, locator["snapshot_id"], locator["path"],
                                            record["sha256"])
        except BackupError as error:
            raise RestoreError(str(error)) from error
        ensure_space(root, record["size"], reserve_bytes, minimum_reserve=minimum_reserve)
        temporary = Path(staging_root) / f".restore-{uuid.uuid4().hex}"
        try:
            remote.download_file(f"snapshots/{origin['snapshot_id']}/payload/{origin['path']}", temporary)
            if sha256_file(temporary) != record["sha256"]:
                raise RestoreError(f"Downloaded SHA256 differs for {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temporary, destination)
        except RestoreError:
            raise
        except Exception as error:
            raise RestoreError(f"Archive unavailable for {relative}: {error}") from error
        finally:
            if temporary.exists():
                temporary.unlink()
        with ledger.transaction() as live:
            live["jobs"][job_key]["files"][relative]["residency"] = "local"
        restored.append(relative)
    return restored
