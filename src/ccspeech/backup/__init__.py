"""Immutable snapshot backups, archive ledger, verified eviction and restore.

Implements the runtime side of ``docs/vast_backup_protocol.md``. The remote is
abstract: ``RcloneRemote`` drives the authorized Drive remote with a
copy/check-only command allowlist; ``LocalDirRemote`` is a filesystem stand-in
used by tests (with fault injection). Nothing here deletes remote files.
"""
from .ledger import Ledger
from .remote import LocalDirRemote, RcloneRemote, RemoteError
from .snapshot import (BackupError, build_snapshot, publish_snapshot, sha256_file,
                       verify_reference_chain)
from .retention import RestoreError, RetentionError, evict, recover_evictions, restore_files
from .queue import BackupBacklog, UploadWorker
from .space import SpaceError, ensure_space
from .control import bootstrap_control, code_identity, latest_verified_state, publish_control

__all__ = ["Ledger", "LocalDirRemote", "RcloneRemote", "RemoteError", "BackupError", "build_snapshot",
           "publish_snapshot", "sha256_file", "verify_reference_chain", "RestoreError", "RetentionError",
           "evict", "recover_evictions", "restore_files", "BackupBacklog", "UploadWorker", "SpaceError",
           "ensure_space", "bootstrap_control", "code_identity", "latest_verified_state", "publish_control"]
