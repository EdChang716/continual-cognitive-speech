"""Immutable snapshot, archive-ledger, retention and restore contract tests."""
import json
import os
from pathlib import Path
import subprocess
import threading

import pytest

from ccspeech.backup import (BackupBacklog, BackupError, Ledger, LocalDirRemote, RcloneRemote, RemoteError,
                             RestoreError, RetentionError, SpaceError, UploadWorker, build_snapshot, ensure_space,
                             evict, publish_snapshot, recover_evictions, restore_files, sha256_file,
                             verify_reference_chain)
from ccspeech.backup.snapshot import register_staged

SMALL = {"reserve_bytes": 1, "minimum_reserve": 1}


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "campaign"
    (root / "jobs/run").mkdir(parents=True)
    (root / "jobs/run/stage").mkdir()
    (root / "jobs/run/stage/best.pt").write_bytes(b"best-weights")
    (root / "jobs/run/stage/last.pt").write_bytes(b"last-resume-state")
    (root / "jobs/run/result.json").write_text("{}")
    ledger = Ledger(root / "ledger/ledger.json", "camp")
    remote = LocalDirRemote(tmp_path / "remote")
    return root, tmp_path / "staging", ledger, remote


FILES = ["jobs/run/result.json", "jobs/run/stage/best.pt", "jobs/run/stage/last.pt"]


def _snapshot(env, label="complete", files=FILES, **kwargs):
    root, staging, ledger, _ = env
    return build_snapshot(root, staging, ledger, kind="target", job_key="run", label=label, files=files,
                          metadata={}, **kwargs)


def _completed(env):
    root, staging, ledger, remote = env
    ledger.update_job("run", directory="jobs/run", status={"trained": True, "evaluated": True})
    snapshot = _snapshot(env)
    publish_snapshot(snapshot, remote, ledger)
    with ledger.transaction() as data:
        data["jobs"]["run"]["completion_snapshot"] = snapshot.name
        data["jobs"]["run"]["status"]["backed_up"] = True
    return snapshot


def test_publish_writes_payload_then_receipt_last_and_is_idempotent(env):
    root, staging, ledger, remote = env
    snapshot = _snapshot(env)
    manifest = json.loads((snapshot / "payload/manifest.json").read_text())
    assert {e["path"] for e in manifest["files"]} == set(FILES) and all(e["materialized"] for e in manifest["files"])
    order = []
    original = remote.copy_file
    remote.copy_file = lambda local, target: (order.append(target), original(local, target))
    record = publish_snapshot(snapshot, remote, ledger)
    assert record["state"] == "verified" and order == [f"snapshots/{snapshot.name}/VERIFIED.json"]
    receipt = json.loads((remote.root / f"snapshots/{snapshot.name}/VERIFIED.json").read_text())
    assert receipt["manifest_sha256"] == ledger.snapshot(snapshot.name)["manifest_sha256"]
    assert publish_snapshot(snapshot, remote, ledger)["state"] == "verified"
    assert _snapshot(env, dedupe=False) == snapshot  # Same content -> same immutable snapshot ID.
    referenced = json.loads((_snapshot(env) / "payload/manifest.json").read_text())
    assert not any(entry["materialized"] for entry in referenced["files"])  # Unchanged bytes: references only.


def test_interrupted_upload_is_retryable_without_a_receipt(env):
    root, staging, ledger, _ = env
    remote = LocalDirRemote(env[3].root, fail_after_files=1)
    snapshot = _snapshot(env)
    with pytest.raises(RemoteError):
        publish_snapshot(snapshot, remote, ledger)
    assert ledger.snapshot(snapshot.name)["state"] == "failed"
    assert not (remote.root / f"snapshots/{snapshot.name}/VERIFIED.json").exists()
    remote.fail_after_files = None
    assert publish_snapshot(snapshot, remote, ledger)["state"] == "verified"


def test_failed_check_never_publishes_receipt(env):
    root, staging, ledger, remote = env
    snapshot = _snapshot(env)

    def broken_check(*args, **kwargs):
        raise RemoteError("hash mismatch")
    remote.check_dir = broken_check
    with pytest.raises(RemoteError):
        publish_snapshot(snapshot, remote, ledger)
    assert (remote.root / f"snapshots/{snapshot.name}/payload/manifest.json").exists()
    assert not (remote.root / f"snapshots/{snapshot.name}/VERIFIED.json").exists()


def test_conflicting_immutable_remote_path_fails(env):
    root, staging, ledger, remote = env
    snapshot = _snapshot(env)
    target = remote.root / f"snapshots/{snapshot.name}/payload/jobs/run/stage/best.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"different")
    with pytest.raises(RemoteError, match="Immutable"):
        publish_snapshot(snapshot, remote, ledger)
    assert target.read_bytes() == b"different"


def test_same_size_staged_corruption_is_rejected(env):
    root, staging, ledger, remote = env
    snapshot = _snapshot(env)
    # Atomic replacement keeps the original; then corrupt the staged inode.
    live = root / "jobs/run/stage/best.pt"
    replacement = live.with_suffix(".new")
    replacement.write_bytes(b"best-weights")
    os.replace(replacement, live)
    (snapshot / "payload/jobs/run/stage/best.pt").write_bytes(b"BEST-weights")
    with pytest.raises(BackupError, match="SHA256"):
        publish_snapshot(snapshot, remote, ledger)


def test_orphan_staged_snapshot_is_reconciled(env):
    root, staging, ledger, remote = env
    snapshot = _snapshot(env)
    with ledger.transaction() as data:
        del data["snapshots"][snapshot.name]  # Crash between rename and ledger commit.
    assert _snapshot(env) == snapshot
    assert publish_snapshot(snapshot, remote, ledger)["state"] == "verified"
    manifest = json.loads((snapshot / "payload/manifest.json").read_text())
    manifest["label"] = "edited"
    (snapshot / "payload/manifest.json").write_text(json.dumps(manifest))
    with ledger.transaction() as data:
        del data["snapshots"][snapshot.name]
    with pytest.raises(BackupError):
        register_staged(snapshot, ledger)


def test_refuses_symlinks_transient_files_and_escapes(env):
    root, staging, ledger, remote = env
    (root / "jobs/run/link.pt").symlink_to(root / "jobs/run/stage/best.pt")
    (root / "jobs/run/stage/last.pt.part").write_bytes(b"x")
    for bad in (["jobs/run/link.pt"], ["jobs/run/stage/last.pt.part"], ["../outside"], ["/etc/passwd"]):
        with pytest.raises(BackupError):
            _snapshot(env, files=bad)


def test_deduplicated_references_and_missing_dependencies(env):
    root, staging, ledger, remote = env
    first = _snapshot(env, label="one")
    publish_snapshot(first, remote, ledger)
    (root / "jobs/run/stage/last.pt").write_bytes(b"new-resume-state")
    second = _snapshot(env, label="two")
    manifest = json.loads((second / "payload/manifest.json").read_text())
    by_path = {e["path"]: e for e in manifest["files"]}
    assert not by_path["jobs/run/stage/best.pt"]["materialized"]
    assert by_path["jobs/run/stage/best.pt"]["origin"]["snapshot_id"] == first.name
    assert by_path["jobs/run/stage/last.pt"]["materialized"]
    assert manifest["dependencies"] == [first.name]
    publish_snapshot(second, remote, ledger)
    # Missing parent dependency blocks publication.
    (root / "jobs/run/stage/last.pt").write_bytes(b"third")
    orphan = _snapshot(env, label="three", dependencies=["source__missing"])
    with pytest.raises(BackupError, match="not verified"):
        publish_snapshot(orphan, remote, ledger)
    assert not (remote.root / f"snapshots/{orphan.name}/VERIFIED.json").exists()


def test_reference_to_missing_origin_payload_or_cycle_fails(env):
    root, staging, ledger, remote = env
    first = _snapshot(env, label="one")
    publish_snapshot(first, remote, ledger)
    (remote.root / f"snapshots/{first.name}/payload/jobs/run/stage/best.pt").unlink()
    (root / "jobs/run/stage/last.pt").write_bytes(b"changed")
    second = _snapshot(env, label="two")
    with pytest.raises(BackupError, match="origin payload"):
        publish_snapshot(second, remote, ledger)
    data = ledger.read()
    sha = sha256_file(root / "jobs/run/result.json")
    for a, b in (("a", "b"), ("b", "a")):
        manifest = {"files": [{"path": "x", "sha256": sha, "materialized": False,
                               "origin": {"snapshot_id": b, "path": "x"}}]}
        body = (json.dumps(manifest)).encode()
        import hashlib
        data["snapshots"][a] = {"state": "verified", "manifest_sha256": hashlib.sha256(body).hexdigest(),
                                "manifest": manifest}
        (remote.root / f"snapshots/{a}/payload").mkdir(parents=True)
        (remote.root / f"snapshots/{a}/payload/manifest.json").write_bytes(body)
        (remote.root / f"snapshots/{a}/VERIFIED.json").write_text(json.dumps(
            {"manifest_sha256": hashlib.sha256(body).hexdigest()}))
    with pytest.raises(BackupError, match="Cyclic"):
        verify_reference_chain(data, remote, "a", "x", sha)


def test_eviction_refusals(env):
    root, staging, ledger, remote = env
    ledger.update_job("run", directory="jobs/run", status={"trained": True, "evaluated": False})
    snapshot = _snapshot(env)
    publish_snapshot(snapshot, remote, ledger)
    with ledger.transaction() as data:
        data["jobs"]["run"]["completion_snapshot"] = snapshot.name
        data["jobs"]["run"]["status"]["backed_up"] = True
    args = dict(job_directory="jobs/run", remote=remote)
    with pytest.raises(RetentionError, match="evaluated"):
        evict(root, ledger, "run", ["jobs/run/stage/last.pt"], **args)
    ledger.update_job("run", status={"evaluated": True}, active=True)
    with pytest.raises(RetentionError, match="active"):
        evict(root, ledger, "run", ["jobs/run/stage/last.pt"], **args)
    ledger.update_job("run", active=False)
    ledger.pin(["jobs/run/stage/best.pt"])
    with pytest.raises(RetentionError, match="pinned"):
        evict(root, ledger, "run", ["jobs/run/stage/best.pt"], **args)
    with pytest.raises(RetentionError):
        evict(root, ledger, "run", ["jobs/run/../../escape"], **args)
    (root / "jobs/run/alias.pt").symlink_to(root / "jobs/run/stage/last.pt")
    with pytest.raises(RetentionError):
        evict(root, ledger, "run", ["jobs/run/alias.pt"], **args)
    with ledger.transaction() as data:
        data["snapshots"][snapshot.name]["state"] = "failed"
    with pytest.raises(RetentionError, match="not verified"):
        evict(root, ledger, "run", ["jobs/run/stage/last.pt"], **args)
    with ledger.transaction() as data:
        data["snapshots"][snapshot.name]["state"] = "verified"
    (root / "jobs/run/stage/last.pt").write_bytes(b"modified locally")
    with pytest.raises(RetentionError, match="differ"):
        evict(root, ledger, "run", ["jobs/run/stage/last.pt"], **args)
    assert (root / "jobs/run/stage/last.pt").exists() and (root / "jobs/run/stage/best.pt").exists()
    assert all(path.is_file() for path in (remote.root / "snapshots").rglob("*.pt"))  # Remote untouched.


@pytest.mark.parametrize("moment", ["before_unlink", "after_unlink"])
def test_crash_during_eviction_recovers_without_losing_locator(env, moment):
    root, staging, ledger, remote = env
    _completed(env)

    class Crash(RuntimeError):
        pass

    def hook(event, relative):
        if event == moment:
            raise Crash()
    with pytest.raises(Crash):
        evict(root, ledger, "run", ["jobs/run/stage/last.pt"], job_directory="jobs/run", remote=remote,
              crash_hook=hook)
    record = ledger.job("run")["files"]["jobs/run/stage/last.pt"]
    assert record["residency"] == "evicting" and "archive" in record
    result = recover_evictions(root, ledger, remote)
    assert ledger.job("run")["files"]["jobs/run/stage/last.pt"]["residency"] == "evicted"
    assert not (root / "jobs/run/stage/last.pt").exists()
    assert result["completed" if moment == "before_unlink" else "reconciled_missing"] == ["jobs/run/stage/last.pt"]
    restored = restore_files(root, ledger, remote, "run", ["jobs/run/stage/last.pt"], staging_root=staging, **SMALL)
    assert restored == ["jobs/run/stage/last.pt"]
    assert (root / "jobs/run/stage/last.pt").read_bytes() == b"last-resume-state"


def test_recovery_keeps_files_that_became_protected(env):
    root, staging, ledger, remote = env
    _completed(env)

    def hook(event, relative):
        if event == "before_unlink":
            raise RuntimeError()
    with pytest.raises(RuntimeError):
        evict(root, ledger, "run", ["jobs/run/stage/best.pt"], job_directory="jobs/run", remote=remote, crash_hook=hook)
    ledger.update_job("run", active=True)
    ledger.pin(["jobs/run/stage/best.pt"])
    result = recover_evictions(root, ledger, remote)
    assert result["kept_local"] == ["jobs/run/stage/best.pt"]
    assert (root / "jobs/run/stage/best.pt").read_bytes() == b"best-weights"
    assert ledger.job("run")["files"]["jobs/run/stage/best.pt"]["residency"] == "local"


def test_restore_rejects_bad_download_and_missing_archive(env):
    root, staging, ledger, remote = env
    snapshot = _completed(env)
    evict(root, ledger, "run", ["jobs/run/stage/last.pt"], job_directory="jobs/run", remote=remote)
    payload = remote.root / f"snapshots/{snapshot.name}/payload/jobs/run/stage/last.pt"
    payload.write_bytes(b"tampered-remote-bytes")
    with pytest.raises(RestoreError):
        restore_files(root, ledger, remote, "run", ["jobs/run/stage/last.pt"], staging_root=staging, **SMALL)
    assert not (root / "jobs/run/stage/last.pt").exists()
    payload.unlink()
    with pytest.raises(RestoreError):
        restore_files(root, ledger, remote, "run", ["jobs/run/stage/last.pt"], staging_root=staging, **SMALL)
    # A mismatching local file is never overlaid.
    (root / "jobs/run/stage/best.pt").write_bytes(b"other")
    with pytest.raises(RestoreError, match="overlay"):
        restore_files(root, ledger, remote, "run", ["jobs/run/stage/best.pt"], staging_root=staging, **SMALL)


def test_restore_respects_free_space_reserve(env):
    root, staging, ledger, remote = env
    _completed(env)
    evict(root, ledger, "run", ["jobs/run/stage/last.pt"], job_directory="jobs/run", remote=remote)
    with pytest.raises(SpaceError):
        restore_files(root, ledger, remote, "run", ["jobs/run/stage/last.pt"], staging_root=staging,
                      reserve_bytes=10 ** 18, minimum_reserve=1)


def test_space_reserve_projection():
    assert ensure_space(Path("."), 10, 5, minimum_reserve=1, free_bytes=20)["remaining_after_projection"] == 10
    with pytest.raises(SpaceError):
        ensure_space(Path("."), 10, 15, minimum_reserve=1, free_bytes=20)
    with pytest.raises(SpaceError):  # The 40 GiB minimum applies by default.
        ensure_space(Path("."), 0, 1, free_bytes=39 * 1024 ** 3)


def test_upload_worker_admits_one_pending_snapshot_and_blocks_after_failure():
    release = threading.Event()
    seen = []

    def publish(item):
        seen.append(item)
        release.wait(5)
        if item == "bad":
            raise RuntimeError("upload failed")
    worker = UploadWorker(publish)
    worker.submit("first")
    with pytest.raises(BackupBacklog):
        worker.submit("second")
    release.set()
    worker.wait()
    worker.submit("bad")
    with pytest.raises(RuntimeError):
        worker.wait()
    with pytest.raises(RuntimeError, match="previous backup failed"):
        worker.submit("third")
    assert seen == ["first", "bad"]


def test_rclone_remote_only_uses_copy_check_verbs():
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        stderr = "NOTICE: No common hash found - not using a hash for checks" if command[1] == "check" else ""
        return subprocess.CompletedProcess(command, 0, stdout="", stderr=stderr)
    remote = RcloneRemote("cl_results:", "continual-cognitive-speech/camp", "ROOT", runner=runner)
    remote.copy_dir(Path("/tmp/payload"), "snapshots/x/payload")
    assert calls[-1][:2] == ["rclone", "copy"] and "--immutable" in calls[-1] and "--checksum" in calls[-1]
    assert calls[-1][-2:] == ["--drive-root-folder-id", "ROOT"]
    assert calls[-1][3] == "cl_results:continual-cognitive-speech/camp/snapshots/x/payload"
    with pytest.raises(RemoteError, match="common hash"):
        remote.check_dir(Path("/tmp/payload"), "snapshots/x/payload")
    for verb in ("sync", "move", "purge", "delete", "deletefile", "rmdirs"):
        with pytest.raises(RemoteError, match="not allowed"):
            remote._run(verb)
    with pytest.raises(RemoteError):
        remote._path("../escape")
