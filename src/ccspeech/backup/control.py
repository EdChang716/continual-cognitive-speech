"""Durable campaign control state: verified, content-addressed, append-only.

The archive ledger, original session deadline, resolved protocol, plans,
selections, group summaries, operational manifest and code identity are
published as one immutable state under ``control/states/<sha>/`` with a
receipt, then an append-only pointer ``control/pointers/<ns>-<sha>.json`` is
written last. No pointer is ever overwritten and nothing is deleted. The
control state is not itself recorded as a ledger snapshot, which avoids
recursive identities. ``bootstrap_control`` restores the newest verifiable
state into an EMPTY campaign root after a total loss of the local filesystem.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from .snapshot import BackupError, file_digests, safe_relative

CONTROL_FILES = ("protocol.json", "session.json", "operational.json")
CONTROL_DIRS = ("control/plans", "selections", "groups", "reports")


def code_identity(repository: Path | None = None) -> dict:
    """Exact code identity: commit, dirty flag and a hash of the package source."""
    repository = Path(repository or Path(__file__).resolve().parents[3])
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode())
        digest.update(path.read_bytes())
    result = {"package_sha256": digest.hexdigest()}
    try:
        result["git_commit"] = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"],
                                                       text=True, stderr=subprocess.DEVNULL).strip()
        result["git_dirty"] = bool(subprocess.check_output(
            ["git", "-C", str(repository), "status", "--porcelain", "--untracked-files=no"],
            text=True, stderr=subprocess.DEVNULL).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        result["git_commit"], result["git_dirty"] = None, None
    return result


def _collect(root: Path, ledger) -> list[tuple[str, bytes]]:
    items = [("ledger/ledger.json", json.dumps(ledger.read(), indent=2, sort_keys=True).encode())]
    for name in CONTROL_FILES:
        path = root / "control" / name
        if path.is_file():
            items.append((f"control/{name}", path.read_bytes()))
    for directory in CONTROL_DIRS:
        base = root / directory
        if base.is_dir():
            for path in sorted(base.rglob("*.json")):
                if not path.is_symlink():
                    items.append((str(path.relative_to(root)), path.read_bytes()))
    return items


def publish_control(root: Path, ledger, remote, *, staging: Path, code: dict | None = None) -> dict:
    """Publish one verified control state and an append-only pointer."""
    root = Path(root)
    items = _collect(root, ledger)
    files = []
    for relative, content in items:
        files.append({"path": relative, "sha256": hashlib.sha256(content).hexdigest(),
                      "md5": hashlib.md5(content).hexdigest(), "size": len(content)})
    manifest = {"schema_version": 1, "kind": "campaign_control_state", "campaign_id": ledger.campaign_id,
                "code": code or code_identity(), "files": files}
    state_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    state_id = f"state-{state_sha[:24]}"
    remote_base = f"control/states/{state_id}"
    temporary = Path(staging) / f".control-{uuid.uuid4().hex}"
    try:
        payload = temporary / "payload"
        for relative, content in items:
            (payload / relative).parent.mkdir(parents=True, exist_ok=True)
            (payload / relative).write_bytes(content)
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        (payload / "manifest.json").write_bytes(manifest_bytes)
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        receipt_bytes = remote.read_bytes(f"{remote_base}/VERIFIED.json")
        if receipt_bytes is None:
            remote.copy_dir(payload, f"{remote_base}/payload")
            remote.check_dir(payload, f"{remote_base}/payload")
        # A pre-existing receipt is not enough to acknowledge a retry: verify
        # its manifest and every small control file before publishing a pointer.
        if remote.read_bytes(f"{remote_base}/payload/manifest.json") != manifest_bytes:
            raise BackupError("Remote control manifest differs from the proposed state")
        for entry in files:
            if remote.md5(f"{remote_base}/payload/{entry['path']}") != entry["md5"]:
                raise BackupError(f"Control-state payload hash differs: {entry['path']}")
        if receipt_bytes is None:
            receipt = temporary / "VERIFIED.json"
            receipt.write_text(json.dumps({"state_id": state_id, "manifest_sha256": manifest_sha,
                                           "verification": remote.verification_type}, sort_keys=True) + "\n")
            remote.copy_file(receipt, f"{remote_base}/VERIFIED.json")
        receipt_bytes = remote.read_bytes(f"{remote_base}/VERIFIED.json")
        if receipt_bytes is None or json.loads(receipt_bytes) != {
                "state_id": state_id, "manifest_sha256": manifest_sha,
                "verification": remote.verification_type}:
            raise BackupError("Control-state receipt was not verified remotely")
        pointer = {"state_id": state_id, "manifest_sha256": manifest_sha, "campaign_id": ledger.campaign_id,
                   "published_unix": time.time()}
        name = f"{time.time_ns():020d}-{state_sha[:12]}.json"
        pointer_path = temporary / name
        pointer_path.write_text(json.dumps(pointer, sort_keys=True) + "\n")
        remote.copy_file(pointer_path, f"control/pointers/{name}")
        if remote.read_bytes(f"control/pointers/{name}") != pointer_path.read_bytes():
            raise BackupError("Control-state pointer was not verified remotely")
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    local = root / "control" / "last_published_state.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    pending = local.with_suffix(".json.part")
    pending.write_text(json.dumps(pointer, sort_keys=True) + "\n")
    os.replace(pending, local)
    return pointer


def latest_verified_state(remote) -> tuple[dict, dict]:
    """Newest pointer whose state receipt and manifest identity verify.

    The bootstrap verifies all downloaded payload hashes before installing it.
    """
    names = sorted((name for name in remote.list_files("control/pointers") if name.endswith(".json")),
                   reverse=True)
    if not names:
        raise BackupError("No verified campaign control state is available")
    # A pointer is published last. Rolling back an invalid newest pointer to
    # an older state could erase completed work or reopen the final-test gate.
    try:
        pointer = json.loads(remote.read_bytes(f"control/pointers/{names[0]}"))
        base = f"control/states/{pointer['state_id']}"
        receipt = remote.read_bytes(f"{base}/VERIFIED.json")
        manifest_bytes = remote.read_bytes(f"{base}/payload/manifest.json")
        if receipt is None or manifest_bytes is None:
            raise BackupError("Newest control-state pointer has missing verification evidence")
        digest = hashlib.sha256(manifest_bytes).hexdigest()
        if json.loads(receipt)["manifest_sha256"] != digest or pointer["manifest_sha256"] != digest:
            raise BackupError("Newest control-state pointer has inconsistent verification evidence")
        return pointer, json.loads(manifest_bytes)
    except (ValueError, KeyError, TypeError) as error:
        raise BackupError("Newest control-state pointer is invalid; refusing an older state") from error


def _snapshot_receipts(remote, ledger_data: dict) -> dict[str, bytes]:
    """Fail closed if durable archives are newer than the recovered ledger.

    A host can disappear between a verified archive and its control pointer.
    Silently bootstrapping an older ledger would then reschedule completed work.
    The operator must recover/publish the missing control generation instead.
    """
    observed = {name.split("/")[0] for name in remote.list_files("snapshots", recursive=True)
                if len(name.split("/")) == 2 and name.endswith("/VERIFIED.json")}
    snapshots = ledger_data["snapshots"]
    unrepresented = sorted(snapshot for snapshot in observed
                           if snapshots.get(snapshot, {}).get("state") != "verified")
    if unrepresented:
        raise BackupError("Remote verified snapshots are absent from the latest control state; "
                          "bootstrap blocked to prevent retraining: " + ", ".join(unrepresented))
    receipts = {}
    for snapshot, record in snapshots.items():
        if record["state"] != "verified":
            continue
        relative = f"snapshots/{snapshot}/VERIFIED.json"
        content = remote.read_bytes(relative)
        if content is None or hashlib.sha256(content).hexdigest() != record.get("receipt_sha256"):
            raise BackupError(f"Snapshot receipt is missing or differs from the control ledger: {snapshot}")
        receipt = json.loads(content)
        if receipt.get("snapshot_id") != snapshot or receipt.get("manifest_sha256") != record["manifest_sha256"]:
            raise BackupError(f"Snapshot receipt identity differs: {snapshot}")
        receipts[f"backups/staging/{snapshot}/control/VERIFIED.json"] = content
    return receipts


def bootstrap_control(root: Path, remote, campaign_id: str) -> dict:
    """Restore the newest verified control state into an empty campaign root."""
    root = Path(root)
    if (root / "ledger" / "ledger.json").exists():
        raise BackupError("Refusing to overwrite an existing local ledger; bootstrap needs an empty root")
    pointer, manifest = latest_verified_state(remote)
    if manifest["campaign_id"] != campaign_id or pointer["campaign_id"] != campaign_id:
        raise BackupError("Control state belongs to another campaign")
    base = f"control/states/{pointer['state_id']}/payload"
    staging = root / "backups" / "staging" / f".bootstrap-{uuid.uuid4().hex}"
    try:
        for entry in manifest["files"]:
            target = safe_relative(staging, entry["path"])
            remote.download_file(f"{base}/{entry['path']}", target)
            if file_digests(target) != (entry["sha256"], entry["md5"]):
                raise BackupError(f"Downloaded control file differs: {entry['path']}")
        ledger_data = json.loads((staging / "ledger/ledger.json").read_text())
        if ledger_data.get("campaign_id") != campaign_id:
            raise BackupError("Recovered ledger belongs to another campaign")
        receipts = _snapshot_receipts(remote, ledger_data)
        for relative, content in receipts.items():
            target = safe_relative(staging, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        # Install the ledger last, after deadline/configuration and receipts.
        # A pre-commit interruption can safely retry without a partial ledger.
        paths = [entry["path"] for entry in manifest["files"]] + list(receipts)
        for relative in sorted(paths, key=lambda name: name == "ledger/ledger.json"):
            destination = safe_relative(root, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(safe_relative(staging, relative), destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {"pointer": pointer, "code": manifest["code"], "files": len(manifest["files"])}
