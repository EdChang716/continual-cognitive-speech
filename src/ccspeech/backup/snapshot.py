"""Freeze, deduplicate, publish and verify immutable campaign snapshots.

Freezing hard-links the listed files into ``staging/<id>/payload`` at a
quiescent boundary. The engine replaces checkpoints by ``rename`` (new inode),
so a frozen link keeps the exact bytes of that generation even after training
continues; staged files are hashed *after* linking. Unchanged files that an
earlier verified snapshot already holds are recorded as references instead of
being uploaded again; the whole reference chain is verified before
``VERIFIED.json`` is published last.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import uuid

from ccspeech.training.config import canonical_hash

FORBIDDEN_SUFFIXES = (".part", ".lock", ".partial")
FORBIDDEN_NAMES = {"rclone.conf", ".env", "id_ed25519", "id_rsa"}


class BackupError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_digests(path: Path) -> tuple[str, str]:
    """(sha256, md5) in one pass. MD5 lets Drive-side hashes verify payloads."""
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 22), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value)[:80]


def safe_relative(root: Path, relative: str) -> Path:
    """Resolve a campaign-relative path, refusing symlinks and escapes."""
    root = Path(root).resolve()
    candidate = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise BackupError(f"Path must be campaign-relative: {relative}")
    current = root
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            raise BackupError(f"Refusing symlink path: {relative}")
    if not candidate.resolve().is_relative_to(root):
        raise BackupError(f"Path escapes the campaign root: {relative}")
    return candidate


def _check_payload_path(relative: str) -> None:
    name = Path(relative).name
    if name.endswith(FORBIDDEN_SUFFIXES) or name in FORBIDDEN_NAMES or "credential" in name.lower():
        raise BackupError(f"Refusing to snapshot transient or credential-like file: {relative}")


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _verified_origin(ledger_data: dict, sha: str) -> dict | None:
    for snapshot_id in sorted(ledger_data["snapshots"]):
        record = ledger_data["snapshots"][snapshot_id]
        if record.get("state") != "verified":
            continue
        for entry in record["manifest"]["files"]:
            if entry["sha256"] == sha and entry["materialized"]:
                return {"snapshot_id": snapshot_id, "path": entry["path"]}
    return None


def build_snapshot(root: Path, staging_root: Path, ledger, *, kind: str, job_key: str, label: str,
                   files: list[str], metadata: dict, dependencies: list[str] = (),
                   dedupe: bool = True) -> Path:
    """Freeze listed campaign files into an immutable staged snapshot.

    Returns the snapshot directory containing ``payload/`` (manifest, SHA256SUMS
    and materialized files) and an upload-only ``control/`` directory.
    """
    root = Path(root).resolve()
    staging_root = Path(staging_root)
    if not files:
        raise BackupError("A snapshot requires at least one file")
    if len(set(files)) != len(files):
        raise BackupError("Duplicate snapshot paths")
    temporary = staging_root / f".tmp-{uuid.uuid4().hex}"
    payload = temporary / "payload"
    try:
        entries = []
        ledger_data = ledger.read()
        for relative in sorted(files):
            _check_payload_path(relative)
            source = safe_relative(root, relative)
            if not source.is_file():
                raise BackupError(f"Snapshot file missing: {relative}")
            target = payload / relative
            _link_or_copy(source, target)
            sha, md5 = file_digests(target)
            size = target.stat().st_size
            origin = _verified_origin(ledger_data, sha) if dedupe else None
            if origin is not None:
                target.unlink()
                entries.append({"path": relative, "sha256": sha, "md5": md5, "size": size,
                                "materialized": False, "origin": origin})
            else:
                entries.append({"path": relative, "sha256": sha, "md5": md5, "size": size, "materialized": True})
        references = sorted({entry["origin"]["snapshot_id"] for entry in entries if not entry["materialized"]})
        manifest = {"schema_version": 1, "campaign_id": ledger.campaign_id, "kind": kind,
                    "job_key": job_key, "label": label, "metadata": metadata, "files": entries,
                    "dependencies": sorted(set(dependencies) | set(references))}
        content = canonical_hash(manifest)
        snapshot_id = f"{_slug(kind)}__{_slug(job_key)}__{_slug(label)}__{content[:16]}"
        manifest["snapshot_id"] = snapshot_id
        manifest["content_sha256"] = content
        final = staging_root / snapshot_id
        if final.exists():
            shutil.rmtree(temporary)
            return register_staged(final, ledger, expected_content=content)
        manifest["created_unix"] = time.time()
        (payload).mkdir(parents=True, exist_ok=True)
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        (payload / "manifest.json").write_bytes(manifest_bytes)
        sums = "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in entries if entry["materialized"])
        (payload / "SHA256SUMS").write_text(sums)
        (temporary / "control").mkdir()
        os.replace(temporary, final)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return register_staged(final, ledger, expected_content=content)


def register_staged(final: Path, ledger, *, expected_content: str | None = None) -> Path:
    """Idempotently (re)register a staged snapshot in the ledger.

    A crash between the staging rename and the ledger commit leaves a staged
    directory that is not yet in the ledger; it is reconciled here after
    re-verifying its manifest identity, rather than failing every retry.
    """
    payload = Path(final) / "payload"
    manifest_path = payload / "manifest.json"
    if not manifest_path.is_file():
        raise BackupError(f"Staged snapshot lacks a manifest: {final.name}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    body = {key: value for key, value in manifest.items()
            if key not in {"snapshot_id", "content_sha256", "created_unix"}}
    content = canonical_hash(body)
    if manifest.get("content_sha256") != content or (expected_content is not None and content != expected_content):
        raise BackupError(f"Conflicting or edited staged snapshot contents for {final.name}")
    if manifest.get("snapshot_id") != final.name or manifest.get("campaign_id") != ledger.campaign_id:
        raise BackupError("Staged snapshot identity differs from its directory or campaign")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    with ledger.transaction() as data:
        record = data["snapshots"].get(final.name)
        if record is not None and record["manifest_sha256"] != manifest_sha:
            raise BackupError(f"Ledger holds a different manifest for {final.name}")
        if record is None:
            data["snapshots"][final.name] = {
                "state": "staged", "job_key": manifest["job_key"], "kind": manifest["kind"],
                "label": manifest["label"], "manifest_sha256": manifest_sha, "manifest": manifest,
                "remote_path": f"snapshots/{final.name}",
                "bytes": sum(entry["size"] for entry in manifest["files"] if entry["materialized"])}
    return Path(final)


def _local_integrity(snapshot_dir: Path) -> tuple[dict, bytes]:
    payload = snapshot_dir / "payload"
    manifest_bytes = (payload / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    expected = {entry["path"] for entry in manifest["files"] if entry["materialized"]}
    present = set()
    for path in payload.rglob("*"):
        if path.is_symlink():
            raise BackupError("Staged payload contains a symlink")
        if path.is_file():
            relative = str(path.relative_to(payload))
            if relative in {"manifest.json", "SHA256SUMS"}:
                continue
            _check_payload_path(relative)
            present.add(relative)
    if present != expected:
        raise BackupError("Staged payload files differ from the manifest")
    for entry in manifest["files"]:
        if not entry["materialized"]:
            continue
        staged = payload / entry["path"]
        if staged.stat().st_size != entry["size"]:
            raise BackupError(f"Staged size differs: {entry['path']}")
        # Re-hash every staged byte: a same-size alteration must not publish.
        if file_digests(staged) != (entry["sha256"], entry["md5"]):
            raise BackupError(f"Staged SHA256/MD5 differs from the manifest: {entry['path']}")
    sums = (payload / "SHA256SUMS").read_text()
    if sums != "".join(f"{e['sha256']}  {e['path']}\n" for e in manifest["files"] if e["materialized"]):
        raise BackupError("SHA256SUMS differs from the manifest")
    return manifest, manifest_bytes


def verify_reference_chain(ledger_data: dict, remote, snapshot_id: str, path: str, sha: str,
                           *, _visited: frozenset = frozenset()) -> dict:
    """Follow a file reference to its materialized origin in verified snapshots.

    Checks the ledger state, the remote receipt→manifest identity and the
    listed SHA256 at every hop. Missing or cyclic dependencies fail.
    """
    if snapshot_id in _visited:
        raise BackupError(f"Cyclic snapshot dependency at {snapshot_id}")
    record = ledger_data["snapshots"].get(snapshot_id)
    if record is None or record.get("state") != "verified":
        raise BackupError(f"Referenced snapshot is missing or unverified: {snapshot_id}")
    receipt_bytes = remote.read_bytes(f"snapshots/{snapshot_id}/VERIFIED.json")
    if receipt_bytes is None:
        raise BackupError(f"Referenced snapshot has no remote VERIFIED.json: {snapshot_id}")
    receipt = json.loads(receipt_bytes)
    manifest_bytes = remote.read_bytes(f"snapshots/{snapshot_id}/payload/manifest.json")
    if (manifest_bytes is None or receipt.get("manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest()
            or receipt["manifest_sha256"] != record["manifest_sha256"]):
        raise BackupError(f"Referenced snapshot manifest identity differs: {snapshot_id}")
    manifest = json.loads(manifest_bytes)
    matches = [entry for entry in manifest["files"] if entry["path"] == path]
    if len(matches) != 1 or matches[0]["sha256"] != sha:
        raise BackupError(f"Referenced file is absent or has a different SHA256: {snapshot_id}/{path}")
    entry = matches[0]
    if entry["materialized"]:
        # Receipt + manifest are not enough: the origin payload itself must
        # exist remotely with the manifest's content hash.
        remote_md5 = remote.md5(f"snapshots/{snapshot_id}/payload/{path}")
        if remote_md5 is None or remote_md5 != entry.get("md5"):
            raise BackupError(f"Referenced origin payload is missing or corrupted: {snapshot_id}/{path}")
        return {"snapshot_id": snapshot_id, "path": path, "sha256": sha}
    origin = entry["origin"]
    return verify_reference_chain(ledger_data, remote, origin["snapshot_id"], origin["path"], sha,
                                  _visited=_visited | {snapshot_id})


def publish_snapshot(snapshot_dir: Path, remote, ledger) -> dict:
    """copy → check → dependency verification → VERIFIED.json last. Idempotent."""
    snapshot_dir = Path(snapshot_dir)
    manifest, manifest_bytes = _local_integrity(snapshot_dir)
    snapshot_id = manifest["snapshot_id"]
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    with ledger.transaction() as data:
        record = data["snapshots"].get(snapshot_id)
        if record is None or record["manifest_sha256"] != manifest_sha:
            raise BackupError("Snapshot is not registered with this manifest in the ledger")
        if record["state"] == "verified":
            return dict(record)
        record["state"] = "uploading"
        record["attempts"] = record.get("attempts", 0) + 1
    try:
        ledger_data = ledger.read()
        for entry in manifest["files"]:
            if not entry["materialized"]:
                verify_reference_chain(ledger_data, remote, entry["origin"]["snapshot_id"],
                                       entry["origin"]["path"], entry["sha256"])
        for dependency in manifest["dependencies"]:
            if ledger_data["snapshots"].get(dependency, {}).get("state") != "verified":
                raise BackupError(f"Dependency snapshot is not verified: {dependency}")
            if remote.read_bytes(f"snapshots/{dependency}/VERIFIED.json") is None:
                raise BackupError(f"Dependency snapshot lacks a remote receipt: {dependency}")
        remote_path = f"snapshots/{snapshot_id}"
        control = snapshot_dir / "control"
        control.mkdir(exist_ok=True)
        remote.copy_dir(snapshot_dir / "payload", f"{remote_path}/payload", log_dir=control)
        remote.check_dir(snapshot_dir / "payload", f"{remote_path}/payload", log_dir=control)
        # Independently confirm each uploaded payload against the MANIFEST hash
        # (not merely remote-vs-staging), before the receipt is published.
        for entry in manifest["files"]:
            if entry["materialized"] and remote.md5(f"{remote_path}/payload/{entry['path']}") != entry["md5"]:
                raise BackupError(f"Remote payload hash differs from the manifest: {entry['path']}")
        receipt_path = control / "VERIFIED.json"
        if not receipt_path.exists():
            receipt = {"snapshot_id": snapshot_id, "manifest_sha256": manifest_sha,
                       "verification": remote.verification_type,
                       "materialized_files": sum(e["materialized"] for e in manifest["files"]),
                       "referenced_files": sum(not e["materialized"] for e in manifest["files"]),
                       "dependencies": manifest["dependencies"], "verified_unix": time.time()}
            temporary = receipt_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            os.replace(temporary, receipt_path)
        receipt = json.loads(receipt_path.read_text())
        if receipt["manifest_sha256"] != manifest_sha:
            raise BackupError("Existing local receipt does not match this manifest")
        remote.copy_file(receipt_path, f"{remote_path}/VERIFIED.json")
    except BaseException as error:
        with ledger.transaction() as data:
            data["snapshots"][snapshot_id]["state"] = "failed"
            data["snapshots"][snapshot_id]["last_error"] = type(error).__name__ + ": " + str(error)[:300]
        raise
    receipt_sha = sha256_file(receipt_path)
    with ledger.transaction() as data:
        record = data["snapshots"][snapshot_id]
        record.update(state="verified", receipt_sha256=receipt_sha, verified_unix=time.time())
        record.pop("last_error", None)
        data["transfer"]["uploaded_bytes"] += record["bytes"]
        data["transfer"]["events"].append({"snapshot_id": snapshot_id, "bytes": record["bytes"],
                                           "unix": time.time()})
        job = data["jobs"].get(record["job_key"])
        if job is not None:
            job.setdefault("snapshots", [])
            if snapshot_id not in job["snapshots"]:
                job["snapshots"].append(snapshot_id)
            for entry in manifest["files"]:
                origin = entry.get("origin") or {"snapshot_id": snapshot_id, "path": entry["path"]}
                file_record = job["files"].setdefault(entry["path"], {"residency": "local"})
                # The newest verified generation becomes the archive locator,
                # except that an evicted file keeps the locator of its bytes.
                if file_record.get("residency") != "evicted" or file_record.get("sha256") == entry["sha256"]:
                    file_record.update(sha256=entry["sha256"], size=entry["size"], archive=origin)
        return dict(record)
