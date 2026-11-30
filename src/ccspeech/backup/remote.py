"""Remote storage adapters. Copy/check/read only: never sync, move, purge or delete."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess


class RemoteError(RuntimeError):
    pass


def _relative(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise RemoteError(f"Remote path must be relative and inside the campaign: {value}")
    return str(path)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LocalDirRemote:
    """Filesystem stand-in for tests, emulating ``rclone --immutable`` copy.

    ``fail_after_files`` injects an interruption after that many file copies.
    """
    verification_type = "local_remote_sha256"

    def __init__(self, root: Path, *, fail_after_files: int | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fail_after_files = fail_after_files
        self.copied_files = 0
        self.commands: list[str] = []

    def _target(self, relative: str) -> Path:
        return self.root / _relative(relative)

    def _copy_one(self, source: Path, target: Path) -> None:
        if target.exists():
            if _sha(target) != _sha(source):
                raise RemoteError(f"Immutable remote conflict at {target.relative_to(self.root)}")
            return
        if self.fail_after_files is not None and self.copied_files >= self.fail_after_files:
            # Leave a partial temporary like an interrupted transfer would.
            target.parent.mkdir(parents=True, exist_ok=True)
            (target.parent / (target.name + ".partial")).write_bytes(source.read_bytes()[:1])
            raise RemoteError("Injected interrupted upload")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.parent / (target.name + ".partial")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
        self.copied_files += 1

    def copy_dir(self, local: Path, remote: str, log_dir: Path | None = None) -> None:
        self.commands.append("copy")
        for path in sorted(Path(local).rglob("*")):
            if path.is_symlink():
                raise RemoteError("Refusing to upload a symlink")
            if path.is_file():
                self._copy_one(path, self._target(remote) / path.relative_to(local))

    def check_dir(self, local: Path, remote: str, log_dir: Path | None = None) -> None:
        self.commands.append("check")
        for path in sorted(Path(local).rglob("*")):
            if path.is_file():
                target = self._target(remote) / path.relative_to(local)
                if not target.is_file() or _sha(target) != _sha(path):
                    raise RemoteError(f"Remote check failed for {path.relative_to(local)}")

    def copy_file(self, local: Path, remote: str) -> None:
        self.commands.append("copyto")
        self._copy_one(Path(local), self._target(remote))

    def read_bytes(self, remote: str) -> bytes | None:
        target = self._target(remote)
        return target.read_bytes() if target.is_file() else None

    def list_files(self, remote: str, *, recursive: bool = False) -> list[str]:
        target = self._target(remote)
        if not target.is_dir():
            return []
        paths = target.rglob("*") if recursive else target.iterdir()
        return sorted(str(p.relative_to(target)) for p in paths if p.is_file())

    def md5(self, remote: str) -> str | None:
        target = self._target(remote)
        if not target.is_file():
            return None
        return hashlib.md5(target.read_bytes()).hexdigest()

    def download_file(self, remote: str, local: Path) -> None:
        target = self._target(remote)
        if not target.is_file():
            raise RemoteError(f"Remote file missing: {remote}")
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target, local)


class RcloneRemote:
    """Authorized rclone remote rooted at the campaign folder.

    Only ``copy``, ``copyto``, ``check``, ``cat``, ``lsf`` and ``md5sum`` are permitted.
    Credentials stay in rclone's private config; nothing here prints it.
    """
    ALLOWED = frozenset({"copy", "copyto", "check", "cat", "lsf", "md5sum"})
    verification_type = "rclone size+common-hash"

    def __init__(self, remote: str, base: str, root_folder_id: str, *, executable: str = "rclone",
                 runner=subprocess.run):
        if not remote.endswith(":"):
            raise ValueError("rclone remote name must end with ':'")
        self.remote, self.base = remote, _relative(base)
        self.root_folder_id = root_folder_id
        self.executable = executable
        self.runner = runner

    def _path(self, relative: str) -> str:
        return f"{self.remote}{self.base}/{_relative(relative)}"

    def _run(self, verb: str, *args: str, capture: bool = False):
        if verb not in self.ALLOWED:
            raise RemoteError(f"rclone verb {verb!r} is not allowed for campaign backups")
        command = [self.executable, verb, *args, "--drive-root-folder-id", self.root_folder_id]
        result = self.runner(command, capture_output=True, text=not capture, check=False)
        return result

    def copy_dir(self, local: Path, remote: str, log_dir: Path | None = None) -> None:
        extra = ["--log-file", str(Path(log_dir) / "upload.log"), "--log-level", "INFO"] if log_dir else []
        result = self._run("copy", str(local), self._path(remote), "--immutable", "--checksum",
                           "--transfers", "2", "--checkers", "4", "--retries", "5",
                           "--retries-sleep", "10s", *extra)
        if result.returncode:
            raise RemoteError(f"rclone copy failed with status {result.returncode}")

    def check_dir(self, local: Path, remote: str, log_dir: Path | None = None) -> None:
        extra = ["--combined", str(Path(log_dir) / "check.txt")] if log_dir else []
        result = self._run("check", str(local), self._path(remote), "--one-way", "--checkers", "4", *extra)
        stderr = result.stderr or ""
        if result.returncode:
            raise RemoteError(f"rclone check failed with status {result.returncode}")
        if "No common hash" in stderr or "not using a hash" in stderr:
            # A size-only comparison is not integrity verification.
            raise RemoteError("rclone check found no common hash; refusing size-only verification")

    def copy_file(self, local: Path, remote: str) -> None:
        result = self._run("copyto", str(local), self._path(remote), "--immutable", "--checksum")
        if result.returncode:
            raise RemoteError(f"rclone copyto failed with status {result.returncode}")

    def read_bytes(self, remote: str) -> bytes | None:
        parent, _, name = _relative(remote).rpartition("/")
        listing = self._run("lsf", self._path(parent) if parent else f"{self.remote}{self.base}",
                            "--files-only", "--max-depth", "1")
        if listing.returncode or name not in (listing.stdout or "").splitlines():
            return None
        result = self._run("cat", self._path(remote), capture=True)
        if result.returncode:
            raise RemoteError(f"rclone cat failed with status {result.returncode}")
        return result.stdout

    def list_files(self, remote: str, *, recursive: bool = False) -> list[str]:
        depth = ["--recursive"] if recursive else ["--max-depth", "1"]
        result = self._run("lsf", self._path(remote), "--files-only", *depth)
        if result.returncode:
            raise RemoteError(f"rclone listing failed with status {result.returncode}")
        return sorted(line for line in (result.stdout or "").splitlines() if line)

    def md5(self, remote: str) -> str | None:
        """Drive-side MD5 of one remote file (no download), or None if absent."""
        parent, _, name = _relative(remote).rpartition("/")
        result = self._run("md5sum", self._path(parent) if parent else f"{self.remote}{self.base}",
                           "--max-depth", "1")
        if result.returncode:
            return None
        for line in (result.stdout or "").splitlines():
            digest, _, listed = line.partition("  ")
            if listed == name and len(digest) == 32:
                return digest
        return None

    def download_file(self, remote: str, local: Path) -> None:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        result = self._run("copyto", self._path(remote), str(local), "--checksum")
        if result.returncode:
            raise RemoteError(f"rclone download failed with status {result.returncode}")
