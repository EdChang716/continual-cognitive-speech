"""Private campaign archive ledger: training/evaluation/backup/residency states.

The ledger is a single JSON document updated under an exclusive OS lock with an
atomic replace. Training completion, evaluation completion, backup
verification and local file residency are tracked separately, so an evicted
(archived) checkpoint is never mistaken for missing work.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import fcntl
import json
import os
from pathlib import Path
import time

SCHEMA = 1


def _empty(campaign_id: str) -> dict:
    return {"schema_version": SCHEMA, "campaign_id": campaign_id, "jobs": {}, "snapshots": {},
            "pinned": [], "transfer": {"uploaded_bytes": 0, "events": []},
            "final_test_opened": False}


class Ledger:
    def __init__(self, path: Path, campaign_id: str):
        self.path = Path(path)
        self.campaign_id = campaign_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.path.with_suffix(".lock")

    @contextmanager
    def transaction(self):
        with self._lock_path.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                data = self._load()
                yield data
                self._save(data)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def read(self) -> dict:
        with self._lock_path.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            try:
                return self._load()
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _load(self) -> dict:
        if not self.path.exists():
            return _empty(self.campaign_id)
        data = json.loads(self.path.read_text())
        if data.get("schema_version") != SCHEMA or data.get("campaign_id") != self.campaign_id:
            raise ValueError("Ledger schema or campaign identity differs")
        return data

    def _save(self, data: dict) -> None:
        if self.path.is_symlink():
            raise ValueError("Refusing symlink ledger")
        temporary = self.path.with_suffix(".json.part")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.replace(temporary, self.path)

    # Convenience accessors -------------------------------------------------
    def job(self, key: str) -> dict | None:
        return copy.deepcopy(self.read()["jobs"].get(key))

    def snapshot(self, snapshot_id: str) -> dict | None:
        return copy.deepcopy(self.read()["snapshots"].get(snapshot_id))

    def update_job(self, key: str, **fields) -> dict:
        with self.transaction() as data:
            job = data["jobs"].setdefault(key, {"status": {"trained": False, "evaluated": False,
                                                           "backed_up": False},
                                                "files": {}, "snapshots": [], "active": False})
            for name, value in fields.items():
                if name == "status":
                    job["status"].update(value)
                else:
                    job[name] = value
            job["updated_unix"] = time.time()
            return copy.deepcopy(job)

    def pin(self, paths: list[str]) -> None:
        with self.transaction() as data:
            data["pinned"] = sorted(set(data["pinned"]) | set(paths))

    def mark_final_test_opened(self) -> None:
        with self.transaction() as data:
            data["final_test_opened"] = True
