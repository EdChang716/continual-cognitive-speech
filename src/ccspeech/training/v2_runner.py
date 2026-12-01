"""Archive-aware single-GPU runner for speech_vast_v2 (r4).

Jobs reuse the shared engine pieces (``loop.train_stage``, ``prediction``,
``models``, ``ReservoirMemory``); this module only orchestrates them:

* ``S`` source fits: one per language/seed, selected on own-language
  participant macro-F1, with four first-encounter reservoirs (5/10/15/20%)
  filled during the same fit. ``best.pt`` + memories are immutable and pinned.
* ``J`` joint fits on the TRAIN union, selected on equal-language macro-F1.
* ``T`` target branches: verified source weights/memory by SHA256, fresh
  optimizer/schedule/RNG, all passes completed, direct selection; MbPA adds
  nearest/random local views on the same selected checkpoint and memory, and
  its source-local baseline uses the branch's own scope/capacity.

Completion requires a verified immutable backup snapshot. The ledger separates
trained/evaluated/backed-up/resident states so archived work is restored,
never retrained.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import shutil
import threading
import time

import numpy as np

from ccspeech.backup import (Ledger, UploadWorker, bootstrap_control, build_snapshot, code_identity,
                             ensure_space, evict, publish_control, publish_snapshot, recover_evictions,
                             restore_files, sha256_file)
from ccspeech.backup.retention import RestoreError, RetentionError
from .config import canonical_hash, semantic_config
from .v2_protocol import (LOCAL_VIEWS, LOOP_METHOD, capacity, engine_config, fraction_label,
                          order_label, reservoir_seed, source_job, validate_plan)

VIEW_METHOD = {"direct": "sequential", "nearest_local": "mbpa", "random_local": "mbpa_random"}
GIB = 1024 ** 3


class AdmissionError(RuntimeError):
    pass


class DependencyError(RuntimeError):
    pass


class RecoveryBlocked(RuntimeError):
    pass


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _views(method: str) -> list[str]:
    return LOCAL_VIEWS if method == "mbpa_speech" else ["direct"]


def job_category(job: dict) -> str:
    if job["kind"] == "source":
        return f"source:{job['language']}"
    if job["kind"] == "joint":
        return "joint"
    return f"target:{job['method']}:{job['scope']}:{job['order'][1]}"


def read_session(path: Path) -> dict:
    """Read (never rewrite) the persisted campaign deadline."""
    session = _json(path)
    if not {"started_unix", "deadline_unix"} <= set(session):
        raise ValueError("Session file lacks started/deadline timestamps")
    return session


class Campaign:
    def __init__(self, protocol: dict, root: Path, *, remote, operational: dict | None = None,
                 session: dict | None = None, clock=time.time):
        self.protocol = protocol
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        suffix = "_pilot" if protocol.get("pilot") else "_smoke" if protocol["smoke"] else ""
        self.campaign_id = protocol["campaign_id"] + suffix
        self.ledger = Ledger(self.root / "ledger" / "ledger.json", self.campaign_id)
        self.staging = self.root / "backups" / "staging"
        self.staging.mkdir(parents=True, exist_ok=True)
        self.remote = remote
        self.operational = deepcopy(operational or {})
        self.session = session
        self.clock = clock
        self.worker = UploadWorker(self._publish)
        self._last_remote_resume: dict[str, float] = {}
        self.reserve_bytes = int(self.operational.get("reserve_bytes", 40 * GIB))
        self.minimum_reserve = int(self.operational.get("minimum_reserve_bytes", 40 * GIB))
        if not protocol["smoke"] and self.minimum_reserve < 40 * GIB:
            raise ValueError("Research campaigns keep at least 40 GiB free")
        self._recovered = False
        self._control_lock = threading.RLock()
        self.control = self.root / "control"
        self._write_control(session)

    # ------------------------------------------------------- control state
    def _write_control(self, session: dict | None) -> None:
        """Persist protocol/session/operational/code identity locally.

        The ORIGINAL session deadline is immutable: an existing control
        session must match any session passed in, and is reused otherwise.
        """
        from .state import atomic_json
        self.control.mkdir(parents=True, exist_ok=True)
        protocol_path = self.control / "protocol.json"
        if protocol_path.exists():
            if _json(protocol_path)["protocol_hash"] != self.protocol["protocol_hash"]:
                raise ValueError("This campaign root belongs to a different resolved protocol")
        else:
            atomic_json(protocol_path, self.protocol)
        session_path = self.control / "session.json"
        if session_path.exists():
            stored = _json(session_path)
            if session is not None and (session["deadline_unix"] != stored["deadline_unix"]
                                        or session["started_unix"] != stored["started_unix"]):
                raise ValueError("Session differs from the campaign's original persisted deadline")
            self.session = stored
        elif session is not None:
            atomic_json(session_path, session)
        atomic_json(self.control / "operational.json", self.operational)
        self.code = code_identity()
        atomic_json(self.control / "code.json", self.code)

    def _mark_control_pending(self, reason: str) -> None:
        """Persist intent before an archive/lock can outlive its control state."""
        if self.operational.get("control_state", True):
            from .state import atomic_json
            atomic_json(self.control / "pending_control.json", {
                "schema_version": 1, "reason": reason, "campaign_id": self.campaign_id})

    def publish_control_state(self) -> dict | None:
        if not self.operational.get("control_state", True):
            return None
        with self._control_lock:
            self._mark_control_pending("control_publication")
            pointer = publish_control(self.root, self.ledger, self.remote, staging=self.staging, code=self.code)
            # A failed transfer/read-back leaves the intent intact across a
            # process restart. Clear it only after the remote pointer verifies.
            (self.control / "pending_control.json").unlink()
            for snapshot_id, record in self.ledger.read()["snapshots"].items():
                if record["state"] == "verified":
                    shutil.rmtree(self.staging / snapshot_id / "payload", ignore_errors=True)
            return pointer

    def lock_final_test(self) -> None:
        """Make the irreversible test-access gate durable before reading labels.

        A retry publishes the lock even when it was already set locally by an
        interrupted attempt. Fresh-root bootstrap therefore cannot unlock a
        campaign after labels have been exposed.
        """
        if not self.operational.get("control_state", True):
            raise AdmissionError("Durable control-state backup is required before final-test access")
        self.worker.wait()
        with self._control_lock:
            self._mark_control_pending("final_test_lock")
            self.ledger.mark_final_test_opened()
            self.publish_control_state()

    @classmethod
    def bootstrap(cls, protocol: dict, root: Path, *, remote, operational: dict | None = None, **kwargs) -> "Campaign":
        """Rebuild a campaign in an EMPTY root from the newest verified control state.

        Small evidence files of every archived job are restored with SHA
        checks; checkpoints stay remote and are restored on demand. Completed
        jobs are therefore skipped, never retrained.
        """
        root = Path(root).resolve()
        suffix = "_pilot" if protocol.get("pilot") else "_smoke" if protocol["smoke"] else ""
        outcome = bootstrap_control(root, remote, protocol["campaign_id"] + suffix)
        stored = _json(root / "control" / "protocol.json")
        if stored["protocol_hash"] != protocol["protocol_hash"]:
            raise ValueError("Recovered control state belongs to a different protocol")
        campaign = cls(protocol, root, remote=remote, operational=operational or _json(root / "control" / "operational.json"),
                       session=None, **kwargs)
        restored = []
        for key, job in campaign.ledger.read()["jobs"].items():
            small = [path for path, record in job["files"].items()
                     if "archive" in record and not path.endswith(".pt") and not (root / path).exists()]
            if small:
                restored += campaign.restore(key, small)
            with campaign.ledger.transaction() as data:
                for path, record in data["jobs"][key]["files"].items():
                    if path.endswith(".pt") and not (root / path).exists() and record.get("residency") == "local":
                        record["residency"] = "remote_only"
        campaign.bootstrap_report = dict(outcome, restored_small_files=len(restored))
        return campaign

    # ------------------------------------------------------------- guards
    @contextmanager
    def training_lock(self, *, blocking: bool = True):
        """Campaign-wide lock held by training and by final-test/freeze.

        Final-test access and report freezing cannot interleave with a running
        queue; every mutating training entrypoint re-checks the test gate
        while holding this lock.
        """
        import fcntl
        path = self.ledger.path.parent / "training.lock"
        with path.open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError as error:
                raise AdmissionError("The campaign queue is active; final-test/freeze must wait") from error
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def assert_training_allowed(self) -> None:
        if self.ledger.read()["final_test_opened"]:
            raise AdmissionError("Final-test labels were opened; no further training or selection")

    def recover_backups(self) -> dict:
        """Retry outstanding archives recorded in the ledger before new work.

        The in-memory worker is fresh after a restart; the ledger is the
        source of truth. Staged/uploading/failed snapshots are republished
        synchronously; a failure keeps blocking admission across restarts.
        Completed-but-unarchived jobs are snapshotted again.
        """
        result = {"republished": [], "abandoned_resume": [], "completion_rebuilt": []}
        data = self.ledger.read()
        for snapshot_id, record in sorted(data["snapshots"].items()):
            if record["state"] == "verified":
                continue
            directory = self.staging / snapshot_id
            if self.worker.pending is not None and Path(self.worker.pending).name == snapshot_id:
                continue  # In flight in this process; not a persisted failure.
            if (directory / "payload" / "manifest.json").is_file():
                try:
                    self._publish(directory)
                except Exception as error:
                    raise AdmissionError(f"Outstanding backup {snapshot_id} still fails: {error}") from error
                result["republished"].append(snapshot_id)
            elif record["kind"] == "resume":
                with self.ledger.transaction() as live:
                    live["snapshots"][snapshot_id]["state"] = "abandoned"
                result["abandoned_resume"].append(snapshot_id)
            else:
                with self.ledger.transaction() as live:
                    live["snapshots"][snapshot_id]["state"] = "abandoned"
        for key, job in self.ledger.read()["jobs"].items():
            status = job["status"]
            if status.get("trained") and status.get("evaluated") and not status.get("backed_up"):
                directory = self.root / job["directory"]
                job_spec = _json(directory / "job.json")["job"]
                self._complete_backup(job_spec, directory)
                self.worker.wait()
                result["completion_rebuilt"].append(key)
        return result

    def restore_resume_state(self, job: dict, directory: Path) -> list[str]:
        """Restore the latest verified resume generation instead of restarting.

        If local stage files are gone but the ledger holds archived copies
        (from a verified resume snapshot), restore last/best/job.json with SHA
        verification. Without any archived progress, a fresh start is
        recorded explicitly in the ledger.
        """
        record = self.ledger.job(job["key"]) or {"files": {}}
        relative = str(directory.relative_to(self.root))
        wanted = [f"{relative}/stage/last.pt", f"{relative}/stage/best.pt", f"{relative}/job.json"]
        missing = [path for path in wanted if not (self.root / path).is_file()]
        archived = [path for path in missing if "archive" in record["files"].get(path, {})]
        if f"{relative}/stage/last.pt" in missing and f"{relative}/stage/last.pt" not in archived:
            if (directory / "stage" / "best.pt").is_file():
                raise RecoveryBlocked(f"{job['key']} has best.pt but no resumable last.pt locally or archived")
            if record.get("started_unix"):
                self.ledger.update_job(job["key"], restart_from_scratch_unix=self.clock(),
                                       restart_reason="no local or archived resume state")
            return []
        if archived:
            self.restore(job["key"], archived)
        return archived

    # ------------------------------------------------------------ backups
    def _publish(self, snapshot_dir: Path) -> None:
        started = time.perf_counter()
        self._mark_control_pending("snapshot_publication")
        record = publish_snapshot(snapshot_dir, self.remote, self.ledger)
        manifest = record["manifest"]
        with self.ledger.transaction() as data:
            data["snapshots"][manifest["snapshot_id"]]["publish_seconds"] = time.perf_counter() - started
        if manifest["kind"] == "control":
            return
        if manifest["label"] == "complete":
            with self.ledger.transaction() as data:
                job = data["jobs"][manifest["job_key"]]
                job["completion_snapshot"] = manifest["snapshot_id"]
                job["status"]["backed_up"] = True
        elif manifest["kind"] == "group":
            with self.ledger.transaction() as data:
                data.setdefault("groups", {})[manifest["job_key"]] = {"snapshot_id": manifest["snapshot_id"],
                                                                     "state": "verified"}
        # After every verified archive barrier, publish the control state so a
        # fresh root can discover this progress (ledger, deadline, plans...).
        # Payload cleanup happens only after that control acknowledgment.
        self.publish_control_state()
        if not self.operational.get("control_state", True):
            shutil.rmtree(Path(snapshot_dir) / "payload", ignore_errors=True)

    def _submit(self, snapshot_dir: Path, *, barrier: bool) -> None:
        self.worker.wait()  # At most one pending/in-flight snapshot.
        self.worker.submit(snapshot_dir)
        if barrier:
            self.worker.wait()

    def _files(self, directory: Path) -> list[str]:
        files = []
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not path.name.endswith((".part", ".lock", ".tmp")):
                files.append(str(path.relative_to(self.root)))
        return files

    def resume_hook(self, job: dict, directory: Path):
        interval = self.operational.get("remote_resume_interval_seconds")

        def hook(event, info):
            if event != "epoch_end" or not interval:
                return
            last = self._last_remote_resume.setdefault(job["key"], self.clock())
            if self.clock() - last < interval:
                return
            # Due: apply backpressure at this safe boundary. Wait for the one
            # pending upload (a failure raises and stops admission) instead of
            # silently skipping, so the recovery gap stays bounded by
            # interval + one upload duration.
            self.worker.wait()
            stage = directory / "stage"
            # One quiescent generation: resume state, its selected model and config.
            files = [str(p.relative_to(self.root)) for p in (stage / "last.pt", stage / "best.pt",
                                                              directory / "job.json") if p.is_file()]
            snapshot = build_snapshot(self.root, self.staging, self.ledger, kind="resume", job_key=job["key"],
                                      label=f"epoch{info['epoch']}", files=files,
                                      metadata={"job": job, "epoch": info["epoch"], "event": event,
                                                "best_epoch": info["best_epoch"]})
            self.worker.submit(snapshot)
            self._last_remote_resume[job["key"]] = self.clock()
        return hook

    # --------------------------------------------------------------- status
    def job_directory(self, job: dict) -> Path:
        return self.root / "jobs" / job["key"]

    def expected_identity(self, job: dict) -> str:
        return canonical_hash(semantic_config(self.engine_config(job)))

    def engine_config(self, job: dict) -> dict:
        """Resolve this campaign's settings; versioned baseline runners override it."""
        return engine_config(self.protocol, job)

    def validation_report(self, model, collator, records, memory, config):
        from .engine import compact_report
        from .prediction import evaluate_domains
        return compact_report(evaluate_domains(model, None, collator, records, memory, config,
                                               method="sequential", selection_metric="macro_f1"))

    def is_complete(self, job: dict) -> bool:
        record = self.ledger.job(job["key"])
        if record and record.get("identity") not in (None, self.expected_identity(job)):
            raise RecoveryBlocked(f"{job['key']} exists with a different scientific identity; not retraining")
        return bool(record and all(record["status"].get(k) for k in ("trained", "evaluated", "backed_up")))

    def verified_result(self, job: dict, error=DependencyError) -> dict:
        """A run's result only if complete, verified, unedited and identical in identity."""
        data = self.ledger.read()
        record = data["jobs"].get(job["key"])
        if not record or not all(record["status"].get(k) for k in ("trained", "evaluated", "backed_up")):
            raise error(f"Missing or unverified run: {job['key']}")
        snapshot = data["snapshots"].get(record.get("completion_snapshot") or "")
        if not snapshot or snapshot["state"] != "verified":
            raise error(f"Run lacks a verified completion snapshot: {job['key']}")
        path = self.root / record["directory"] / "result.json"
        relative = str(path.relative_to(self.root))
        if not path.is_file():
            self.restore(job["key"], [relative])
        archived = [entry for entry in snapshot["manifest"]["files"] if entry["path"] == relative]
        actual = sha256_file(path)
        if len(archived) != 1 or archived[0]["sha256"] != actual or record.get("result_sha256") != actual:
            raise error(f"Result artifact was edited after backup: {job['key']}")
        result = _json(path)
        identity = self.expected_identity(job)
        if (result.get("identity") != identity or record.get("identity") != identity
                or result.get("protocol_id") != self.protocol["protocol_id"]
                or result.get("smoke") != self.protocol["smoke"]
                # Pilot evidence is usable only inside its own isolated pilot
                # campaign (e.g. pilot source -> pilot target fan-out).
                or bool(result.get("pilot")) != bool(self.protocol.get("pilot"))):
            raise error(f"Run identity, protocol, smoke or pilot status is not admissible: {job['key']}")
        return result

    # ------------------------------------------------------------ admission
    def estimate_seconds(self, job: dict) -> float:
        """Conservative per-job cost: max(piloted estimate, measured end-to-end).

        Measured costs include setup, training, evaluation, snapshot freezing
        and the run's own archive upload/verification time.
        """
        category = job_category(job)
        data = self.ledger.read()
        measured = []
        for record in data["jobs"].values():
            if record.get("category") == category and record.get("end_to_end_seconds") and record["status"].get("evaluated"):
                upload = data["snapshots"].get(record.get("completion_snapshot") or "", {}).get("publish_seconds", 0.0)
                measured.append(record["end_to_end_seconds"] + upload)
        estimates = self.operational.get("estimates_seconds", {})
        piloted = next((float(estimates[key]) for key in (category, category.rsplit(":", 1)[0], job["kind"])
                        if key in estimates), None)
        candidates = measured + ([piloted] if piloted is not None else [])
        if not candidates:
            raise AdmissionError(f"No measured or piloted cost for {category}; run a timing pilot first")
        return float(max(candidates))

    def backlog_seconds(self) -> float:
        if not self.worker.busy:
            return 0.0
        observed = [s.get("publish_seconds", 0.0) for s in self.ledger.read()["snapshots"].values()]
        return max([float(self.operational.get("pending_upload_seconds", 0))] + observed)

    def outstanding_backups(self) -> list[str]:
        """Unverified snapshots other than the one this process is uploading now."""
        pending = Path(self.worker.pending).name if self.worker.pending else None
        return sorted(snapshot_id for snapshot_id, record in self.ledger.read()["snapshots"].items()
                      if record["state"] in {"staged", "uploading", "failed"} and snapshot_id != pending)

    def admit_group(self, name: str, jobs: list[dict]) -> dict:
        self.assert_training_allowed()
        if (self.control / "pending_control.json").exists() and not self.worker.busy:
            self.ensure_recovered()
        if self.worker.error is not None:
            raise AdmissionError("A backup failed; new work is blocked until it is resolved")
        outstanding = self.outstanding_backups()
        if outstanding:
            raise AdmissionError(f"Persisted backups are unresolved; recover them first: {outstanding[:3]}")
        if self.session is None:
            raise AdmissionError("No persisted session deadline")
        estimate = sum(self.estimate_seconds(job) for job in jobs) + self.backlog_seconds()
        reserve = max(4 * 3600.0, float(self.operational.get("final_reserve_seconds", 0)))
        remaining = self.session["deadline_unix"] - self.clock() - reserve
        decision = {"group": name, "jobs": len(jobs), "estimate_seconds": estimate,
                    "remaining_before_reserve_seconds": remaining, "reserve_seconds": reserve,
                    "admitted": estimate <= remaining}
        with self.ledger.transaction() as data:
            data.setdefault("admissions", []).append(dict(decision, unix=self.clock()))
        if not decision["admitted"]:
            raise AdmissionError(f"Group {name} does not fit before the final reserve: {decision}")
        return decision

    # ------------------------------------------------------------- models
    @staticmethod
    def _build(config: dict):
        from ccspeech.models import build_model
        from .data import make_collator
        from .engine import _device
        from .state import seed_everything
        import torch
        device = _device(config)
        seed_everything(config["seed"])
        torch.set_num_threads(config["runtime"].get("num_threads", 4))
        model = build_model(config["model"], 2).to(device)
        retrieval = deepcopy(model).requires_grad_(False).eval()
        collator = make_collator(config["model"], config["training"]["max_length"])
        return model, retrieval, collator

    def _data(self, config: dict):
        from .engine import audit_split_separation, data_fingerprint, load_split
        fingerprint = data_fingerprint(config)
        for split in ("train", "validation"):
            relative = f"{config['data']['speech_dir']}/{split}.csv"
            if fingerprint.get(relative) != self.protocol["data"]["manifest_sha256"][split]:
                raise ValueError(f"{split} manifest differs from the pinned protocol hash")
        train, validation = load_split(config, "train"), load_split(config, "validation")
        audit_split_separation(train, validation, True)
        return fingerprint, train, validation

    # ---------------------------------------------------------------- jobs
    def run_job(self, job: dict) -> dict:
        """Direct single-job entry point (the CLI uses run_plan).

        On the first call in a process it performs the same persisted backup
        recovery as run_plan, so a restart cannot bypass a failed archive.
        Uploads started by THIS process's worker keep overlapping normally.
        """
        with self.training_lock():
            self.ensure_recovered()
            return self._run_job(job)

    def ensure_recovered(self) -> dict | None:
        pending_control = self.control / "pending_control.json"
        if self._recovered and (not pending_control.exists() or self.worker.busy):
            return None
        result = self.recover_backups()
        if pending_control.exists():
            try:
                self.publish_control_state()
            except Exception as error:
                raise AdmissionError(f"Outstanding control-state backup still fails: {error}") from error
        if self.worker.error is not None and not self.worker.busy:
            self.worker.clear_error()  # Persisted archive/control recovery succeeded.
        recover_evictions(self.root, self.ledger, self.remote)
        self._recovered = True
        return result

    def _run_job(self, job: dict) -> dict:
        invocation_started = time.perf_counter()
        self.assert_training_allowed()
        key = job["key"]
        directory = self.job_directory(job)
        config = self.engine_config(job)
        identity = canonical_hash(semantic_config(config))
        record = self.ledger.job(key)
        if record and record["status"].get("trained") and record["status"].get("evaluated"):
            result_path = directory / "result.json"
            if not result_path.is_file():
                raise RecoveryBlocked(f"{key} is complete in the ledger but result.json is absent")
            if record.get("identity") != identity:
                raise RecoveryBlocked(f"{key} completed with a different identity")
            if not record["status"].get("backed_up"):
                self._complete_backup(job, directory)
            return _json(result_path)
        if self.worker.error is not None:
            raise AdmissionError("A backup failed; new work is blocked")
        ensure_space(self.root, int(self.operational.get("projected_job_bytes", 0)), self.reserve_bytes,
                     minimum_reserve=self.minimum_reserve)
        self.ledger.update_job(key, kind=job["kind"], group=job["group"], category=job_category(job),
                               identity=identity, directory=str(directory.relative_to(self.root)), active=True)
        self.restore_resume_state(job, directory)
        if not (record or {}).get("started_unix"):
            self.ledger.update_job(key, started_unix=self.clock())
        started = time.perf_counter()
        from .state import atomic_json, exclusive_run
        with exclusive_run(directory):
            job_file = directory / "job.json"
            if job_file.exists() and _json(job_file)["identity"] != identity:
                raise ValueError(f"{key} exists with a different scientific identity")
            if not job_file.exists():
                atomic_json(job_file, {"job": job, "identity": identity, "engine_config": config,
                                       "protocol_id": self.protocol["protocol_id"],
                                       "protocol_hash": self.protocol["protocol_hash"]})
            runner = {"source": self._run_source, "joint": self._run_joint, "target": self._run_target}[job["kind"]]
            result = runner(job, config, directory)
            result.update(job=job, identity=identity, protocol_id=self.protocol["protocol_id"],
                          protocol_hash=self.protocol["protocol_hash"], smoke=self.protocol["smoke"],
                          pilot=bool(self.protocol.get("pilot")),
                          wall_seconds_this_invocation=time.perf_counter() - started)
            atomic_json(directory / "result.json", result)
        self.ledger.update_job(key, active=False, status={"evaluated": True},
                               compute_seconds=result["costs"]["train_seconds"] + result["costs"]["evaluation_seconds"],
                               result_sha256=sha256_file(directory / "result.json"))
        if job["kind"] == "source":
            self.ledger.pin([str((directory / "stage" / "best.pt").relative_to(self.root))]
                            + [str(p.relative_to(self.root)) for p in sorted((directory / "memory").glob("*.pt"))])
        self._complete_backup(job, directory)
        previous = (self.ledger.job(key) or {}).get("end_to_end_seconds", 0.0)
        # Includes setup, previous-upload backpressure and snapshot freezing;
        # the asynchronous archive time is recorded on the snapshot itself.
        self.ledger.update_job(key, end_to_end_seconds=previous + time.perf_counter() - invocation_started)
        return result

    def _complete_backup(self, job: dict, directory: Path) -> None:
        # Backlog barrier BEFORE materializing: never two staged snapshots.
        self.worker.wait()
        dependencies = []
        if job["kind"] == "target":
            source = self.ledger.job(f"S-{job['order'][0]}-s{job['seed']}")
            dependencies = [source["completion_snapshot"]]
        snapshot = build_snapshot(self.root, self.staging, self.ledger, kind=job["kind"], job_key=job["key"],
                                  label="complete", files=self._files(directory),
                                  metadata={"job": job, "protocol_hash": self.protocol["protocol_hash"]},
                                  dependencies=dependencies)
        # Source fan-out is an immediate verified barrier; other runs upload in
        # the background while the next admitted job starts (one slot only).
        self._submit(snapshot, barrier=job["kind"] == "source")

    def _evaluate(self, model, retrieval, collator, records, memory, config, view, path: Path,
                  predictions: Path, include_intervals=False):
        from .engine import _save_predictions, compact_report
        from .prediction import evaluate_domains
        from .state import atomic_json
        if path.is_file():
            return _json(path)
        started = time.perf_counter()
        limit = config["runtime"].get("pilot_local_query_limit") if view != "direct" else None
        if limit is not None:
            if not self.protocol.get("pilot"):
                raise ValueError("Local-query subsampling is a pilot-only timing device")
            records = {domain: sorted(rows, key=lambda row: row["example_id"])[:limit]
                       for domain, rows in records.items()}
        report = evaluate_domains(model, retrieval if view == "nearest_local" else None, collator, records, memory,
                                  config, method=VIEW_METHOD[view], selection_metric="macro_f1",
                                  include_intervals=include_intervals)
        _save_predictions(predictions, report)
        compact = compact_report(report)
        compact["view"] = view
        compact["seconds"] = time.perf_counter() - started
        if limit is not None:
            compact["pilot_local_query_limit_per_language"] = limit
        atomic_json(path, compact)
        return compact

    def _run_source(self, job, config, directory):
        from ccspeech.methods.memory import ReservoirMemory
        from ccspeech.models import configure_updates
        from .engine import _environment, _memory_cost, compact_report
        from .loop import train_stage
        from .prediction import evaluate_domains
        from .state import atomic_checkpoint, portable_memory_state, read_checkpoint
        language = job["language"]
        fingerprint, train, validation = self._data(config)
        model, retrieval, collator = self._build(config)
        configure_updates(model, config["updates"])
        fractions = self.protocol["memory"]["fractions"]
        reservoirs = [ReservoirMemory(capacity(self.protocol, language, f), reservoir_seed(job["seed"], language, f))
                      for f in fractions]
        memory = ReservoirMemory(0, job["seed"])
        stage_dir = directory / "stage"
        started = time.perf_counter()
        own = {language: validation[language]}
        stage = train_stage(model, retrieval, collator, train[language], memory, config, stage_dir,
                            stage=f"source-{language}", epochs=config["training"]["epochs"], method="sequential",
                            resume=(stage_dir / "last.pt").exists(), admission_memories=reservoirs,
                            validate_fn=lambda m, b: self.validation_report(m, collator, own, b, config),
                            on_checkpoint=self.resume_hook(job, directory))
        train_seconds = time.perf_counter() - started
        self.ledger.update_job(job["key"], status={"trained": True})
        memories = {}
        for fraction, reservoir in zip(fractions, reservoirs):
            if reservoir.seen != len(train[language]) and not self.protocol.get("pilot"):
                raise RuntimeError("Source reservoir did not observe every TRAIN window exactly once")
            path = directory / "memory" / f"{fraction_label(fraction)}.pt"
            if not path.exists():
                atomic_checkpoint(path, {"schema_version": 1, "kind": "source_memory", "fraction": fraction,
                                         "capacity": reservoir.capacity, "source_job": job["key"],
                                         "admission": "first_encounter_pre_update_logits_fixed_public_keys",
                                         "reservoir_seed": reservoir_seed(job["seed"], language, fraction),
                                         "memory_state": portable_memory_state(reservoir)})
            cost = _memory_cost(reservoir, "speech")
            cost.pop("referenced_audio_bytes", None)
            memories[fraction_label(fraction)] = dict(cost, sha256=sha256_file(path), fraction=fraction,
                                                      train_windows=len(train[language]))
        coverage = {"train_windows": len(train[language]), "observed_windows": reservoirs[0].seen,
                    "complete": reservoirs[0].seen == len(train[language])}
        if self.protocol.get("pilot"):
            neighbors = self.protocol["methods"]["mbpa_speech"]["neighbors"]
            core = memories[fraction_label(self.protocol["memory"]["core_fraction"])]
            if core["entries"] <= neighbors:
                raise RuntimeError("Pilot source did not observe enough TRAIN windows to populate a buffer larger "
                                   "than the MbPA K; increase the pilot step budget")
        best = read_checkpoint(stage_dir / "best.pt")
        model.load_state_dict(best["model_state"], strict=True)
        started = time.perf_counter()
        baseline = self._evaluate(model, None, collator, validation, ReservoirMemory(0, job["seed"]), config,
                                  "direct", directory / "eval" / "baseline_direct.json",
                                  directory / "validation" / "baseline_direct")
        evaluation_seconds = time.perf_counter() - started
        return {"kind": "source", "data_fingerprint": fingerprint, "best_sha256": sha256_file(stage_dir / "best.pt"),
                "best_epoch": stage["best_epoch"], "early_stopped": stage["early_stopped"],
                "epochs_completed": stage["epochs_completed"], "memories": memories,
                "baseline": baseline, "training_stats": stage["training_stats"], "environment": _environment(),
                "source_coverage": coverage,
                "selection": "own_language_participant_macro_f1",
                "costs": {"train_seconds": train_seconds, "evaluation_seconds": evaluation_seconds}}

    def _run_joint(self, job, config, directory):
        from ccspeech.methods.memory import ReservoirMemory
        from ccspeech.models import configure_updates
        from .engine import _environment, compact_report
        from .loop import train_stage
        from .prediction import evaluate_domains
        from .state import read_checkpoint
        fingerprint, train, validation = self._data(config)
        model, _, collator = self._build(config)
        configure_updates(model, config["updates"])
        memory = ReservoirMemory(0, job["seed"])
        stage_dir = directory / "stage"
        started = time.perf_counter()
        stage = train_stage(model, None, collator, train["en"] + train["zh"], memory, config, stage_dir,
                            stage="joint", epochs=config["training"]["epochs"], method="sequential",
                            resume=(stage_dir / "last.pt").exists(),
                            validate_fn=lambda m, b: self.validation_report(m, collator, validation, b, config),
                            on_checkpoint=self.resume_hook(job, directory))
        train_seconds = time.perf_counter() - started
        self.ledger.update_job(job["key"], status={"trained": True})
        model.load_state_dict(read_checkpoint(stage_dir / "best.pt")["model_state"], strict=True)
        started = time.perf_counter()
        report = self._evaluate(model, None, collator, validation, memory, config, "direct",
                                directory / "eval" / "final_direct.json", directory / "validation" / "final_direct")
        return {"kind": "joint", "data_fingerprint": fingerprint, "best_sha256": sha256_file(stage_dir / "best.pt"),
                "best_epoch": stage["best_epoch"], "early_stopped": stage["early_stopped"],
                "epochs_completed": stage["epochs_completed"], "final": report,
                "training_stats": stage["training_stats"], "environment": _environment(),
                "selection": "equal_language_mean_participant_macro_f1",
                "costs": {"train_seconds": train_seconds, "evaluation_seconds": time.perf_counter() - started}}

    def source_artifacts(self, job: dict) -> dict:
        """Verified, locally present source weights and the branch's memory."""
        spec = source_job(job["order"][0], job["seed"])
        key = spec["key"]
        # Exact source identity (config/data/model/seed), archived result SHA
        # and verified completion snapshot are required before fan-out.
        result = self.verified_result(spec)
        record = self.ledger.job(key)
        directory = self.root / record["directory"]
        best = directory / "stage" / "best.pt"
        memory = directory / "memory" / f"{fraction_label(job['fraction'])}.pt"
        missing = [str(p.relative_to(self.root)) for p in (best, memory) if not p.is_file()]
        if missing:
            self.restore(key, missing)
        if sha256_file(best) != result["best_sha256"]:
            raise DependencyError(f"Source weights differ from the recorded SHA256 for {key}")
        if sha256_file(memory) != result["memories"][fraction_label(job["fraction"])]["sha256"]:
            raise DependencyError(f"Source memory differs from the recorded SHA256 for {key}")
        return {"key": key, "directory": directory, "best": best, "memory": memory, "result": result,
                "snapshot": record["completion_snapshot"]}

    def _run_target(self, job, config, directory):
        from ccspeech.methods.memory import ReservoirMemory
        from ccspeech.models import configure_updates
        from .engine import _environment, _memory_cost, compact_report
        from .loop import train_stage
        from .prediction import evaluate_domains
        from .state import read_checkpoint, rebind_memory, seed_everything
        source = self.source_artifacts(job)
        fingerprint, train, validation = self._data(config)
        model, retrieval, collator = self._build(config)
        model.load_state_dict(read_checkpoint(source["best"])["model_state"], strict=True)
        # Identical reset for every method: fresh RNG, adapters, optimizer.
        seed_everything(job["seed"] + 1_000_000)
        updates = configure_updates(model, config["updates"])
        seed_everything(job["seed"] + 1_000_000)
        method = job["method"]
        if method == "sequential":
            memory, retrieval = ReservoirMemory(0, job["seed"]), None
        else:
            state = read_checkpoint(source["memory"])
            memory = ReservoirMemory(state["capacity"], job["seed"])
            if state["capacity"] != config["memory"]["capacity"]:
                raise DependencyError("Source memory capacity differs from the branch capacity")
            memory.load_state_dict(state["memory_state"])
            rebind_memory(memory, Path(config["data"]["root"]))
        initial_memory = _memory_cost(memory, "speech") if memory.capacity else None
        if initial_memory:
            initial_memory.pop("referenced_audio_bytes", None)
        views = _views(method)
        started = time.perf_counter()
        source_views = {view: self._evaluate(model, retrieval, collator, validation, memory, config, view,
                                             directory / "eval" / f"source_{view}.json",
                                             directory / "validation" / f"source_{view}")
                        for view in views}
        source_eval_seconds = time.perf_counter() - started
        baseline_difference = _max_probability_difference(
            source["directory"] / "validation" / "baseline_direct", directory / "validation" / "source_direct")
        stage_dir = directory / "stage"
        started = time.perf_counter()
        stage = train_stage(model, retrieval, collator, train[job["order"][1]], memory, config, stage_dir,
                            stage=f"target-{order_label(job['order'])}", epochs=config["training"]["epochs"],
                            method=LOOP_METHOD[method], resume=(stage_dir / "last.pt").exists(),
                            validate_fn=lambda m, b: compact_report(evaluate_domains(
                                m, None, collator, validation, b, config, method="sequential",
                                selection_metric="macro_f1")),
                            on_checkpoint=self.resume_hook(job, directory))
        train_seconds = time.perf_counter() - started
        self.ledger.update_job(job["key"], status={"trained": True})
        best = read_checkpoint(stage_dir / "best.pt")
        model.load_state_dict(best["model_state"], strict=True)
        memory.load_state_dict(best["memory_state"])
        rebind_memory(memory, Path(config["data"]["root"]))
        started = time.perf_counter()
        final_views = {view: self._evaluate(model, retrieval, collator, validation, memory, config, view,
                                            directory / "eval" / f"final_{view}.json",
                                            directory / "validation" / f"final_{view}")
                       for view in views}
        final_eval_seconds = time.perf_counter() - started
        final_memory = _memory_cost(memory, "speech") if memory.capacity else None
        if final_memory:
            final_memory.pop("referenced_audio_bytes", None)
        cells = {view: {language: final_views[view]["domains"][language]["metrics"]["macro_f1"]
                        for language in ("en", "zh")} for view in views}
        stats = stage["training_stats"]
        return {"kind": "target", "data_fingerprint": fingerprint,
                "source": {"job_key": source["key"], "best_sha256": source["result"]["best_sha256"],
                           "memory_sha256": None if method == "sequential" else sha256_file(source["memory"]),
                           "snapshot_id": source["snapshot"]},
                "source_direct_max_probability_difference_vs_baseline": baseline_difference,
                "views": {"source": source_views, "final": final_views}, "cells": cells,
                "ranking_view": "nearest_local" if method == "mbpa_speech" else "direct",
                "best_sha256": sha256_file(stage_dir / "best.pt"), "best_epoch": stage["best_epoch"],
                "epochs_completed": stage["epochs_completed"], "updates": updates,
                "memory": {"initial": initial_memory, "final": final_memory},
                "sparse_replay_updates": stats.get("sparse_replay_updates", 0),
                "smart_controller": stage["smart_controller"], "training_stats": stats,
                "environment": _environment(),
                "costs": {"train_seconds": train_seconds,
                          "evaluation_seconds": source_eval_seconds + final_eval_seconds,
                          "source_view_seconds": source_eval_seconds, "final_view_seconds": final_eval_seconds}}

    # ----------------------------------------------------- retention/restore
    def verified_local(self, job_key: str, relative: str, *, repair: bool = True) -> Path:
        """Return a local file whose SHA256 equals its archived record.

        Absent files are restored; a present file with different bytes is
        quarantined and restored when ``repair`` (never loaded as-is).
        """
        record = self.ledger.job(job_key)
        entry = (record or {}).get("files", {}).get(relative)
        if entry is None or "sha256" not in entry:
            raise RecoveryBlocked(f"No archived SHA256 recorded for {relative}")
        path = self.root / relative
        if path.is_file() and sha256_file(path) != entry["sha256"]:
            if not repair:
                raise RecoveryBlocked(f"Local file differs from its verified archive: {relative}")
            path.rename(path.with_name(path.name + f".corrupt-{int(self.clock())}"))
        if not path.is_file():
            self.restore(job_key, [relative])
        if sha256_file(path) != entry["sha256"]:
            raise RecoveryBlocked(f"Restored file differs from its verified archive: {relative}")
        return path

    def restore(self, job_key: str, paths: list[str]) -> list[str]:
        try:
            return restore_files(self.root, self.ledger, self.remote, job_key, paths, staging_root=self.staging,
                                 reserve_bytes=self.reserve_bytes, minimum_reserve=self.minimum_reserve)
        except RestoreError as error:
            raise RecoveryBlocked(f"Archived artifact cannot be restored; not retraining: {error}") from error

    def evictable(self, record: dict) -> list[str]:
        directory = record["directory"]
        names = ["stage/last.pt"] if record["kind"] == "source" else ["stage/last.pt", "stage/best.pt"]
        return [f"{directory}/{name}" for name in names
                if record["files"].get(f"{directory}/{name}", {}).get("residency", "local") == "local"]

    def sweep_evictions(self) -> list[str]:
        if not self.operational.get("retention_enabled", False):
            return []
        if (self.control / "pending_control.json").exists():
            return []  # Keep local copies until their durable control acknowledgment.
        recover_evictions(self.root, self.ledger, self.remote)
        evicted = []
        for key, record in self.ledger.read()["jobs"].items():
            if record.get("active") or not all(record["status"].get(k) for k in ("trained", "evaluated", "backed_up")):
                continue
            candidates = [path for path in self.evictable(record) if (self.root / path).is_file()]
            if candidates:
                try:
                    evicted += evict(self.root, self.ledger, key, candidates, job_directory=record["directory"],
                                     remote=self.remote)
                except RetentionError:
                    continue  # Ineligible now; retried at a later boundary.
        return evicted

    # ------------------------------------------------------------- queues
    def run_plan(self, plan: dict, *, groups: list[str] | None = None, max_jobs: int | None = None) -> dict:
        with self.training_lock():
            return self._run_plan(plan, groups=groups, max_jobs=max_jobs)

    def _run_plan(self, plan: dict, *, groups: list[str] | None = None, max_jobs: int | None = None) -> dict:
        self.assert_training_allowed()
        validate_plan(self.protocol, plan)
        jobs = {job["key"]: job for job in plan["jobs"]}
        report = {"completed_groups": [], "ran": [], "skipped_complete": []}
        from .state import atomic_json
        atomic_json(self.control / "plans" / f"{plan['stage']}-{plan['plan_hash'][:16]}.json", plan)
        self._recovered = False
        report["recovered_backups"] = self.ensure_recovered()
        for group in plan["groups"]:
            if groups is not None and group["name"] not in groups:
                continue
            pending = [jobs[key] for key in group["jobs"] if not self.is_complete(jobs[key])]
            report["skipped_complete"] += [key for key in group["jobs"] if jobs[key] not in pending]
            if pending:
                self.admit_group(group["name"], pending)
            for job in pending:
                if max_jobs is not None and len(report["ran"]) >= max_jobs:
                    self.worker.wait()
                    return report
                self._run_job(job)
                report["ran"].append(job["key"])
                if self.worker.error is not None:
                    self.worker.wait()  # Raises: a failed backup blocks new admissions.
                self.sweep_evictions()
            self.worker.wait()
            self.group_summary(group["name"], [jobs[key] for key in group["jobs"]])
            report["completed_groups"].append(group["name"])
            self.sweep_evictions()
        self.worker.wait()
        return report

    def group_summary(self, name: str, jobs: list[dict]) -> Path:
        from .state import atomic_json
        data = self.ledger.read()
        rows = []
        for job in jobs:
            record = data["jobs"].get(job["key"])
            if not record or not all(record["status"].get(k) for k in ("trained", "evaluated", "backed_up")):
                raise DependencyError(f"Group {name} is incomplete: {job['key']}")
            snapshot = data["snapshots"][record["completion_snapshot"]]
            if snapshot["state"] != "verified":
                raise DependencyError(f"Group {name} has an unverified run: {job['key']}")
            rows.append({"job_key": job["key"], "completion_snapshot": record["completion_snapshot"],
                         "receipt_sha256": snapshot["receipt_sha256"], "result_sha256": record["result_sha256"]})
        path = self.root / "groups" / f"{name.replace(':', '_')}.json"
        content = {"schema_version": 1, "group": name, "protocol_hash": self.protocol["protocol_hash"],
                   "runs": rows, "complete": True}
        if path.exists():
            if _json(path) != content:
                raise ValueError(f"Group summary {name} already exists with different content")
        else:
            atomic_json(path, content)
        if data.get("groups", {}).get(name, {}).get("state") != "verified":
            snapshot = build_snapshot(self.root, self.staging, self.ledger, kind="group", job_key=name,
                                      label="summary", files=[str(path.relative_to(self.root))],
                                      metadata={"group": name},
                                      dependencies=[row["completion_snapshot"] for row in rows])
            self._submit(snapshot, barrier=True)
        return path

    def status(self) -> dict:
        data = self.ledger.read()
        jobs = data["jobs"]
        return {"campaign_id": self.campaign_id,
                "jobs": {state: sum(bool(j["status"].get(state)) for j in jobs.values())
                         for state in ("trained", "evaluated", "backed_up")},
                "active": [key for key, job in jobs.items() if job.get("active")],
                "snapshots": {state: sum(s["state"] == state for s in data["snapshots"].values())
                              for state in ("staged", "uploading", "verified", "failed")},
                "groups_verified": sorted(k for k, v in data.get("groups", {}).items() if v["state"] == "verified"),
                "uploaded_bytes": data["transfer"]["uploaded_bytes"],
                "evicted_files": sum(f.get("residency") == "evicted" for j in jobs.values() for f in j["files"].values()),
                "final_test_opened": data["final_test_opened"],
                "control_state_pending": (self.control / "pending_control.json").exists(),
                "deadline_unix": None if self.session is None else self.session["deadline_unix"]}


def _max_probability_difference(first: Path, second: Path) -> float | None:
    """Max absolute window-probability difference between two prediction dirs."""
    if not first.is_dir() or not second.is_dir():
        return None
    worst = 0.0
    for path in sorted(first.glob("*_examples.csv")):
        other = second / path.name
        if not other.is_file():
            return math.inf
        with path.open() as a, other.open() as b:
            rows_a, rows_b = list(csv.DictReader(a)), list(csv.DictReader(b))
        if [r["example_id"] for r in rows_a] != [r["example_id"] for r in rows_b]:
            return math.inf
        for row_a, row_b in zip(rows_a, rows_b):
            for key in row_a:
                if key.startswith("p_"):
                    worst = max(worst, abs(float(row_a[key]) - float(row_b[key])))
    return float(np.float64(worst))
