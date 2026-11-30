"""Runtime qualification for the speech_vast_v2 runner (pilot campaigns only).

``timing``: representative GPU pilots with the pinned Whisper-medium in an
isolated *_pilot campaign, archived to a hard-link local remote (timing only).
``drive``: one representative source->target checkpoint generation through
the production RcloneRemote to the private Results Drive, including resume
snapshot recovery, an interrupted upload with restart recovery, admission
backpressure, verified eviction, SHA-checked restore with identical
predictions, and a fresh-root control-state bootstrap.

All outputs are pilot-flagged and can never be selected or reused by research.
Only TRAIN/validation data are read.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ccspeech.backup import LocalDirRemote, RcloneRemote  # noqa: E402
from ccspeech.training import state as state_module  # noqa: E402
from ccspeech.training import loop as loop_module  # noqa: E402
from ccspeech.training.v2_protocol import (make_plan, resolve_protocol, source_job, target_job,  # noqa: E402
                                           joint_job)
from ccspeech.training.v2_runner import AdmissionError, Campaign, read_session  # noqa: E402

RESULT_FOLDER_ID = "1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf"
SAVES: list[dict] = []


class LinkRemote(LocalDirRemote):
    """Local timing remote that hard-links instead of copying (no extra disk)."""
    verification_type = "local_hardlink_remote_sha256_timing_only"

    def _copy_one(self, source, target):
        if target.exists():
            return super()._copy_one(source, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, target)


def _patch_saves():
    original = state_module.atomic_checkpoint

    def timed(path, value):
        started = time.perf_counter()
        original(path, value)
        SAVES.append({"name": Path(path).name, "seconds": time.perf_counter() - started,
                      "bytes": Path(path).stat().st_size})
    state_module.atomic_checkpoint = timed
    loop_module.atomic_checkpoint = timed


class Monitor:
    def __init__(self, path: Path):
        self.path, self.min_free, self.running = path, shutil.disk_usage(path).free, True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while self.running:
            self.min_free = min(self.min_free, shutil.disk_usage(self.path).free)
            time.sleep(.5)

    def stop(self):
        self.running = False
        self.thread.join()


def _protocol(args, runtime: dict) -> dict:
    contract = json.loads((REPO / "configs/protocols/speech_vast_v2.json").read_text())
    return resolve_protocol(contract, data_root=str(args.data_root), smoke=True, pilot=True,
                            runtime={"checkpoint_every": 100000, **runtime})


def _job_record(campaign: Campaign, job: dict, started: float, monitor: Monitor) -> dict:
    import torch
    result = json.loads((campaign.job_directory(job) / "result.json").read_text())
    ledger = campaign.ledger.job(job["key"])
    snapshot = campaign.ledger.snapshot(ledger["completion_snapshot"]) if ledger.get("completion_snapshot") else {}
    stats = result["training_stats"]
    views = {}
    for phase, items in result.get("views", {"final": {"direct": result.get("final") or result.get("baseline")}}).items():
        for view, report in items.items():
            costs = {domain: {k: v for k, v in item.get("cost", {}).items() if not isinstance(v, dict)}
                     for domain, item in report["domains"].items()}
            views[f"{phase}_{view}"] = {"seconds": report.get("seconds"), "cost": costs}
    return {"job": job["key"], "end_to_end_seconds_wall": time.perf_counter() - started,
            "ledger_end_to_end_seconds": ledger.get("end_to_end_seconds"),
            "compute_seconds": ledger.get("compute_seconds"), "costs": result["costs"],
            "publish_seconds": snapshot.get("publish_seconds"), "snapshot_bytes": snapshot.get("bytes"),
            "current_batches": stats["current_batches"], "current_presentations": stats["current_presentations"],
            "replay_presentations": stats["replay_presentations"],
            "sparse_replay_updates": stats.get("sparse_replay_updates"),
            "finite_loss": all(map(lambda v: v == v and abs(v) != float("inf"),
                                   (stats["current_loss_sum"], stats["objective_sum"]))),
            "mean_current_loss": stats["current_loss_sum"] / max(1, stats["current_batches"]),
            "optimizer": stats.get("optimizer"), "stage_elapsed_seconds": stats["elapsed_seconds"],
            "seconds_per_update": stats["elapsed_seconds"] / max(1, stats["current_batches"]),
            "cuda_peak_allocated_bytes": stats.get("cuda_peak_allocated_bytes"),
            "cuda_peak_reserved_bytes": stats.get("cuda_peak_reserved_bytes"),
            "process_cuda_max_allocated_bytes": torch.cuda.max_memory_allocated(),
            "checkpoint_disk_bytes": stats.get("checkpoint_disk_bytes"),
            "updates": {k: v for k, v in (result.get("updates") or {}).items() if k != "adapter_modules"},
            "adapter_modules": len((result.get("updates") or {}).get("adapter_modules", [])),
            "smart": (result.get("smart_controller") or {}).get("realised"),
            "smart_trajectory": (result.get("smart_controller") or {}).get("trajectory"),
            "source_coverage": result.get("source_coverage"), "views": views,
            "min_free_disk_bytes": monitor.min_free, "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def timing(args):
    import torch
    _patch_saves()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    runtime = {"max_steps_per_stage": args.steps, "evaluation_limit": args.evaluation_limit}
    if args.local_query_limit is not None:
        runtime["pilot_local_query_limit"] = args.local_query_limit
    protocol = _protocol(args, runtime)
    session = read_session(args.session)
    operational = {"estimates_seconds": {"source": 3600, "joint": 3600, "target": 3600}, "retention_enabled": True,
                   "control_state": True}
    campaign = Campaign(protocol, out / f"campaign-{protocol['protocol_hash'][:12]}",
                        remote=LinkRemote(out / f"link_remote-{protocol['protocol_hash'][:12]}"),
                        operational=operational, session=session)
    order = ["en", "zh"]
    jobs = [source_job("en", 31)]
    jobs += [target_job(order, m, "full", .1, 31, "P:A") for m in args.methods]
    jobs += [target_job(order, "er", s, .1, 31, "P:B") for s in args.scopes]
    if args.joint:
        jobs.append(joint_job(31))
    # Merge with earlier records so a resumed pilot never loses measurements.
    path = out / "timing_records.json"
    records = json.loads(path.read_text()) if path.exists() else []
    monitor = Monitor(out)
    for job in jobs:
        if campaign.is_complete(job):
            continue
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        SAVES.clear()
        status = {"job": job["key"], "state": "running", "unix": time.time()}
        (out / "progress.json").write_text(json.dumps(status))
        campaign.run_job(job)
        campaign.worker.wait()
        record = _job_record(campaign, job, started, monitor)
        record["atomic_saves"] = list(SAVES)
        record["protocol_hash"] = protocol["protocol_hash"]
        records = [r for r in records if r["job"] != job["key"] or r.get("protocol_hash") != protocol["protocol_hash"]]
        records.append(record)
        (out / "timing_records.json").write_text(json.dumps(records, indent=2, default=str))
        if job["kind"] == "target":
            # Disposable pilot checkpoints: free the timing remote's links.
            for path in (Path(campaign.remote.root) / "snapshots").glob(f"target__{job['key']}__*/payload/**/*.pt"):
                path.unlink()
        campaign.sweep_evictions()
    monitor.stop()
    (out / "progress.json").write_text(json.dumps({"state": "complete", "unix": time.time()}))
    print(json.dumps({"jobs": [r["job"] for r in records]}, indent=2))


def drive(args):
    import torch
    _patch_saves()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    protocol = _protocol(args, {"train_limit": args.train_limit, "evaluation_limit": args.evaluation_limit})
    campaign_id = protocol["campaign_id"] + "_pilot"
    base = f"continual-cognitive-speech/{campaign_id}"
    timeline = {"campaign_id": campaign_id, "remote_base": f"cl_results:{base}", "events": []}

    def event(name, **extra):
        timeline["events"].append({"event": name, "unix": time.time(), **extra})
        (out / "drive_timeline.json").write_text(json.dumps(timeline, indent=2, default=str))

    session = read_session(args.session)
    ops = {"estimates_seconds": {"source": 3600, "target": 3600, "joint": 3600}, "retention_enabled": False,
           "remote_resume_interval_seconds": 1e-9, "control_state": True}
    root = out / "campaign"
    remote = RcloneRemote("cl_results:", base, RESULT_FOLDER_ID)
    source = source_job("en", 31)
    target = target_job(["en", "zh"], "er", "full", .1, 31, "Q")
    plan = make_plan(protocol, "qualification", [source, target])
    monitor = Monitor(out)

    # 1. Source with a verified epoch-1 resume snapshot, then a simulated host loss.
    campaign = Campaign(protocol, root, remote=remote, operational=ops, session=session)
    original_hook = Campaign.resume_hook

    class HostLost(RuntimeError):
        pass

    def crashing(self, job, directory):
        hook = original_hook(self, job, directory)

        def wrapped(name, info):
            hook(name, info)
            if name == "epoch_end" and info["epoch"] == 1:
                started = time.perf_counter()
                self.worker.wait()
                event("resume_snapshot_verified", upload_wait_seconds=time.perf_counter() - started)
                raise HostLost("simulated host loss after the first epoch")
        return wrapped
    Campaign.resume_hook = crashing
    event("source_start")
    try:
        campaign.run_job(source)
    except HostLost:
        event("source_interrupted")
    Campaign.resume_hook = original_hook
    stage = campaign.job_directory(source) / "stage"
    for path in stage.iterdir():
        path.unlink()
    event("local_stage_deleted")
    ops_no_periodic = dict(ops, remote_resume_interval_seconds=None)
    campaign = Campaign(protocol, root, remote=remote, operational=ops_no_periodic, session=None)
    campaign.ledger.update_job(source["key"], active=False)
    started = time.perf_counter()
    campaign.run_job(source)  # Restores last/best from Drive, then continues.
    event("source_resumed_and_completed", seconds=time.perf_counter() - started,
          restart=campaign.ledger.job(source["key"]).get("restart_from_scratch_unix"))

    # 2. Target with an interrupted completion upload and restart recovery.
    def interrupting(command, **kwargs):
        if command[1] == "copy" and any(str(part).endswith("/payload") for part in command[3:4]):
            try:
                return subprocess.run(command, timeout=args.interrupt_after, **kwargs)
            except subprocess.TimeoutExpired:
                event("upload_interrupted", after_seconds=args.interrupt_after)
                return subprocess.CompletedProcess(command, 124, "", "interrupted")
        return subprocess.run(command, **kwargs)
    campaign.remote = RcloneRemote("cl_results:", base, RESULT_FOLDER_ID, runner=interrupting)
    started = time.perf_counter()
    campaign.run_job(target)
    try:
        campaign.worker.wait()
        event("target_upload_not_interrupted")
    except RuntimeError as error:
        event("target_upload_failed_as_injected", error=str(error.__cause__)[:200])
    event("target_trained", seconds=time.perf_counter() - started)
    blocked = Campaign(protocol, root, remote=RcloneRemote("cl_results:", base, RESULT_FOLDER_ID,
                                                           runner=lambda c, **k: subprocess.CompletedProcess(c, 1, "", "offline")
                                                           if c[1] == "copy" else subprocess.run(c, **k)),
                       operational=ops_no_periodic)
    try:
        blocked.run_plan(plan)
        event("admission_not_blocked_UNEXPECTED")
    except AdmissionError as error:
        event("admission_blocked_by_persisted_failure", error=str(error)[:200])
    healthy = Campaign(protocol, root, remote=remote, operational=dict(ops_no_periodic, retention_enabled=True))
    started = time.perf_counter()
    report = healthy.run_plan(plan)
    event("restart_recovered_backups", seconds=time.perf_counter() - started,
          recovered=report["recovered_backups"], ran=report["ran"])

    # 3. Verified eviction, restore from Drive and identical predictions.
    evicted = healthy.sweep_evictions()
    event("evicted", files=evicted)
    record = healthy.ledger.job(target["key"])
    relative = f"{record['directory']}/stage/best.pt"
    started = time.perf_counter()
    restored = healthy.verified_local(target["key"], relative)
    event("restored_target_best", seconds=time.perf_counter() - started, bytes=restored.stat().st_size)
    event("prediction_check", **_prediction_check(healthy, target))

    # 4. Fresh-root bootstrap from the Drive control state; no retraining.
    fresh = out / "fresh_root"
    calls = []
    real = loop_module.train_stage
    loop_module.train_stage = lambda *a, **k: calls.append(1) or real(*a, **k)
    started = time.perf_counter()
    rebuilt = Campaign.bootstrap(protocol, fresh, remote=remote, operational=ops_no_periodic)
    status = rebuilt.status()
    report = rebuilt.run_plan(plan)
    loop_module.train_stage = real
    event("fresh_root_bootstrap", seconds=time.perf_counter() - started, train_calls=len(calls), ran=report["ran"],
          session_preserved=rebuilt.session == read_session(args.session), status=status)
    monitor.stop()
    timeline["atomic_saves"] = SAVES
    timeline["min_free_disk_bytes"] = monitor.min_free
    timeline["snapshots"] = {k: {key: v.get(key) for key in ("kind", "label", "state", "bytes", "publish_seconds")}
                             for k, v in healthy.ledger.read()["snapshots"].items()}
    (out / "drive_timeline.json").write_text(json.dumps(timeline, indent=2, default=str))
    print(json.dumps({"events": [e["event"] for e in timeline["events"]]}, indent=2))


def _prediction_check(campaign: Campaign, job: dict) -> dict:
    """Recompute final direct validation predictions from the restored checkpoint."""
    import csv
    from ccspeech.methods.memory import ReservoirMemory
    from ccspeech.models import configure_updates
    from ccspeech.training.engine import load_split
    from ccspeech.training.prediction import evaluate_domains
    from ccspeech.training.state import read_checkpoint, seed_everything
    from ccspeech.training.v2_protocol import engine_config
    config = engine_config(campaign.protocol, job)
    model, _, collator = campaign._build(config)
    seed_everything(job["seed"] + 1_000_000)
    configure_updates(model, config["updates"])
    model.load_state_dict(read_checkpoint(campaign.job_directory(job) / "stage" / "best.pt")["model_state"])
    validation = load_split(config, "validation")
    report = evaluate_domains(model, None, collator, validation, ReservoirMemory(0), config, method="sequential",
                              selection_metric="macro_f1")
    worst = 0.0
    for domain, item in report["domains"].items():
        with (campaign.job_directory(job) / "validation" / "final_direct" / f"{domain}_examples.csv").open() as source:
            rows = {row["example_id"]: row for row in csv.DictReader(source)}
        for record, probability in zip(item["records"], item["probabilities"]):
            saved = rows[record["example_id"]]
            worst = max(worst, max(abs(float(saved[f"p_{i}"]) - float(p)) for i, p in enumerate(probability)))
    return {"max_abs_probability_difference": worst, "windows": sum(len(i["records"]) for i in report["domains"].values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("timing", "drive"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--data-root", type=Path, default=REPO / "data")
        command.add_argument("--session", type=Path, default=REPO / "runs/vast_v2/session.json")
        command.add_argument("--evaluation-limit", type=int, default=2)
    timing_parser = commands.choices["timing"]
    timing_parser.add_argument("--steps", type=int, default=60)
    timing_parser.add_argument("--methods", nargs="*", default=["sequential", "er", "derpp", "smart_replay_adaptive",
                                                                "mbpa_speech"])
    timing_parser.add_argument("--scopes", nargs="*", default=["added_only", "encoder_lora", "decoder_lora",
                                                               "both_lora"])
    timing_parser.add_argument("--joint", action="store_true")
    timing_parser.add_argument("--local-query-limit", type=int,
                               help="Pilot-only: local-view queries per language (K/steps/scope unchanged)")
    drive_parser = commands.choices["drive"]
    drive_parser.add_argument("--train-limit", type=int, default=3)
    drive_parser.add_argument("--interrupt-after", type=float, default=20.0)
    args = parser.parse_args()
    {"timing": timing, "drive": drive}[args.command](args)


if __name__ == "__main__":
    main()
