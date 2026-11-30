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

    started = time.perf_counter()
    healthy.publish_control_state()
    event("control_publish_timed", seconds=time.perf_counter() - started)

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


def estimate(args):
    """Operational manifest + projection from MEASURED pilot and Drive timings.

    Per-job end-to-end cost = epochs x (updates/epoch x measured s/update +
    validation windows x measured s/window + measured per-epoch saves) +
    evaluation views (MbPA local queries x measured s/query) + measured hash,
    upload and verification cost of the run's checkpoint generation. Epoch
    counts use the protocol maximum (early stopping can only shorten them).
    """
    from ccspeech.training.v2_protocol import PROTOCOL_ID
    records = json.loads(Path(args.timing).read_text())
    drive = json.loads(Path(args.drive).read_text()) if args.drive and Path(args.drive).exists() else {}
    contract = json.loads((REPO / "configs/protocols/speech_vast_v2.json").read_text())
    session = read_session(args.session)
    by_job = {}
    for record in records:
        by_job.setdefault(record["job"], record)
    def rate(key):
        return by_job[key]["seconds_per_update"]
    val_window = max(v["cost"][d]["prediction_seconds_per_query"] for r in records for v in r["views"].values()
                     for d in v["cost"] if v["cost"][d].get("direct_queries"))
    saves = [s for r in records for s in r.get("atomic_saves", [])]
    last_save = max(s["seconds"] for s in saves if s["name"] == "last.pt")
    best_save = max(s["seconds"] for s in saves if s["name"] == "best.pt")
    local_queries = [(c["local_wall_seconds"] + c["retrieval_wall_seconds"]) / c["local_queries"]
                     for r in records for v in r["views"].values() for c in v["cost"].values()
                     if c.get("local_queries")]
    # The MbPA pilot was stopped at the user's deferral before its record was
    # written; its completed local views remain the per-query evidence.
    for path in Path(args.timing).parent.glob("campaign-*/jobs/T-*-mbpa_speech-*/eval/*_local.json"):
        for cost in (item["cost"] for item in json.loads(path.read_text())["domains"].values()):
            if cost.get("local_queries"):
                local_queries.append((cost["local_wall_seconds"] + cost["retrieval_wall_seconds"])
                                     / cost["local_queries"])
    local_query = max(local_queries) if local_queries else None
    archive_bytes = by_job["S-en-s31"]["checkpoint_disk_bytes"]["best"] + by_job["S-en-s31"]["checkpoint_disk_bytes"]["last"]
    large = [v for v in drive.get("snapshots", {}).values()
             if v.get("state") == "verified" and (v.get("bytes") or 0) > 2 ** 30 and v.get("publish_seconds")]
    throughput = min((v["bytes"] / v["publish_seconds"] for v in large), default=None)
    control = [e["seconds"] for e in drive.get("events", []) if e["event"] == "control_publish_timed"]
    drive = dict(drive, measured_archive_bytes_per_second=throughput,
                 measured_control_publish_seconds=max(control, default=0.0))
    drive.pop("atomic_saves", None)
    if not throughput:
        raise SystemExit("Drive qualification throughput is required (run the drive command first)")
    archive_seconds = archive_bytes / throughput + drive.get("measured_control_publish_seconds", 0)
    train = {"en": 266, "zh": 309}
    val = {"en": 71, "zh": 99}
    priors = contract["optimization_priors"]
    per_epoch_save = last_save + best_save
    s_update = {"source": rate("S-en-s31"), "sequential": rate("T-en2zh-sequential-full-m10-s31"),
                "er": rate("T-en2zh-er-full-m10-s31"), "derpp": rate("T-en2zh-derpp-full-m10-s31")}
    smart = by_job["T-en2zh-smart_replay_adaptive-full-m10-s31"]
    smart_current_per_update = smart["current_presentations"] / smart["current_batches"]
    scopes = {s: rate(f"T-en2zh-er-{s}-m10-s31") / rate("T-en2zh-er-full-m10-s31")
              for s in ("added_only", "encoder_lora", "decoder_lora", "both_lora") if f"T-en2zh-er-{s}-m10-s31" in by_job}
    joint_rate = rate("J-s31") if "J-s31" in by_job else s_update["source"]
    restore_best = by_job["S-en-s31"]["checkpoint_disk_bytes"]["best"] / throughput
    estimates, expected = {}, {}
    for language in ("en", "zh"):
        epochs = priors[language]["epochs"]
        updates = -(-train[language] // 2)
        estimates[f"source:{language}"] = (epochs * (updates * s_update["source"] + val[language] * val_window
                                                     + per_epoch_save) + 170 * val_window + archive_seconds)
    estimates["joint"] = priors["joint"]["epochs"] * (288 * joint_rate + 170 * val_window + per_epoch_save) \
        + 170 * val_window + archive_seconds
    active = ["sequential", "er", "derpp", "smart_replay_adaptive"]
    worst_rate = max(s_update["er"], s_update["derpp"], smart["seconds_per_update"])
    def target_cost(method, target, factor, worst=True):
        epochs = priors[target]["epochs"]
        if method == "smart_replay_adaptive":
            # Worst case allowed by the controller: one current window per update
            # (N updates/epoch) at an ER-sized update. Expected uses the pilot ratio.
            updates = train[target] if worst else train[target] / smart_current_per_update
            per_update = worst_rate if worst else smart["seconds_per_update"]
        else:
            updates, per_update = -(-train[target] // 2), s_update[method]
        return (epochs * (updates * per_update * factor + 170 * val_window + per_epoch_save)
                + 2 * 170 * val_window + archive_seconds)
    for method in active:
        for target in ("en", "zh"):
            for scope, factor in [("full", 1.0)] + list(scopes.items()):
                if scope != "full" and method == "sequential":
                    continue
                estimates[f"target:{method}:{scope}:{target}"] = target_cost(method, target, factor)
                expected[f"target:{method}:{scope}:{target}"] = target_cost(method, target, factor, worst=False)
    groups = {"S": sum(estimates[f"source:{l}"] for l in ("en", "zh")) * 3, "J": estimates["joint"] * 3}
    for method in active:
        groups[f"A:{method}"] = 3 * sum(estimates[f"target:{method}:full:{t}"] for t in ("zh", "en"))
    replay = ["er", "derpp", "smart_replay_adaptive"]
    for scope in scopes:  # Winner unknown until A: bound by the slowest candidate per direction.
        groups[f"B:{scope}"] = 3 * sum(max(estimates[f"target:{m}:{scope}:{t}"] for m in replay) for t in ("zh", "en"))
    pair_bound = 3 * sum(max(estimates[f"target:{m}:{s}:{t}"] for m in replay for s in ["full", *scopes])
                         for t in ("zh", "en"))
    for fraction in ("05", "20", "15"):
        groups[f"D:{fraction}"] = pair_bound
    groups["C_optional_max18"] = 18 / 6 * pair_bound
    runs_admitted = 6 + 3 + 24 + 24 + 18 + 18
    final_per_run = 2 * 263 * val_window + restore_best + drive.get("measured_control_publish_seconds", 0) + 30
    reserve = max(4 * 3600.0, 1.25 * runs_admitted * final_per_run + 3600)
    final_test_direct = final_per_run
    final_test_mbpa = 2 * 2 * 263 * local_query if local_query else None
    manifest = {"schema_version": 1, "protocol_id": PROTOCOL_ID, "estimates_seconds": estimates,
                "final_reserve_seconds": reserve, "reserve_bytes": int(args.reserve_gib * 2 ** 30),
                "minimum_reserve_bytes": 40 * 2 ** 30,
                "projected_job_bytes": int(3 * by_job["S-en-s31"]["checkpoint_disk_bytes"]["last"]
                                           + 2 * by_job["S-en-s31"]["checkpoint_disk_bytes"]["best"]),
                "expected_seconds": expected,
                "scope": {"amendment": "r4_amendment1_mbpa_deferred_20261130", "deferred_methods": ["mbpa_speech"],
                          "mbpa_admission": "blocked: no estimate entry and plans reject deferred methods",
                          "final_reserve_runs": runs_admitted, "final_reserve_includes_mbpa": False},
                "remote_resume_interval_seconds": args.remote_resume_interval, "retention_enabled": True,
                "control_state": True,
                "measurements": {"seconds_per_update": s_update, "smart_current_per_update": smart_current_per_update,
                                 "lora_scope_rate_factor_vs_full_er": scopes, "joint_seconds_per_update": joint_rate,
                                 "validation_seconds_per_window": val_window, "last_save_seconds": last_save,
                                 "best_save_seconds": best_save, "mbpa_local_seconds_per_query": local_query,
                                 "archive_bytes_per_run": archive_bytes, "archive_seconds_per_run": archive_seconds,
                                 "drive": drive},
                "group_projection_seconds": groups,
                "final_test_projection_seconds": {"direct_per_run_including_restore": final_test_direct,
                                                  "deferred_mbpa_local_per_run": final_test_mbpa},
                "clock": {"started_unix": session["started_unix"], "deadline_unix": session["deadline_unix"],
                          "computed_unix": time.time(),
                          "remaining_hours": (session["deadline_unix"] - time.time()) / 3600}}
    Path(args.output).write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"groups_hours": {k: round(v / 3600, 2) for k, v in groups.items()},
                      "remaining_hours": round(manifest["clock"]["remaining_hours"], 2),
                      "reserve_hours": round(reserve / 3600, 2)}, indent=2))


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
    estimate_parser = commands.add_parser("estimate")
    estimate_parser.add_argument("--timing", type=Path, required=True)
    estimate_parser.add_argument("--drive", type=Path)
    estimate_parser.add_argument("--output", type=Path, required=True)
    estimate_parser.add_argument("--session", type=Path, default=REPO / "runs/vast_v2/session.json")
    estimate_parser.add_argument("--reserve-gib", type=float, default=40.0)
    estimate_parser.add_argument("--remote-resume-interval", type=float, default=3600.0)
    args = parser.parse_args()
    {"timing": timing, "drive": drive, "estimate": estimate}[args.command](args)


if __name__ == "__main__":
    main()
