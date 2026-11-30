"""Prioritized speech-only experiments and a measured-cost, resumable queue.

Planning and status use the standard library only. The queue never provisions a
GPU, downloads data, reads test labels, or selects experiments from test scores.
Its wall-time limit is a job-admission limit, not an interrupt of a running job.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import time

from .config import base_config, canonical_hash, merge_config, semantic_config, validate_config
from .budgets import fraction_capacity
from .suites import run_name

TRAIN_WINDOWS = {"en": 321, "zh": 371}
DATASET_CONTRACT = {
    "speech_dir": "processed/speech_v3", "train_windows": TRAIN_WINDOWS,
    "release_manifest": "configs/data/release_v3.json",
    "speech_zip_sha256": "3f838ef1b492d0bb576a2bd9cdbd8be259b24b281f8bfac3c6363352f6992f23",
    "manifest_sha256": {
        "processed/speech_v3/train.csv": "4372c6e1169e6b75bbc366f69cb77fab717f241a5020fb55e09de78508ce313d",
        "processed/speech_v3/validation.csv": "3955c05a997133ef16201297cedb6da5b9bad1624b602017f1aa50e79518f83f",
    },
    "memory_fraction_denominator": "first-domain training windows before adaptation",
    "memory_fraction_is_not": "replay/current minibatch ratio or participant percentage",
}
PRIORITIES = {
    0: "Independent English/Mandarin and joint references",
    1: "Both orders: sequential fine-tuning, ER, DER++ at 10% memory",
    2: "DER++ module and early/late placement ablations at 10% memory",
    3: "Smart ER comparison at 10% memory",
    4: "Cost-gated sparse replay and nearest/random MbPA comparisons",
    5: "Additional 5%, 15%, 20% memory budgets for ER, DER++, Smart ER",
    6: "Optional head/encoder update-frequency extension",
}


def _write_json(path: Path, value: dict, *, immutable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.is_symlink() or path.with_suffix(path.suffix + ".part").is_symlink():
        raise ValueError("Refusing symlink campaign output")
    if immutable and path.exists():
        if path.read_text() != payload:
            raise FileExistsError("Plan already differs; create a new plan directory")
        return
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(payload)
    temporary.replace(path)


def build_campaign(spec: dict) -> tuple[list[dict], list[dict]]:
    """Return ordered configs and comparison-group metadata; no data/model I/O."""
    if spec.get("design") == "staged_replay_v1":
        from .staged import build_staged
        return build_staged(spec)
    if spec.get("schema_version") != 1 or spec.get("phase") != "speech":
        raise ValueError("Campaign requires schema_version=1 and phase=speech")
    seeds = spec.get("seeds", [42, 43, 44])
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(s) is not int for s in seeds):
        raise ValueError("Every complete campaign comparison requires three distinct integer seeds")
    base = merge_config(base_config("speech"), {
        "data": {"speech_dir": DATASET_CONTRACT["speech_dir"]},
        "training": {"checkpoint_every": 50},
    })
    base = merge_config(base, spec.get("overrides", {}))
    multimodal = base["model"].get("architecture") == "mcivoice_caf"
    if base["data"]["speech_dir"] != DATASET_CONTRACT["speech_dir"]:
        raise ValueError("This campaign pins speech_v3; define a new protocol for other data")
    if base.get("runtime", {}).get("smoke") or any(
        base.get("runtime", {}).get(key) is not None
        for key in ("train_limit", "evaluation_limit", "max_steps_per_stage")
    ):
        raise ValueError("Campaign comparisons are full runs; pilots belong in separate configs")
    comparisons = []

    def add(priority, name, method, *, fraction=.1, updates=None, timescales=None, reference=False):
        comparisons.append({"priority": priority, "comparison": name, "method": method,
                            "fraction": fraction, "updates": updates or {"policy": "full"},
                            "timescales": timescales or {"head_interval": 1, "encoder_interval": 1},
                            "reference": reference})

    for method in ("separate", "joint"):
        add(0, f"reference_{method}", method, fraction=None, reference=True)
    for method in ("sequential", "er", "derpp"):
        add(1, f"core_{method}", method)
    for policy in ("classifier_only", "encoder_lora_only", "lora_classifier"):
        add(2, f"modules_{policy}", "derpp", updates={"policy": policy})
    if multimodal:
        # Keep the same backbone and vary the actual adapter insertion sites.
        # The generic lora_classifier condition above adapts both branches.
        for scope in ("encoder", "decoder", "decoder_cross_attention"):
            add(2, f"modules_{scope}_lora_classifier", "derpp",
                updates={"policy": "lora_classifier", "scope": scope})
    for placement in ("early", "late"):
        add(2, f"placement_{placement}", "derpp",
            updates={"policy": "lora_classifier", "placement": placement, "num_layers": 6})
    add(3, "smart_er", "smart_er")
    for method in ("sparse_replay", "mbpa", "mbpa_random"):
        add(4, f"local_{method}", method)
    # Group each fraction's three methods together in the queue. All use the
    # same input epochs, replay minibatch size and source-domain denominator.
    for fraction in (.05, .15, .20):
        for method in ("er", "derpp", "smart_er"):
            add(5, f"budget_{int(fraction * 100):02d}_{method}", method, fraction=fraction)
    for head, encoder in ((1, 4), (4, 4)):
        add(6, f"timescales_{head}_{encoder}", "derpp", updates={"policy": "lora_classifier"},
            timescales={"head_interval": head, "encoder_interval": encoder})
    configs, groups, seen = [], [], set()
    for comparison in comparisons:
        first = len(configs)
        orders = [("en", "zh")] if comparison["reference"] else [("en", "zh"), ("zh", "en")]
        for seed in seeds:
            # Keep both directions adjacent within a seed; finish all three
            # seeds for this comparison before proceeding to another group.
            for order in orders:
                config = merge_config(base, {"method": comparison["method"], "seed": seed,
                    "domains": list(order), "updates": comparison["updates"],
                    "timescales": comparison["timescales"],
                    "experiment_family": "speech_campaign/" + comparison["comparison"]})
                if multimodal:
                    policy = config["updates"]["policy"]
                    if policy in {"encoder_lora_only", "lora_classifier"}:
                        config["updates"].setdefault("scope", "encoder" if policy == "encoder_lora_only" else "both")
                if comparison["fraction"] is None:
                    config["memory"]["capacity"] = 0
                    for key in ("capacity_fraction", "capacity_fraction_denominator", "capacity_resolved_source_count"):
                        config["memory"].pop(key, None)
                else:
                    count, fraction = TRAIN_WINDOWS[order[0]], comparison["fraction"]
                    config["memory"].update(capacity=fraction_capacity(fraction, count),
                        capacity_fraction=fraction, capacity_fraction_denominator="source_training_windows",
                        capacity_resolved_source_count=count)
                validate_config(config)
                identity = canonical_hash(semantic_config(config))
                if identity in seen:
                    raise ValueError("Campaign contains duplicate scientific configurations")
                seen.add(identity)
                configs.append(config)
        groups.append({"comparison": comparison["comparison"], "priority": comparison["priority"],
                       "indices": list(range(first, len(configs))), "seeds": seeds,
                       "orders": [list(order) for order in orders],
                       "reference_note": "Separate trains both language models independently; joint pools both."
                       if comparison["reference"] else None})
    return configs, groups


def write_campaign(spec: dict, output: Path) -> dict:
    configs, groups = build_campaign(spec)
    entries = []
    for group in groups:
        for index in group["indices"]:
            config = configs[index]
            name = f"{index:04d}.json"
            entries.append({"index": index, "config": name, "run": run_name(config),
                "config_hash": canonical_hash(semantic_config(config)),
                "priority": group["priority"], "comparison": group["comparison"],
                "method": config["method"], "seed": config["seed"], "domains": config["domains"],
                "memory_fraction": config["memory"].get("capacity_fraction"),
                "memory_capacity": config["memory"]["capacity"]})
    priorities = ({0: "Independent language and joint references",
                   1: "Matched-replay core method comparison at 10%",
                   2: "Validation-selected replay method: update scopes",
                   3: "Competing methods at the validation-selected scope",
                   5: "Frozen best observed pair: additional memory capacities"}
                  if spec.get("design") == "staged_replay_v1" else PRIORITIES)
    manifest = {"schema_version": 1, "campaign_version": 1, "phase": "speech",
                "count": len(entries), "spec": spec, "dataset_contract": DATASET_CONTRACT,
                "priorities": priorities, "comparisons": groups, "runs": entries,
                "notice": "Planning only; no training, downloads, paid resources, or test access. "
                          "References are not duplicated for reversed display order. Each comparison has three seeds."}
    # Refuse changed plans before writing any replacement config.
    path = output / "plan.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise FileExistsError("Plan already differs; create a new plan directory")
    for index, config in enumerate(configs):
        _write_json(output / f"{index:04d}.json", config, immutable=True)
    _write_json(path, manifest, immutable=True)
    return manifest


def load_campaign(path: Path) -> tuple[dict, list[dict]]:
    plan = json.loads(path.read_text())
    if plan.get("campaign_version") != 1 or plan.get("phase") != "speech":
        raise ValueError("Expected a speech campaign plan")
    expected_configs, expected_groups = build_campaign(plan["spec"])
    if plan["comparisons"] != expected_groups or plan["count"] != len(expected_configs):
        raise ValueError("Campaign grouping/count differs from its specification")
    if plan.get("dataset_contract") != DATASET_CONTRACT or len(plan["runs"]) != plan["count"]:
        raise ValueError("Campaign data contract or run count differs")
    configs = []
    for index, (entry, expected) in enumerate(zip(plan["runs"], expected_configs)):
        filename = entry["config"]
        if Path(filename).name != filename or entry["index"] != index:
            raise ValueError("Unsafe campaign entry")
        config = json.loads((path.parent / filename).read_text())
        identity = canonical_hash(semantic_config(config))
        if config != expected or identity != entry["config_hash"] or run_name(config) != entry["run"]:
            raise ValueError("Campaign config changed; generate a new plan")
        group = next(g for g in expected_groups if index in g["indices"])
        if entry["comparison"] != group["comparison"] or entry["priority"] != group["priority"]:
            raise ValueError("Campaign run ordering/group metadata changed")
        configs.append(config)
    return plan, configs


def validate_timings(value: dict) -> dict:
    provenance = value.get("measurement_provenance")
    if value.get("schema_version") != 1 or not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("Timing estimates require schema_version=1 and measurement_provenance")
    factor = value.get("safety_factor", 1.5)
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor < 1:
        raise ValueError("Timing safety_factor must be finite and at least one")
    estimates = value.get("comparison_seconds", {})
    if not isinstance(estimates, dict):
        raise ValueError("comparison_seconds must map comparison names to measured estimates")
    for seconds in estimates.values():
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Every time estimate must be a positive finite number of seconds per run")
    return value


@contextmanager
def _queue_lock(path: Path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another campaign process is using this state") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run_campaign(plan_path: Path, *, through_priority: int, timings: dict,
                 output_root: Path = Path("runs"), data_root: str | None = None,
                 device: str | None = None, hours: float = 48, reserve_hours: float = 4,
                 min_free_gb: float = 20, state_path: Path | None = None,
                 session_deadline_unix: float | None = None,
                 runner=None, clock=time.time) -> dict:
    """Admit complete comparison groups by measured cost; resume safely.

    The deadline persists in state across restarts. A long in-flight job may
    overrun an estimate; only between-job admission is enforced. No job is
    silently shortened, no result is selected from test scores, and a failed
    job prevents advancement to lower priorities.
    """
    if type(through_priority) is not int or through_priority not in PRIORITIES:
        raise ValueError("through_priority must be between 0 and 6")
    if not math.isfinite(hours) or not math.isfinite(reserve_hours) or hours <= 0 or not 0 <= reserve_hours < hours:
        raise ValueError("Require 0 <= reserve_hours < hours")
    if not math.isfinite(min_free_gb) or min_free_gb < 0:
        raise ValueError("min_free_gb must be finite and nonnegative")
    if session_deadline_unix is not None and (type(session_deadline_unix) not in {int, float}
                                             or not math.isfinite(session_deadline_unix)):
        raise ValueError("Session deadline must be a finite Unix timestamp")
    plan, configs = load_campaign(plan_path)
    validate_timings(timings)
    state_path = state_path or plan_path.parent / "campaign_state.json"
    output_root = output_root.resolve()
    default_data_root = configs[0]["data"]["root"] if configs else plan["spec"].get("overrides", {}).get("data", {}).get("root", "data")
    contract = {"plan_hash": canonical_hash(plan), "output_root": str(output_root),
                "data_root": str(Path(data_root or default_data_root).resolve())}
    if session_deadline_unix is not None:
        contract["session_deadline_unix"] = session_deadline_unix
    with _queue_lock(state_path.with_suffix(".lock")):
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get("contract") != contract:
                raise ValueError("Campaign state belongs to another plan/data/output root")
            if state["hours"] != hours or state["reserve_hours"] != reserve_hours:
                raise ValueError("Existing campaign deadline is fixed; use the original hour budgets")
        else:
            now = clock()
            if session_deadline_unix is not None and session_deadline_unix <= now:
                raise ValueError("Session deadline has already passed; no new stage may start")
            deadline = min(now + hours * 3600, session_deadline_unix) if session_deadline_unix is not None else now + hours * 3600
            state = {"schema_version": 1, "contract": contract, "hours": hours, "reserve_hours": reserve_hours,
                     "started_unix": now, "deadline_unix": deadline,
                     "records": {}, "status": "ready"}
        state["last_timing_estimates"] = deepcopy(timings)
        state["min_free_gb"] = min_free_gb
        admission_deadline = state["deadline_unix"] - reserve_hours * 3600

        # Do not trust a persisted "complete" flag if outputs were deleted or
        # replaced. Production also checks current manifests and WAV hashes
        # once, so a resumed queue cannot hide changed inputs behind its ledger.
        actual_fingerprint = None
        if runner is None and configs:
            from .engine import data_fingerprint
            inspect_config = deepcopy(configs[0])
            if data_root is not None:
                inspect_config["data"]["root"] = data_root
            actual_fingerprint = data_fingerprint(inspect_config)
            if actual_fingerprint != DATASET_CONTRACT["manifest_sha256"]:
                raise ValueError("Prepared speech manifests differ from the pinned v3 campaign release")
        for index_text, record in state["records"].items():
            if record.get("status") != "complete":
                continue
            index = int(index_text)
            if index < 0 or index >= len(configs) or record.get("config_hash") != plan["runs"][index]["config_hash"]:
                raise ValueError("Campaign state config identity differs")
            result_path = (output_root / record["result_path"] / "result.json").resolve()
            if not result_path.is_relative_to(output_root):
                raise ValueError("Campaign result escapes output root")
            if not result_path.is_file():
                record["status"] = "incomplete"
                continue
            result = json.loads(result_path.read_text())
            if result.get("config_hash") != record["config_hash"]:
                raise ValueError("Completed campaign result config identity differs")
            if actual_fingerprint is not None and result.get("data_fingerprint") != actual_fingerprint:
                raise ValueError("Completed campaign data differ from current prepared inputs")

        def stop(reason, group=None):
            state.update(status="stopped", stop_reason=reason, next_comparison=group, updated_unix=clock())
            _write_json(state_path, state)
            return state

        for group in plan["comparisons"]:
            if group["priority"] > through_priority:
                return stop("requested_priority_complete", group["comparison"])
            indices = group["indices"]
            pending = [i for i in indices if state["records"].get(str(i), {}).get("status") != "complete"]
            if not pending:
                continue
            seconds = timings["comparison_seconds"].get(group["comparison"])
            if seconds is None:
                return stop("measurement_required", group["comparison"])
            estimate = seconds * timings.get("safety_factor", 1.5)
            if len(pending) * estimate > admission_deadline - clock():
                return stop("insufficient_time_for_complete_comparison", group["comparison"])
            for index in pending:
                if clock() + estimate > admission_deadline:
                    return stop("deadline_before_next_job", group["comparison"])
                disk_path = output_root
                while not disk_path.exists():
                    disk_path = disk_path.parent
                state["last_free_disk_bytes"] = shutil.disk_usage(disk_path).free
                if state["last_free_disk_bytes"] < min_free_gb * 1024**3:
                    return stop("insufficient_free_disk", group["comparison"])
                config = deepcopy(configs[index])
                if data_root is not None:
                    config["data"]["root"] = data_root
                if device is not None:
                    config["runtime"]["device"] = device
                record = {"status": "running", "comparison": group["comparison"],
                          "config_hash": plan["runs"][index]["config_hash"], "started_unix": clock()}
                state["records"][str(index)] = record
                state.update(status="running", updated_unix=clock())
                _write_json(state_path, state)
                print(f"Priority {group['priority']} | {group['comparison']} | seed {config['seed']} | "
                      f"{' -> '.join(config['domains'])}", flush=True)
                if runner is None:
                    from .engine import run_experiment
                    selected_runner = run_experiment
                else:
                    selected_runner = runner
                try:
                    result_dir = Path(selected_runner(config, output_root=output_root, resume=True)).resolve()
                    if not result_dir.is_relative_to(output_root) or not (result_dir / "result.json").is_file():
                        raise ValueError("Runner did not produce a completed result under output_root")
                    result = json.loads((result_dir / "result.json").read_text())
                    if result.get("config_hash") != record["config_hash"] or result.get("smoke"):
                        raise ValueError("Runner result must match the planned full experiment")
                except BaseException as error:
                    record.update(status="failed", error_type=type(error).__name__, updated_unix=clock())
                    state.update(status="failed", stop_reason="run_failed", updated_unix=clock())
                    _write_json(state_path, state)
                    raise
                record.update(status="complete", result_path=str(result_dir.relative_to(output_root)),
                              finished_unix=clock(), elapsed_seconds=clock() - record["started_unix"])
                _write_json(state_path, state)
        return stop("all_priorities_complete")


def campaign_status(plan_path: Path, state_path: Path | None = None) -> dict:
    """Count only identity-verified result files, without claiming fresh data QA."""
    plan, _ = load_campaign(plan_path)
    path = state_path or plan_path.parent / "campaign_state.json"
    state = json.loads(path.read_text()) if path.exists() else {"records": {}, "status": "not_started"}
    verified, missing = set(), set()
    if path.exists():
        if state.get("contract", {}).get("plan_hash") != canonical_hash(plan):
            raise ValueError("Status state belongs to another campaign plan")
        root = Path(state["contract"]["output_root"]).resolve()
        for index_text, record in state["records"].items():
            index = int(index_text)
            if index < 0 or index >= plan["count"] or record.get("config_hash") != plan["runs"][index]["config_hash"]:
                raise ValueError("Status record config identity differs")
            if record.get("status") != "complete":
                continue
            result_path = (root / record["result_path"] / "result.json").resolve()
            if not result_path.is_relative_to(root):
                raise ValueError("Status result escapes output root")
            if not result_path.is_file():
                missing.add(index)
                continue
            result = json.loads(result_path.read_text())
            if result.get("config_hash") != record["config_hash"] or result.get("smoke"):
                raise ValueError("Status result is not the planned full experiment")
            verified.add(index)
    return {"recorded_status": state["status"], "stop_reason": state.get("stop_reason"),
        "deadline_unix": state.get("deadline_unix"),
        "verification": "Plan/state/config identities and completed result presence checked; current data hashes and process liveness not rechecked.",
        "comparisons": [
            {"comparison": g["comparison"], "priority": g["priority"], "total": len(g["indices"]),
             "complete": sum(i in verified for i in g["indices"]),
             "missing_results": sum(i in missing for i in g["indices"])} for g in plan["comparisons"]]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("plan")
    create.add_argument("--spec", type=Path, default=Path("configs/campaigns/speech_priority.json"))
    create.add_argument("--output", type=Path, default=Path("runs/plans/speech_priority"))
    run = commands.add_parser("run")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--through-priority", type=int, required=True, choices=range(7))
    run.add_argument("--timings", type=Path, required=True)
    run.add_argument("--output-root", type=Path, default=Path("runs"))
    run.add_argument("--data-root")
    run.add_argument("--device")
    run.add_argument("--hours", type=float, default=48)
    run.add_argument("--reserve-hours", type=float, default=4)
    run.add_argument("--session-deadline-unix", type=float,
                     help="Shared absolute deadline for all stages; generated with staged start-session")
    run.add_argument("--min-free-gb", type=float, default=20,
                     help="Minimum free GiB before starting each job; not a per-job storage guarantee")
    run.add_argument("--state", type=Path)
    inspect = commands.add_parser("status")
    inspect.add_argument("--plan", type=Path, required=True)
    inspect.add_argument("--state", type=Path)
    template = commands.add_parser("timing-template", help="Write unfilled measured-time fields; never invent estimates")
    template.add_argument("--plan", type=Path, required=True)
    template.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        result = write_campaign(json.loads(args.spec.read_text()), args.output)
        print(json.dumps({"count": result["count"], "priorities": {
            priority: sum(r["priority"] == priority for r in result["runs"]) for priority in PRIORITIES},
            "plan": str(args.output / "plan.json"), "notice": result["notice"]}, indent=2))
    elif args.command == "run":
        state = run_campaign(args.plan, through_priority=args.through_priority,
            timings=json.loads(args.timings.read_text()), output_root=args.output_root,
            data_root=args.data_root, device=args.device, hours=args.hours,
            reserve_hours=args.reserve_hours, min_free_gb=args.min_free_gb, state_path=args.state,
            session_deadline_unix=args.session_deadline_unix)
        print(json.dumps({key: state.get(key) for key in
                         ("status", "stop_reason", "next_comparison", "deadline_unix")}, indent=2))
    elif args.command == "timing-template":
        plan, _ = load_campaign(args.plan)
        _write_json(args.output, {"schema_version": 1, "measurement_provenance": "",
            "safety_factor": 1.5,
            "comparison_seconds": {g["comparison"]: None for g in plan["comparisons"]},
            "instructions": "Replace null with measured/extrapolated full-run seconds on the intended GPU, "
                "including source warmup, all training epochs, validation/local adaptation, model loading and checkpoint I/O. "
                "Record GPU, precision, measured runs and extrapolation in measurement_provenance. "
                "Delete unmeasured keys; the queue stops before them. Null is intentionally not executable."}, immutable=True)
        print(args.output)
    else:
        print(json.dumps(campaign_status(args.plan, args.state), indent=2))


if __name__ == "__main__":
    main()
