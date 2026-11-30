"""Generate cost pilots and extrapolate measured GPU times for a speech campaign.

Planning/estimation use the standard library only and never launch training.
Estimates are conservative planning heuristics, not runtime guarantees. Missing
measurements stay missing so the campaign queue stops before unmeasured work.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

from .campaign import TRAIN_WINDOWS, _write_json, load_campaign, validate_timings
from .config import canonical_hash, semantic_config, validate_config
from .suites import run_name

VALIDATION_WINDOWS = {"en": 80, "zh": 116}
DATA_FINGERPRINT = {
    "processed/speech_v3/train.csv": "4372c6e1169e6b75bbc366f69cb77fab717f241a5020fb55e09de78508ce313d",
    "processed/speech_v3/validation.csv": "3955c05a997133ef16201297cedb6da5b9bad1624b602017f1aa50e79518f83f",
}
PILOT_STEPS = 20


def _pilot_configs(plan: dict, configs: list[dict], comparisons: list[str] | None):
    names = [group["comparison"] for group in plan["comparisons"]]
    selected = names if comparisons is None else comparisons
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(names):
        raise ValueError("Select distinct comparison names from the campaign")
    pilots, entries = [], []
    for group in plan["comparisons"]:
        if group["comparison"] not in selected:
            continue
        candidates = [i for i in group["indices"]
                      if configs[i]["seed"] == 42 and configs[i]["domains"] == ["en", "zh"]]
        if len(candidates) != 1:
            raise ValueError("Cost pilots require an English-to-Mandarin seed42 campaign entry")
        config = deepcopy(configs[candidates[0]])
        config["runtime"].update(smoke=True, max_steps_per_stage=PILOT_STEPS, evaluation_limit=1)
        config["runtime"].pop("train_limit", None)
        config["training"].update(source_epochs=1, target_epochs=1)
        config["evaluation"]["bootstrap_samples"] = 20
        config["experiment_family"] = "speech_pilot/" + group["comparison"]
        validate_config(config)
        index = len(pilots)
        entries.append({"index": index, "comparison": group["comparison"], "priority": group["priority"],
                        "config": f"{index:02d}_{group['comparison']}.json", "run": run_name(config),
                        "config_hash": canonical_hash(semantic_config(config)),
                        "full_config_hashes": [plan["runs"][i]["config_hash"] for i in group["indices"]]})
        pilots.append(config)
    manifest = {"schema_version": 1, "pilot_plan_version": 1, "campaign_plan_hash": canonical_hash(plan),
                "count": len(entries), "comparisons": [e["comparison"] for e in entries], "runs": entries,
                "notice": "Smoke/cost pilots only. Full training stream retained; 20 steps per stage; "
                          "one validation participant per language, all that participant's windows. "
                          "No final-test scoring or research conclusions. No jobs launched by planning."}
    return manifest, pilots


def write_pilots(campaign_path: Path, output: Path, comparisons: list[str] | None = None) -> dict:
    plan, configs = load_campaign(campaign_path)
    manifest, pilots = _pilot_configs(plan, configs, comparisons)
    destination = output / "plan.json"
    if destination.exists() and json.loads(destination.read_text()) != manifest:
        raise FileExistsError("Pilot plan already differs; use a new directory")
    for entry, config in zip(manifest["runs"], pilots):
        _write_json(output / entry["config"], config, immutable=True)
    _write_json(destination, manifest, immutable=True)
    return manifest


def load_pilots(campaign_path: Path, pilot_path: Path):
    campaign, configs = load_campaign(campaign_path)
    stored = json.loads(pilot_path.read_text())
    expected, pilots = _pilot_configs(campaign, configs, stored.get("comparisons"))
    if stored != expected:
        raise ValueError("Pilot manifest differs from the campaign-generated plan")
    for entry, expected_config in zip(stored["runs"], pilots):
        actual = json.loads((pilot_path.parent / entry["config"]).read_text())
        if actual != expected_config:
            raise ValueError("Pilot config changed; regenerate from the intended campaign")
    return campaign, configs, stored, pilots


def _positive(value, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Measured {field} must be positive and finite")
    return float(value)


def _stage_cost(stats: dict, pilot_records: int, full_records: int, epochs: int, batch: int):
    expected_batches = min(PILOT_STEPS, math.ceil(pilot_records / batch))
    measured = stats.get("current_batches")
    if type(measured) is not int or measured != expected_batches:
        raise ValueError("Pilot stage must complete its planned positive batch count")
    expected_presentations = min(pilot_records, expected_batches * batch)
    if stats.get("current_presentations") != expected_presentations:
        raise ValueError("Pilot stage presentation count differs from the full-stream smoke plan")
    elapsed = _positive(stats.get("elapsed_seconds"), "stage elapsed_seconds")
    full_batches = math.ceil(full_records / batch) * epochs
    return elapsed / measured * full_batches


def _evaluation_cost(report: dict, observed_windows: dict[str, int], domains: set[str]):
    if set(report.get("domains", {})) != domains:
        raise ValueError("Pilot evaluation must contain every required domain")
    scaled = 0.
    measured = 0.
    rates = {}
    for domain, item in report["domains"].items():
        cost = item.get("cost", {})
        queries = cost.get("queries")
        if type(queries) is not int or queries != observed_windows[domain]:
            raise ValueError("Pilot evaluation query counts differ from run metadata")
        seconds = _positive(cost.get("evaluation_wall_seconds"), "evaluation_wall_seconds")
        rates[domain] = seconds / queries
        scaled += rates[domain] * VALIDATION_WINDOWS[domain]
        measured += seconds
    return scaled, measured, rates


def _check_result(result: dict, metadata: dict, expected: dict):
    identity = canonical_hash(semantic_config(expected))
    for value in (result, metadata):
        if value.get("config_hash") != identity or semantic_config(value.get("config", {})) != semantic_config(expected):
            raise ValueError("Pilot result configuration does not match the generated cost pilot")
        if value.get("data_fingerprint") != DATA_FINGERPRINT:
            raise ValueError("Pilot result must use the pinned speech_v3 training/validation manifests")
        if not str(value["config"].get("runtime", {}).get("device", "")).startswith("cuda"):
            raise ValueError("Campaign GPU timing estimates require CUDA pilot execution")
        observed_runtime = {k: v for k, v in value["config"].get("runtime", {}).items() if k != "device"}
        planned_runtime = {k: v for k, v in expected["runtime"].items() if k != "device"}
        if observed_runtime != planned_runtime:
            raise ValueError("Pilot runtime settings differ from the generated measurement plan")
    if result.get("smoke") is not True:
        raise ValueError("Expected a completed smoke pilot result")
    model = metadata.get("model", {})
    if (model.get("name") != expected["model"]["name"] or model.get("modality") != "audio"
            or model.get("num_classes") != 2 or model.get("pretrained") is not True
            or model.get("architecture", "encoder_classifier") != expected["model"].get("architecture", "encoder_classifier")
            or model.get("requested_revision") != expected["model"].get("revision")):
        raise ValueError("Pilot model metadata differs from the pinned pretrained speech model")
    if model.get("resolved_revision") not in (None, expected["model"].get("revision")):
        raise ValueError("Pilot loaded a different resolved model revision")
    records = metadata.get("records", {})
    if records.get("train") != TRAIN_WINDOWS:
        raise ValueError("Cost pilots must retain the complete training stream")
    observed = records.get("validation", {})
    if set(observed) != set(VALIDATION_WINDOWS) or any(
        type(observed[d]) is not int or not 0 < observed[d] <= VALIDATION_WINDOWS[d] for d in VALIDATION_WINDOWS
    ):
        raise ValueError("Pilot validation window counts must be positive and within the v3 contract")
    environment = metadata.get("environment", {})
    if environment.get("cuda_available") is not True or not str(environment.get("gpu", "")).strip():
        raise ValueError("Pilot metadata lacks measured CUDA hardware identity")
    if not environment.get("cuda_runtime") or not environment.get("versions", {}).get("torch"):
        raise ValueError("Pilot metadata lacks CUDA/software version evidence")
    return observed, {key: environment.get(key) for key in ("gpu", "cuda_runtime", "versions")}


def _estimate(result: dict, metadata: dict, pilot: dict, full: dict):
    observed, hardware = _check_result(result, metadata, pilot)
    batch = full["training"]["batch_size"]
    epochs = full["training"]["target_epochs"]
    wall = _positive(result.get("wall_seconds"), "run wall_seconds")
    validation = result.get("validation", {})
    if full["method"] in {"joint", "separate"}:
        own_validation, measured_eval, _ = _evaluation_cost(validation.get("final", {}), observed, {"en", "zh"})
        final = own_validation
        if full["method"] == "separate":
            matrix = result.get("reference_matrix", {})
            if set(matrix) != {"en", "zh"}:
                raise ValueError("Separate-reference pilot must measure both models on both domains")
            evaluations = [_evaluation_cost(report, observed, {"en", "zh"}) for report in matrix.values()]
            final = sum(value[0] for value in evaluations)
            measured_eval = sum(value[1] for value in evaluations)
        stats = result.get("training_stats", {})
        groups = {"joint": sum(TRAIN_WINDOWS.values())} if full["method"] == "joint" else TRAIN_WINDOWS
        if set(stats) != set(groups):
            raise ValueError("Reference pilot must measure every independently trained model")
        stages = sum(_stage_cost(stats[d], count, count, epochs, batch) for d, count in groups.items())
        measured_stages = sum(_positive(s.get("elapsed_seconds"), "stage elapsed_seconds") for s in stats.values())
        components = {"training_stage_projection": stages, "additional_epoch_validation": own_validation * epochs,
                      "final_evaluation": final, "initialization_and_io_overhead": max(0., wall - measured_stages - measured_eval)}
    else:
        source_environment = result.get("source_training_environment", {})
        source_hardware = {key: source_environment.get(key) for key in ("gpu", "cuda_runtime", "versions")}
        if source_environment.get("cuda_available") is not True or source_hardware != hardware:
            raise ValueError("Source-cache timing hardware/software differs or is missing; measure warmup on the intended GPU")
        before, measured_before, before_rates = _evaluation_cost(validation.get("source", {}), observed, {"en", "zh"})
        after, measured_after, after_rates = _evaluation_cost(validation.get("final", {}), observed, {"en", "zh"})
        source_stats, target_stats = result.get("source_training_stats", {}), result.get("training_stats", {})
        # Charge the larger language stream to BOTH stages, covering either
        # order. Source warmup is charged for every run even if a cache exists.
        worst_train = max(TRAIN_WINDOWS.values())
        source_epochs = full["training"]["source_epochs"]
        source = _stage_cost(source_stats, TRAIN_WINDOWS["en"], worst_train, source_epochs, batch)
        target = _stage_cost(target_stats, TRAIN_WINDOWS["zh"], worst_train, epochs, batch)
        # Stage elapsed already includes its small pilot validation/checkpoint
        # work. Add full-size validation again deliberately rather than assume
        # that linear batch scaling covers all validation or local adaptation.
        worst_rate = max(*before_rates.values(), *after_rates.values())
        components = {"source_warmup_projection": source, "target_stage_projection": target,
                      "additional_source_validation": worst_rate * max(VALIDATION_WINDOWS.values()) * source_epochs,
                      "additional_target_validation": max(before, after) * epochs,
                      "before_and_final_evaluation": before + after,
                      "initialization_and_io_overhead": max(0., wall - target_stats["elapsed_seconds"] - measured_before - measured_after)}
    seconds = sum(components.values())
    _positive(seconds, "extrapolated run time")
    return seconds, components, hardware


def _checkpoint_evidence(result: dict) -> dict:
    """Copy measured checkpoint sizes without treating them as a disk guarantee."""
    if result["config"]["method"] in {"joint", "separate"}:
        stages = result.get("training_stats", {})
    else:
        stages = {"source": result.get("source_training_stats", {}), "target": result.get("training_stats", {})}
    output = {}
    for stage, stats in stages.items():
        sizes = {}
        for field in ("estimated_checkpoint_tensor_bytes", "checkpoint_disk_bytes"):
            values = stats.get(field)
            if isinstance(values, dict) and values and all(type(v) is int and v >= 0 for v in values.values()):
                sizes[field] = values
        if sizes:
            output[stage] = sizes
    return output


def estimate_timings(campaign_path: Path, pilot_path: Path, runs_root: Path, *, safety_factor: float = 1.5) -> dict:
    campaign, full_configs, plan, pilots = load_pilots(campaign_path, pilot_path)
    output = {"schema_version": 1, "measurement_provenance": "Conservative extrapolation from completed "
              "speech_v3 CUDA smoke pilots; source warmup charged per run, full validation scaled by windows, "
              "and stage/checkpoint overhead intentionally overcounted. This is not a runtime guarantee.",
              "safety_factor": safety_factor, "comparison_seconds": {}, "evidence": {},
              "campaign_plan_hash": canonical_hash(campaign), "pilot_plan_hash": canonical_hash(plan),
              "unmeasured_comparisons": []}
    validate_timings(output)
    hardware = None
    root = runs_root.resolve()
    for entry, expected in zip(plan["runs"], pilots):
        directory = (root / entry["run"]).resolve()
        if not directory.is_relative_to(root):
            raise ValueError("Pilot output escapes runs root")
        result_path, metadata_path = directory / "result.json", directory / "run.json"
        if not result_path.exists():
            continue
        if not metadata_path.is_file():
            raise ValueError("Completed pilot lacks run metadata")
        result, metadata = json.loads(result_path.read_text()), json.loads(metadata_path.read_text())
        group = next(g for g in campaign["comparisons"] if g["comparison"] == entry["comparison"])
        full = full_configs[group["indices"][0]]
        seconds, components, actual_hardware = _estimate(result, metadata, expected, full)
        if hardware is not None and actual_hardware != hardware:
            raise ValueError("Pilot timings come from different GPUs/software; measure on one intended environment")
        hardware = actual_hardware
        output["comparison_seconds"][entry["comparison"]] = seconds
        output["evidence"][entry["comparison"]] = {
            "result_path": str(result_path), "metadata_path": str(metadata_path),
            "pilot_config_hash": entry["config_hash"], "seed": 42, "domains": ["en", "zh"],
            "full_training_windows": TRAIN_WINDOWS, "observed_validation_windows": metadata["records"]["validation"],
            "components_seconds": components, "pilot_wall_seconds": result["wall_seconds"],
            "source_cache_savings_credited": False, "hardware": actual_hardware,
            "model": metadata["model"],
            "checkpoint_sizes": _checkpoint_evidence(result),
            "checkpoint_size_note": "Measured pilot checkpoint sizes by stage; allow extra space for full-run memory, "
                "predictions, atomic-write temporary files and multiple retained runs. Shared-source savings are not credited.",
        }
    output["unmeasured_comparisons"] = [g["comparison"] for g in campaign["comparisons"]
                                          if g["comparison"] not in output["comparison_seconds"]]
    return validate_timings(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--campaign", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--comparison", action="append", help="Repeat to select groups; omitted means all groups")
    estimate = commands.add_parser("estimate")
    estimate.add_argument("--campaign", type=Path, required=True)
    estimate.add_argument("--pilots", type=Path, required=True)
    estimate.add_argument("--runs-root", type=Path, required=True)
    estimate.add_argument("--output", type=Path, required=True)
    estimate.add_argument("--safety-factor", type=float, default=1.5)
    args = parser.parse_args()
    if args.command == "plan":
        result = write_pilots(args.campaign, args.output, args.comparison)
        print(json.dumps({"count": result["count"], "plan": str(args.output / "plan.json"), "notice": result["notice"]}, indent=2))
    else:
        result = estimate_timings(args.campaign, args.pilots, args.runs_root, safety_factor=args.safety_factor)
        _write_json(args.output, result)
        print(json.dumps({"measured_comparisons": len(result["comparison_seconds"]),
                          "unmeasured_comparisons": result["unmeasured_comparisons"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
