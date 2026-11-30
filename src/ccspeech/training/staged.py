"""Validation-frozen, staged speech comparisons; no training or test scoring.

Each follow-up plan embeds the selection record that generated it. Selection
creation and follow-up planning verify the original evidence files; executing
an already generated plan remains portable and needs no earlier run directory.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

from .budgets import fraction_capacity
from .config import base_config, canonical_hash, merge_config, semantic_config, validate_config
from .suites import run_name

DESIGN = "staged_replay_v1"
SEEDS = [42, 43, 44]
ORDERS = [("en", "zh"), ("zh", "en")]
METHOD_ORDER = ["er", "derpp", "smart_er"]
SCOPE_ORDER = ["head", "encoder", "decoder", "both", "full"]
CRITERION = {
    "split": "validation", "metric": "accuracy", "evaluation_unit": "participant",
    "aggregation": "equal mean of 2 orders x 3 seeds x 2 evaluation domains (12 cells)",
    "method_tie_order": METHOD_ORDER, "scope_tie_order": SCOPE_ORDER,
    "tie_note": "Fixed scope preference, not a measured parameter-count or compute ranking.",
}
REQUIRED_PLANS = {"method": {"core"}, "scope": {"core", "scopes"},
                  "pair": {"core", "scopes", "confirm"}}
PREDECESSOR = {"scopes": "method", "confirm": "scope", "budgets": "pair"}
EXPECTED_RECORDS = {"train": {"en": 321, "zh": 371}, "validation": {"en": 80, "zh": 116}}
VALIDATION_PARTICIPANTS = {"en": 12, "zh": 14}


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_spec(spec: dict) -> dict:
    return {key: deepcopy(value) for key, value in spec.items()
            if key not in {"stage", "selection"}}


def _scope(updates: dict) -> str:
    if updates["policy"] == "full":
        return "full"
    if updates["policy"] == "classifier_only":
        return "head"
    if updates["policy"] == "lora_classifier" and updates.get("scope") in {"encoder", "decoder", "both"}:
        return updates["scope"]
    raise ValueError("The staged search supports full, added-only, or encoder/decoder/both LoRA + added modules")


def _pair_key(method: str, updates: dict) -> str:
    return canonical_hash({"method": method, "updates": updates})


def _rank(candidate: dict):
    return (-candidate["score"], METHOD_ORDER.index(candidate["method"]),
            SCOPE_ORDER.index(_scope(candidate["updates"])), candidate["key"])


def _validate_embedded(selection: dict, expected_stage: str, base_spec: dict) -> None:
    """Check the complete frozen payload, not an unverified winner override."""
    if not isinstance(selection, dict):
        raise ValueError("A frozen selection artifact is required")
    content = {key: value for key, value in selection.items() if key != "content_hash"}
    if (selection.get("schema_version") != 1 or selection.get("design") != DESIGN
            or selection.get("selection_stage") != expected_stage
            or selection.get("criterion") != CRITERION
            or selection.get("base_spec_hash") != canonical_hash(base_spec)
            or selection.get("content_hash") != canonical_hash(content)):
        raise ValueError("Selection identity, criterion, stage or common protocol differs")
    plans, evidence, candidates = (selection.get(key) for key in
                                   ("plans", "validated_runs", "candidates"))
    if not isinstance(plans, list) or {p.get("stage") for p in plans} != REQUIRED_PLANS[expected_stage]:
        raise ValueError("Selection lacks required prerequisite plan evidence")
    if not isinstance(evidence, list) or not evidence or not isinstance(candidates, list) or not candidates:
        raise ValueError("Selection requires complete run and candidate evidence")
    config_hashes = [row.get("config_hash") for row in evidence]
    expected_hashes = [value for plan in plans for value in plan["config_hashes"]]
    if len(config_hashes) != len(set(config_hashes)) or set(config_hashes) != set(expected_hashes):
        raise ValueError("Selection run evidence is incomplete or duplicated")
    known = set(config_hashes)
    by_hash = {row["config_hash"]: row for row in evidence}
    if any(canonical_hash(semantic_config(row["config"])) != row["config_hash"] for row in evidence):
        raise ValueError("Frozen run configurations do not match their hashes")
    if len({candidate.get("key") for candidate in candidates}) != len(candidates):
        raise ValueError("Duplicate selection candidates")
    expected_cells = {(seed, order, domain) for seed in SEEDS for order in ORDERS for domain in ("en", "zh")}
    for candidate in candidates:
        if candidate.get("method") not in METHOD_ORDER:
            raise ValueError("Only replay methods may win the replay search")
        _scope(candidate["updates"])
        cells = candidate.get("validation_cells", [])
        observed = {(c["seed"], tuple(c["order"]), c["domain"]) for c in cells}
        if len(cells) != 12 or observed != expected_cells:
            raise ValueError("Selection candidates require all twelve validation cells")
        for cell in cells:
            score = cell.get("accuracy")
            if type(score) not in {float, int} or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Selection requires finite validation accuracy")
        hashes = candidate.get("run_config_hashes", [])
        if len(hashes) != 6 or len(set(hashes)) != 6 or not set(hashes) <= known:
            raise ValueError("Candidate lacks six verified order/seed runs")
        expected_values = []
        for identity in hashes:
            row, config = by_hash[identity], by_hash[identity]["config"]
            if config["method"] != candidate["method"] or config["updates"] != candidate["updates"]:
                raise ValueError("Candidate method/scope differs from its frozen run evidence")
            for domain in ("en", "zh"):
                expected_values.append({"seed": config["seed"], "order": config["domains"],
                                        "domain": domain, **row["validation"][domain]})
        cell_order = lambda cell: (cell["seed"], cell["order"], cell["domain"])
        if sorted(cells, key=cell_order) != sorted(expected_values, key=cell_order):
            raise ValueError("Candidate scores differ from their frozen validation evidence")
        if (candidate.get("key") != _pair_key(candidate["method"], candidate["updates"])
                or not math.isclose(candidate["score"], sum(c["accuracy"] for c in cells) / 12,
                                    rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Candidate score or method/scope identity differs")
    winner = min(candidates, key=_rank)
    expected_winner = {key: winner[key] for key in ("key", "method", "updates", "score")}
    if selection.get("winner") != expected_winner:
        raise ValueError("Selection winner does not follow its declared ranking")


def build_staged(spec: dict) -> tuple[list[dict], list[dict]]:
    """Build one fully specified stage; invoked by the shared campaign module."""
    from .campaign import DATASET_CONTRACT, TRAIN_WINDOWS

    if (spec.get("schema_version") != 1 or spec.get("design") != DESIGN
            or spec.get("phase") != "speech" or spec.get("seeds") != SEEDS):
        raise ValueError("Staged speech design requires schema 1 and seeds 42/43/44")
    stage = spec.get("stage", "core")
    if stage not in {"core", *PREDECESSOR}:
        raise ValueError("Unknown staged campaign stage")
    base = merge_config(base_config("speech"), spec.get("overrides", {}))
    if (base["model"].get("architecture") != "mcivoice_caf"
            or base["data"]["speech_dir"] != DATASET_CONTRACT["speech_dir"]):
        raise ValueError("Staged design requires MCIVoice CAF on the frozen speech_v3 data")
    if (base["protocol"].get("replay_comparison") != "matched_presentations_v1"
            or base["memory"].get("total_replay_presentations_per_update") != 4
            or base["memory"].get("replay_microbatch_size") != 2):
        raise ValueError("Staged protocol fixes four replay presentations and microbatch two")
    if base.get("runtime", {}).get("smoke") or any(base.get("runtime", {}).get(key) is not None
            for key in ("train_limit", "evaluation_limit", "max_steps_per_stage")):
        raise ValueError("Staged comparisons must use full data, not pilots")
    selection = spec.get("selection")
    if stage == "core":
        if selection is not None:
            raise ValueError("Core stage does not accept a selection")
    else:
        _validate_embedded(selection, PREDECESSOR[stage], _base_spec(spec))
    variants = []

    def add(priority, name, method, *, updates=None, fraction=.1, reference=False):
        variants.append((priority, name, method, updates or {"policy": "full"}, fraction, reference))

    if stage == "core":
        for method in ("separate", "joint"):
            add(0, f"reference_{method}", method, fraction=None, reference=True)
        for method in ("sequential", *METHOD_ORDER):
            add(1, f"core_{method}", method)
    elif stage == "scopes":
        method = selection["winner"]["method"]
        add(2, "scope_head", method, updates={"policy": "classifier_only"})
        for scope in ("encoder", "decoder", "both"):
            add(2, f"scope_{scope}", method, updates={"policy": "lora_classifier", "scope": scope})
    elif stage == "confirm":
        winner = selection["winner"]
        if _scope(winner["updates"]) != "full":
            for method in METHOD_ORDER:
                if method != winner["method"]:
                    add(3, f"confirm_{method}", method, updates=winner["updates"])
    else:
        winner = selection["winner"]
        for fraction in (.05, .15, .20):
            add(5, f"budget_{int(fraction * 100):02d}", winner["method"],
                updates=winner["updates"], fraction=fraction)
    configs, groups = [], []
    for priority, name, method, updates, fraction, reference in variants:
        start = len(configs)
        orders = [ORDERS[0]] if reference else ORDERS
        for seed in SEEDS:
            for order in orders:
                config = merge_config(base, {"method": method, "seed": seed, "domains": list(order),
                    "experiment_family": f"speech_staged/{stage}/{name}",
                    "timescales": {"head_interval": 1, "encoder_interval": 1}})
                # Clear stale adapter locations from configurable defaults.
                config["updates"] = merge_config({key: value for key, value in base["updates"].items()
                                                  if key not in {"scope", "num_layers"}}, updates)
                if config["updates"]["policy"] in {"full", "classifier_only"}:
                    config["updates"].pop("scope", None)
                config["memory"]["replay_batch_size"] = 4 if method in {"er", "smart_er"} else 2
                if reference:
                    config["memory"]["capacity"] = 0
                    for key in ("capacity_fraction", "capacity_fraction_denominator", "capacity_resolved_source_count"):
                        config["memory"].pop(key, None)
                else:
                    count = TRAIN_WINDOWS[order[0]]
                    config["memory"].update(capacity=fraction_capacity(fraction, count), capacity_fraction=fraction,
                        capacity_fraction_denominator="source_training_windows", capacity_resolved_source_count=count)
                validate_config(config)
                configs.append(config)
        groups.append({"comparison": name, "priority": priority, "indices": list(range(start, len(configs))),
                       "seeds": SEEDS, "orders": [list(order) for order in orders],
                       "reference_note": "Separate trains both languages independently; joint pools training only."
                       if reference else None})
    if len({canonical_hash(semantic_config(c)) for c in configs}) != len(configs):
        raise ValueError("Staged plan contains duplicate configurations")
    return configs, groups


def _read_result(path: Path, config: dict, plan_stage: str, comparison: str) -> dict:
    from .campaign import DATASET_CONTRACT

    if (path.parent / "test.json").exists():
        raise ValueError("Test results already exist for a selection run; selection must precede final testing")
    metadata_path = path.parent / "run.json"
    if not path.is_file() or not metadata_path.is_file():
        raise ValueError(f"Every prerequisite run must be complete: {path.parent}")
    result, metadata = json.loads(path.read_text()), json.loads(metadata_path.read_text())
    identity = canonical_hash(semantic_config(config))
    for value in (result, metadata):
        if (value.get("schema_version") != 1 or value.get("config_hash") != identity
                or semantic_config(value.get("config", {})) != semantic_config(config)
                or value.get("data_fingerprint") != DATASET_CONTRACT["manifest_sha256"]
                or value.get("config", {}).get("runtime", {}).get("smoke")):
            raise ValueError("Selection result configuration, schema or pinned data fingerprint differs")
    if result.get("smoke") is not False:
        raise ValueError("Selection rejects smoke or unverifiable result status")
    model = metadata.get("model", {})
    if (model.get("architecture") != "mcivoice_caf" or model.get("pretrained") is not True
            or model.get("name") != config["model"]["name"] or model.get("num_classes") != 2
            or model.get("requested_revision") != config["model"].get("revision")):
        raise ValueError("Selection requires matching pretrained MCIVoice model metadata")
    if model.get("resolved_revision") not in {None, config["model"].get("revision")}:
        raise ValueError("Selection model resolved to a different checkpoint revision")
    if metadata.get("records") != EXPECTED_RECORDS:
        raise ValueError("Selection requires complete pinned training and validation window counts")
    final = result.get("validation", {}).get("final", {})
    reports = final.get("domains", {})
    if set(reports) != {"en", "zh"}:
        raise ValueError("Selection requires validation reports for both domains")
    metrics = {}
    for domain, report in reports.items():
        metric = report.get("metrics", {})
        score, count = metric.get("accuracy"), metric.get("n")
        if (metric.get("evaluation_unit") != "participant" or type(count) is not int
                or count != VALIDATION_PARTICIPANTS[domain]
                or type(score) not in {float, int} or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("Selection requires finite participant-level validation accuracy")
        metrics[domain] = {"accuracy": score, "n": count}
    if (type(final.get("selection_score")) not in {float, int}
            or not math.isclose(final["selection_score"], sum(v["accuracy"] for v in metrics.values()) / 2,
                                abs_tol=1e-12, rel_tol=0)):
        raise ValueError("Validation selection score differs from its domain means")
    return {"plan_stage": plan_stage, "comparison": comparison, "config": config, "config_hash": identity,
            "result_path": str(path.resolve()), "result_sha256": _hash_file(path),
            "metadata_path": str(metadata_path.resolve()), "metadata_sha256": _hash_file(metadata_path),
            "validation": metrics}


def select_artifact(plan_paths: list[Path], runs_root: Path, stage: str) -> dict:
    """Select only from complete prescribed plans, using validation aggregates."""
    from .campaign import load_campaign

    if stage not in REQUIRED_PLANS:
        raise ValueError("Selection stage must be method, scope or pair")
    root = runs_root.resolve()
    plans, evidence, plan_by_stage = [], [], {}
    common = None
    for path in plan_paths:
        path = path.resolve()
        plan, configs = load_campaign(path)
        spec = plan["spec"]
        current_stage = spec.get("stage", "core")
        if spec.get("design") != DESIGN or current_stage in plan_by_stage:
            raise ValueError("Selection requires distinct staged-design plans")
        base = _base_spec(spec)
        if common is None:
            common = base
        elif common != base:
            raise ValueError("Selection plans do not share the same common protocol")
        plan_by_stage[current_stage] = plan
        plans.append({"stage": current_stage, "path": str(path), "sha256": _hash_file(path),
                      "config_hashes": [entry["config_hash"] for entry in plan["runs"]]})
        for entry, config in zip(plan["runs"], configs):
            path_to_result = (root / run_name(config) / "result.json").resolve()
            if not path_to_result.is_relative_to(root):
                raise ValueError("Unsafe selection result path")
            evidence.append(_read_result(path_to_result, config, current_stage, entry["comparison"]))
    if set(plan_by_stage) != REQUIRED_PLANS[stage]:
        raise ValueError(f"Selection {stage} requires exactly the plans {sorted(REQUIRED_PLANS[stage])}")
    plans.sort(key=lambda item: item["stage"])
    # The next stage must descend from these exact prerequisite result files.
    if stage in {"scope", "pair"}:
        scope_parent = plan_by_stage["scopes"]["spec"]["selection"]
        expected_method = select_artifact([Path(p["path"]) for p in plans if p["stage"] == "core"], root, "method")
        if scope_parent != expected_method:
            raise ValueError("Scope plan was selected from different core evidence")
    if stage == "pair":
        confirm_parent = plan_by_stage["confirm"]["spec"]["selection"]
        expected_scope = select_artifact([Path(p["path"]) for p in plans if p["stage"] in {"core", "scopes"}], root, "scope")
        if confirm_parent != expected_scope:
            raise ValueError("Confirmation plan was selected from different scope evidence")
    populations = {domain: {row["validation"][domain]["n"] for row in evidence} for domain in ("en", "zh")}
    if any(len(values) != 1 for values in populations.values()):
        raise ValueError("Validation participant populations differ across candidates")
    chosen_method = plan_by_stage.get("scopes", {}).get("spec", {}).get("selection", {}).get("winner", {}).get("method")
    grouped = {}
    for row in evidence:
        config = row["config"]
        if config["method"] not in METHOD_ORDER:
            continue
        if stage == "scope" and config["method"] != chosen_method:
            continue
        key = _pair_key(config["method"], config["updates"])
        item = grouped.setdefault(key, {"key": key, "method": config["method"], "updates": config["updates"],
                                       "validation_cells": [], "run_config_hashes": []})
        item["run_config_hashes"].append(row["config_hash"])
        for domain in ("en", "zh"):
            item["validation_cells"].append({"seed": config["seed"], "order": config["domains"],
                                            "domain": domain, **row["validation"][domain]})
    candidates = sorted(grouped.values(), key=lambda item: item["key"])
    for item in candidates:
        item["validation_cells"].sort(key=lambda cell: (cell["seed"], cell["order"], cell["domain"]))
        item["run_config_hashes"].sort()
        item["score"] = sum(cell["accuracy"] for cell in item["validation_cells"]) / len(item["validation_cells"])
    winner = min(candidates, key=_rank)
    artifact = {"schema_version": 1, "design": DESIGN, "selection_stage": stage, "criterion": CRITERION,
                "base_spec_hash": canonical_hash(common), "runs_root": str(root), "plans": plans,
                "validated_runs": sorted(evidence, key=lambda row: row["config_hash"]), "candidates": candidates,
                "winner": {key: winner[key] for key in ("key", "method", "updates", "score")},
                "claim": "Best observed validation combination in this staged search; not a global optimum.",
                "test_labels_read": False}
    artifact["content_hash"] = canonical_hash(artifact)
    _validate_embedded(artifact, stage, common)
    return artifact


def write_selection(plan_paths: list[Path], runs_root: Path, stage: str, output: Path) -> dict:
    from .campaign import _write_json
    artifact = select_artifact(plan_paths, runs_root, stage)
    _write_json(output, artifact, immutable=True)
    return artifact


def write_staged_plan(spec: dict, stage: str, output: Path, selection_path: Path | None = None) -> dict:
    from .campaign import write_campaign
    prepared = deepcopy(spec)
    if "selection" in prepared or "stage" in prepared:
        raise ValueError("Use the base staged spec and explicit CLI stage/selection arguments")
    prepared["stage"] = stage
    if stage == "core":
        if selection_path is not None:
            raise ValueError("Core planning does not accept a selection")
    else:
        if stage not in PREDECESSOR or selection_path is None:
            raise ValueError("Follow-up planning requires its frozen predecessor selection")
        frozen = json.loads(selection_path.read_text())
        _validate_embedded(frozen, PREDECESSOR[stage], _base_spec(prepared))
        # Re-read aggregate validation evidence and hash every source artifact.
        # No test report content is ever opened by selection or planning.
        verified = select_artifact([Path(p["path"]) for p in frozen["plans"]],
                                   Path(frozen["runs_root"]), frozen["selection_stage"])
        if frozen != verified:
            raise ValueError("Frozen selection evidence changed; do not silently replace the winner")
        prepared["selection"] = frozen
    return write_campaign(prepared, output)


def start_session(output: Path, hours: float = 48, *, clock=time.time) -> dict:
    """Freeze one overall deadline before setup/pilots; repeating never resets it."""
    from .campaign import _write_json
    if type(hours) not in {int, float} or not math.isfinite(hours) or hours <= 0:
        raise ValueError("Session hours must be positive and finite")
    if output.exists():
        value = json.loads(output.read_text())
        if (value.get("schema_version") != 1 or value.get("design") != DESIGN or value.get("hours") != hours
                or type(value.get("started_unix")) not in {int, float}
                or not math.isfinite(value["started_unix"])
                or value.get("deadline_unix") != value["started_unix"] + hours * 3600):
            raise ValueError("Existing session budget differs or is corrupted")
        return value
    started = clock()
    value = {"schema_version": 1, "design": DESIGN, "hours": hours,
             "started_unix": started, "deadline_unix": started + hours * 3600}
    _write_json(output, value, immutable=True)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    session = commands.add_parser("start-session")
    session.add_argument("--hours", type=float, default=48)
    session.add_argument("--output", type=Path, required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--spec", type=Path, required=True)
    plan.add_argument("--stage", choices=["core", "scopes", "confirm", "budgets"], required=True)
    plan.add_argument("--selection", type=Path)
    plan.add_argument("--output", type=Path, required=True)
    select = commands.add_parser("select")
    select.add_argument("--plans", type=Path, nargs="+", required=True)
    select.add_argument("--runs-root", type=Path, required=True)
    select.add_argument("--stage", choices=["method", "scope", "pair"], required=True)
    select.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "start-session":
        print(json.dumps(start_session(args.output, args.hours), indent=2))
    elif args.command == "plan":
        result = write_staged_plan(json.loads(args.spec.read_text()), args.stage, args.output, args.selection)
        print(json.dumps({"stage": args.stage, "configurations": result["count"],
                          "comparisons": len(result["comparisons"]), "training_started": False}, indent=2))
    else:
        result = write_selection(args.plans, args.runs_root, args.stage, args.output)
        print(json.dumps({"selection_stage": args.stage, "winner": result["winner"],
                          "validated_runs": len(result["validated_runs"]), "test_labels_read": False}, indent=2))


if __name__ == "__main__":
    main()
