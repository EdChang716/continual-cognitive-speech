"""Compare speech adaptation with matched, independently trained target models.

This report reads completed aggregate reports only. ``target_transfer_gain`` is
adapted target score minus target-only score; it is deliberately NOT named FWT.
It does not measure pre-source forward transfer or sample/compute efficiency.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import statistics

from ccspeech.training.config import canonical_hash, semantic_config
from .summarize import report_model_metadata

METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "auroc")
NOTE = (
    "target_transfer_gain = adapted target score - independently trained target-only score. "
    "This is not standardized FWT and does not establish faster learning. Sequential "
    "checkpoints use mean validation accuracy across domains; target-only checkpoints "
    "use their own-domain validation accuracy. The gain can reflect this selection "
    "difference as well as source training and the adaptation method."
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(row.keys() for row in rows))) if rows else ["status"]
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fingerprint(value, name: str) -> dict:
    if not isinstance(value, dict) or not value or any(
        not isinstance(k, str) or not isinstance(v, str) or not v for k, v in value.items()
    ):
        raise ValueError(f"Missing or invalid {name}; cannot establish a comparable population")
    return value


def _compatibility(result: dict, report: dict, split: str) -> dict:
    config = semantic_config(result["config"])
    # These are intentionally NOT matched: algorithm, replay/local inference,
    # adaptation modules and update timescales. They are the experimental factors.
    # Everything governing common initialization, data, optimization budgets and
    # evaluation is matched exactly (including source and target epoch counts).
    common = {key: deepcopy(config[key]) for key in (
        "schema_version", "phase", "seed", "model", "data", "training",
        "evaluation", "runtime", "protocol",
    )}
    common["domains"] = sorted(config["domains"])
    common["data_fingerprint"] = _fingerprint(result.get("data_fingerprint"), "data_fingerprint")
    if split == "test":
        common["test_data_fingerprint"] = _fingerprint(
            report.get("test_data_fingerprint"), "test_data_fingerprint")
    return common


def _number(value):
    return float(value) if type(value) in (float, int) and math.isfinite(value) else None


def _metrics(report: dict, stage: str, domain: str) -> dict:
    return report.get(stage, {}).get("domains", {}).get(domain, {}).get("metrics", {})


def _count(metrics: dict):
    count = metrics.get("n")
    return count if type(count) is int and count > 0 else None


def _choose_baseline(candidates: list[dict]) -> tuple[dict | None, str]:
    # Legacy suites ran separate references in both orders. Prefer the declared
    # canonical en->zh copy, never whichever copy happens to score better.
    canonical = [item for item in candidates if item["config"]["domains"] == ["en", "zh"]]
    candidates = canonical or candidates
    if not candidates:
        return None, "missing_compatible_target_only"
    if len(candidates) != 1:
        return None, "ambiguous_target_only"
    return candidates[0], "matched"


def transfer_report(root: Path, output: Path, split: str = "validation", *,
                    expected_seeds=(42, 43, 44)) -> dict:
    """Write per-run gains and explicitly incomplete repeated-seed summaries.

    Missing fingerprints, reference reports or matched populations never produce
    a numeric transfer gain. Smoke runs are excluded, as are text experiments.
    """
    if split not in {"validation", "test"}:
        raise ValueError("split must be validation or test")
    if not expected_seeds or any(type(seed) is not int for seed in expected_seeds) or len(set(expected_seeds)) != len(expected_seeds):
        raise ValueError("Expected seeds must be distinct integers")
    expected = set(expected_seeds)
    experiments, baselines = [], defaultdict(list)
    exclusions = {"text_or_other_phase": 0, "smoke": 0, "missing_test_report": 0,
                  "joint_reference": 0, "unverifiable_target_only": 0}
    for path in sorted(root.rglob("result.json")):
        result = json.loads(path.read_text())
        config = result["config"]
        if config.get("phase") != "speech":
            exclusions["text_or_other_phase"] += 1
            continue
        if result.get("smoke") or config.get("runtime", {}).get("smoke"):
            exclusions["smoke"] += 1
            continue
        if config["method"] == "joint":
            exclusions["joint_reference"] += 1
            continue
        if split == "test" and not (path.parent / "test.json").is_file():
            exclusions["missing_test_report"] += 1
            continue
        report = json.loads((path.parent / "test.json").read_text()) if split == "test" else result["validation"]
        item = {"path": path.parent, "result": result, "config": config, "report": report}
        try:
            item["compatibility"] = _compatibility(result, report, split)
            item["match_key"] = canonical_hash(item["compatibility"])
        except (ValueError, KeyError) as error:
            item["compatibility_error"] = str(error)
        if config["method"] == "separate":
            if "match_key" in item:
                baselines[item["match_key"]].append(item)
            else:
                exclusions["unverifiable_target_only"] += 1
        else:
            experiments.append(item)

    rows, grouped = [], defaultdict(list)
    for item in experiments:
        config, result, report = item["config"], item["result"], item["report"]
        source, target = config["domains"]
        settings = semantic_config(config)
        settings.pop("seed")
        identity = {"config": settings, "data_fingerprint": result.get("data_fingerprint"),
                    "test_data_fingerprint": report.get("test_data_fingerprint") if split == "test" else None}
        row = {"run": str(item["path"]), "group": canonical_hash(identity)[:16],
               **report_model_metadata(config),
               "split": split, "method": config["method"], "seed": config["seed"],
               "order": f"{source}->{target}", "source": source, "target": target,
               "updates": config["updates"]["policy"], "placement": config["updates"].get("placement", "all"),
               "memory_capacity": config["memory"]["capacity"],
               "memory_capacity_fraction": config["memory"].get("capacity_fraction"),
               "head_interval": config["timescales"]["head_interval"],
               "encoder_interval": config["timescales"]["encoder_interval"],
               "target_only_run": None, "target_only_n": None,
               "reason": "", "definition": NOTE}
        if "match_key" not in item:
            baseline, row["status"] = None, "unverifiable_protocol"
            row["reason"] = item["compatibility_error"]
        else:
            baseline, row["status"] = _choose_baseline(baselines[item["match_key"]])
            if row["status"] != "matched":
                row["reason"] = "No unique target-only reference with matching common protocol and data fingerprints."
        before_source, after_source = _metrics(report, "source", source), _metrics(report, "final", source)
        before_target, after_target = _metrics(report, "source", target), _metrics(report, "final", target)
        row["source_n"], row["target_n"] = _count(after_source), _count(after_target)
        same_source = _count(before_source) is not None and _count(before_source) == _count(after_source)
        for metric in METRICS:
            old, new = _number(before_source.get(metric)), _number(after_source.get(metric))
            row[f"source_before_{metric}"], row[f"source_after_{metric}"] = old, new
            row[f"preadaptation_target_{metric}"] = _number(before_target.get(metric))
            row[f"adapted_target_{metric}"] = _number(after_target.get(metric))
            row[f"target_only_{metric}"] = row[f"target_transfer_gain_{metric}"] = None
            row[f"source_change_{metric}"] = new - old if same_source and old is not None and new is not None else None
        row["source_population_matches"] = same_source
        change = row["source_change_accuracy"]
        row["forgetting_accuracy"] = -change if change is not None else None
        if baseline is not None:
            row["target_only_run"] = str(baseline["path"])
            reference = _metrics(baseline["report"], "final", target)
            row["target_only_n"] = _count(reference)
            if _count(reference) is None or _count(reference) != _count(after_target):
                row["status"] = "target_population_mismatch"
                row["reason"] = "Target-only and adapted reports have missing or different scoring-unit counts."
            elif _number(reference.get("accuracy")) is None or _number(after_target.get("accuracy")) is None:
                row["status"] = "missing_target_accuracy"
                row["reason"] = "The reference or adapted target report lacks finite accuracy."
            for metric in METRICS:
                score, adapted = _number(reference.get(metric)), row[f"adapted_target_{metric}"]
                row[f"target_only_{metric}"] = score
                row[f"target_transfer_gain_{metric}"] = (
                    adapted - score if row["status"] == "matched" and score is not None and adapted is not None else None)
        rows.append(row)
        grouped[row["group"]].append(row)

    summaries = []
    metadata = ("split", "method", "order", "source", "target", "architecture", "adapter_scope", "updates", "placement",
                "memory_capacity", "memory_capacity_fraction", "head_interval", "encoder_interval")
    for group, values in grouped.items():
        observed = {row["seed"] for row in values}
        if len(observed) != len(values):
            raise ValueError("Duplicate seeds in one transfer configuration; remove copied result directories")
        matched = {row["seed"] for row in values if row["status"] == "matched"}
        summary = {"group": group, **{key: values[0][key] for key in metadata},
                   "expected_seed_ids": ",".join(map(str, sorted(expected))),
                   "observed_seed_ids": ",".join(map(str, sorted(observed))),
                   "missing_seed_ids": ",".join(map(str, sorted(expected - observed))),
                   "unexpected_seed_ids": ",".join(map(str, sorted(observed - expected))),
                   "matched_seed_ids": ",".join(map(str, sorted(matched))),
                   "observed_seeds": len(observed), "matched_seeds": len(matched),
                   "complete_seed_set": observed == expected,
                   "complete_matched_seed_set": observed == expected == matched,
                   "definition": NOTE}
        numeric_keys = sorted({key for row in values for key in row if key.startswith((
            "source_before_", "source_after_", "source_change_", "preadaptation_target_",
            "adapted_target_", "target_only_", "target_transfer_gain_", "forgetting_")) and not key.endswith(("_run", "_n"))})
        for key in numeric_keys:
            numbers = [_number(row.get(key)) for row in values]
            numbers = [number for number in numbers if number is not None]
            summary[f"{key}_valid_seeds"] = len(numbers)
            summary[f"{key}_mean"] = statistics.mean(numbers) if numbers else None
            summary[f"{key}_std"] = statistics.stdev(numbers) if len(numbers) > 1 else None
        summaries.append(summary)
    _write_csv(output, rows)
    seed_path = output.with_name(output.stem + "_seeds.csv")
    _write_csv(seed_path, summaries)
    result = {"schema_version": 1, "split": split, "runs": len(rows), "groups": len(summaries),
              "matched_runs": sum(row["status"] == "matched" for row in rows),
              "complete_three_seed_groups": sum(row["complete_matched_seed_set"] for row in summaries)
              if len(expected) == 3 else None,
              "expected_seeds": sorted(expected), "excluded": exclusions,
              "per_run": str(output), "seed_summary": str(seed_path), "definition": NOTE,
              "baseline_matching": "Exact common model/data/fingerprints/training/evaluation/runtime/protocol/seed; "
              "domain-order-independent separate references, canonical en->zh preferred. "
              "Replay, method, adaptation modules, update intervals and local inference are experimental factors.",
              "uncertainty_note": "Seed SD is not a paired participant confidence interval."}
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("runs/transfer_validation.csv"))
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    print(json.dumps(transfer_report(args.runs_root, args.output, args.split,
                                   expected_seeds=args.expected_seeds), indent=2))


if __name__ == "__main__":
    main()
