"""Read-only aggregate reporting for frozen, verified speech_vast_v2 runs.

Run with ``python -m ccspeech.evaluation.v2_reporting --help``. No training,
remote access, checkpoint loading, or raw locked-label access occurs here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .metrics import classification_metrics
from .seed_bootstrap import paired_seed_bootstrap
from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.v2_protocol import (ORDERS, SEEDS, core_plan, engine_config,
                                          make_plan, resolved_identity, validate_plan)

METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "auroc")


class EvidenceError(ValueError):
    """A local artifact is absent, altered, or not bound to verified evidence."""


def _json(path):
    return json.loads(Path(path).read_text())


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _immutable(value: dict) -> None:
    if value.get("content_hash") != canonical_hash({k: v for k, v in value.items() if k != "content_hash"}):
        raise EvidenceError("Frozen reporting manifest content hash differs")


class Evidence:
    """Offline verifier; trusts ledger verification receipts, never contacts Drive."""

    def __init__(self, root: Path, protocol: dict):
        self.root = Path(root).resolve()
        self.protocol = protocol
        self.ledger = _json(self.root / "ledger/ledger.json")  # Atomic writer; one consistent snapshot.
        if (self.ledger.get("campaign_id") != protocol["campaign_id"]
                or protocol.get("smoke") or protocol.get("pilot")):
            raise EvidenceError("Only the matching non-pilot research campaign is reportable")
        self._snapshots = {}
        manifest_path = self.root / "reports/reporting_manifest.json"
        self.frozen = _json(manifest_path)
        _immutable(self.frozen)
        if self.frozen.get("protocol_hash") != protocol["protocol_hash"]:
            raise EvidenceError("Frozen manifest belongs to a different resolved protocol")
        candidates = self.find_snapshots("report", "reporting_manifest")
        found = False
        for snapshot_id in candidates:
            snapshot = self.snapshot(snapshot_id)
            matches = [e for e in snapshot["files"] if e["path"] == "reports/reporting_manifest.json"
                       and e["sha256"] == _digest(manifest_path.read_bytes())]
            if matches:
                self.file(snapshot_id, "reports/reporting_manifest.json")
                found = True
                break
        if not found:
            raise EvidenceError("Frozen reporting manifest has no matching verified backup")

    def find_snapshots(self, kind, job_key):
        return sorted(sid for sid, record in self.ledger["snapshots"].items()
                      if record.get("state") == "verified" and record.get("kind") == kind
                      and record.get("job_key") == job_key)

    def snapshot(self, snapshot_id):
        if Path(snapshot_id).name != snapshot_id or snapshot_id in {".", ".."}:
            raise EvidenceError("Unsafe snapshot identifier")
        if snapshot_id in self._snapshots:
            return self._snapshots[snapshot_id]
        record = self.ledger["snapshots"].get(snapshot_id, {})
        if record.get("state") != "verified":
            raise EvidenceError(f"Snapshot is not verified: {snapshot_id}")
        manifest = record["manifest"]
        body = {k: v for k, v in manifest.items() if k not in {"snapshot_id", "content_sha256", "created_unix"}}
        raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        if (manifest.get("content_sha256") != canonical_hash(body)
                or manifest.get("snapshot_id") != snapshot_id
                or manifest.get("campaign_id") != self.protocol["campaign_id"]
                or _digest(raw) != record.get("manifest_sha256")):
            raise EvidenceError(f"Snapshot manifest binding differs: {snapshot_id}")
        receipt_path = self.root / "backups/staging" / snapshot_id / "control/VERIFIED.json"
        if not receipt_path.is_file():
            raise EvidenceError(f"Local verification receipt absent; restore it: {snapshot_id}")
        raw_receipt = receipt_path.read_bytes()
        receipt = json.loads(raw_receipt)
        if (_digest(raw_receipt) != record.get("receipt_sha256")
                or receipt.get("manifest_sha256") != record["manifest_sha256"]
                or receipt.get("snapshot_id") != snapshot_id):
            raise EvidenceError(f"Verification receipt binding differs: {snapshot_id}")
        self._snapshots[snapshot_id] = manifest
        return manifest

    def file(self, snapshot_id, relative):
        path = self.root / relative
        if (Path(relative).is_absolute() or ".." in Path(relative).parts
                or Path(relative).parts[0] not in {"jobs", "reports", "selections"}
                or path.resolve() != path.absolute()):
            raise EvidenceError("Unsafe artifact path")
        entries = [e for e in self.snapshot(snapshot_id)["files"] if e["path"] == relative]
        if len(entries) != 1 or not path.is_file():
            raise EvidenceError(f"Verified artifact absent locally; restore it: {relative}")
        raw = path.read_bytes()
        if _digest(raw) != entries[0]["sha256"] or len(raw) != entries[0]["size"]:
            raise EvidenceError(f"Artifact hash differs: {relative}")
        return raw

    def result(self, key):
        entry = self.frozen["runs"][key]
        record = self.ledger["jobs"].get(key, {})
        if (not all(record.get("status", {}).get(k) for k in ("trained", "evaluated", "backed_up"))
                or record.get("completion_snapshot") != entry["completion_snapshot"]
                or record.get("result_sha256") != entry["result_sha256"]
                or record.get("directory") != f"jobs/{key}"):
            raise EvidenceError(f"Run differs from its frozen completion entry: {key}")
        snapshot_id = entry["completion_snapshot"]
        snapshot = self.snapshot(snapshot_id)
        if snapshot["job_key"] != key or snapshot["label"] != "complete":
            raise EvidenceError(f"Completion snapshot belongs to another job: {key}")
        raw = self.file(snapshot_id, f"jobs/{key}/result.json")
        if _digest(raw) != entry["result_sha256"]:
            raise EvidenceError(f"Result differs from its frozen SHA256: {key}")
        result = json.loads(raw)
        job = result["job"]
        validate_plan(self.protocol, make_plan(self.protocol, "report", [job]))
        identity = canonical_hash(semantic_config(engine_config(self.protocol, job)))
        if (job["key"] != key or job["seed"] not in SEEDS or result.get("pilot") or result.get("smoke")
                or result.get("protocol_id") != self.protocol["protocol_id"]
                or result.get("identity") != identity or record.get("identity") != identity):
            raise EvidenceError(f"Scientific run identity differs: {key}")
        for split, expected in self.protocol["data"]["manifest_sha256"].items():
            path = f"{self.protocol['data']['speech_dir']}/{split}.csv"
            if result.get("data_fingerprint", {}).get(path) != expected:
                raise EvidenceError(f"Run data fingerprint differs: {key}")
        return result, snapshot_id

    def test_snapshot(self, key):
        candidates = []
        for sid in self.find_snapshots("final_test", key):
            snap = self.snapshot(sid)
            if (snap["metadata"].get("reporting_manifest_hash") == self.frozen["content_hash"]
                    and self.frozen["runs"][key]["completion_snapshot"] in snap["dependencies"]):
                candidates.append(sid)
        if len(candidates) > 1:
            # Repeated deterministic reports may have different snapshot IDs but
            # must contain identical file bytes. Never choose a better rerun.
            signatures = {canonical_hash(sorted((e["path"], e["sha256"]) for e in self.snapshot(s)["files"]))
                          for s in candidates}
            if len(signatures) > 1:
                raise EvidenceError(f"Conflicting final-test artifacts: {key}")
        return candidates[0] if candidates else None


def _view_names(job):
    return ["direct", "nearest_local", "random_local"] if job.get("method") == "mbpa_speech" else ["direct"]


def _meta(job, language, stage, view, quantity, metric, protocol):
    target = job["kind"] == "target"
    return {"kind": job["kind"], "training_language": job.get("language", "en+zh" if job["kind"] == "joint" else ""),
            "order": "->".join(job["order"]) if target else "", "method": job.get("method", job["kind"]),
            "scope": job.get("scope", "full"), "memory_fraction": job.get("fraction") if target else None,
            "memory_capacity": (0 if job["method"] == "sequential" else protocol["memory"]["capacity"][job["order"][0]][
                protocol["memory"]["fractions"].index(job["fraction"])]) if target else 0,
            "evaluated_language": language, "stage": stage, "view": view, "quantity": quantity, "metric": metric}


def _group_key(meta):
    # Capacity is language-dependent; keep it in the output, not the bilateral matching key.
    return tuple((k, v) for k, v in meta.items() if k != "memory_capacity")


def _reports(evidence, result, completion, split):
    job, key = result["job"], result["job"]["key"]
    target = job["kind"] == "target"
    snapshot = completion if split == "validation" else evidence.test_snapshot(key)
    if snapshot is None:
        return {}
    output = {}
    for stage in (["source", "final"] if target else ["final"]):
        for view in _view_names(job):
            if split == "test":
                prefix = f"jobs/{key}/test/{stage}_{view}"
                report = json.loads(evidence.file(snapshot, prefix + ".json"))
            else:
                name = f"{stage}_{view}" if target else "baseline_direct" if job["kind"] == "source" else "final_direct"
                prefix = f"jobs/{key}/validation/{name}"
                report = result["views"][stage][view] if target else result["baseline" if job["kind"] == "source" else "final"]
            if set(report["domains"]) != {"en", "zh"}:
                raise EvidenceError(f"Expected both evaluated languages: {key}")
            for language, domain in report["domains"].items():
                metrics = domain["metrics"]
                if metrics.get("evaluation_unit") != "participant":
                    raise EvidenceError(f"Not participant-level evidence: {key}")
                for metric in METRICS:
                    value = metrics.get(metric)
                    if value is not None and (type(value) not in {float, int} or not np.isfinite(value) or not 0 <= value <= 1):
                        raise EvidenceError(f"Invalid metric in {key}")
                output[stage, view, language] = {"metrics": metrics, "snapshot": snapshot,
                    "prediction_path": f"{prefix}/{language}_participants.csv"}
    return output


def _predictions(evidence, cell, language, split):
    raw = evidence.file(cell["snapshot"], cell["prediction_path"])
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    if (not rows or len({r["participant_id"] for r in rows}) != len(rows)
            or any(r.get("language", r.get("domain")) != language or r.get("split") != split for r in rows)):
        raise EvidenceError("Participant prediction units, language or split differ")
    rows.sort(key=lambda r: r["participant_id"])
    labels = np.asarray([int(r["label"]) for r in rows])
    probabilities = np.asarray([[float(r["p_0"]), float(r["p_1"])] for r in rows])
    scores = classification_metrics(labels, probabilities, 2)
    if scores["n"] != cell["metrics"]["n"]:
        raise EvidenceError("Prediction participant count differs from reported metrics")
    for metric in METRICS:
        a, b = scores[metric], cell["metrics"][metric]
        if (a is None) != (b is None) or (a is not None and not np.isclose(a, b, rtol=0, atol=1e-10)):
            raise EvidenceError("Prediction metrics differ from the bound report")
    return [r["participant_id"] for r in rows], labels, probabilities


def summarize(root: Path, protocol: dict, *, split="test", plans=(), n_bootstrap=0,
              confidence=.95, bootstrap_seed=42):
    if split not in {"validation", "test"} or n_bootstrap < 0 or not 0 < confidence < 1:
        raise ValueError("Invalid report configuration")
    if (protocol.get("protocol_hash") != canonical_hash(resolved_identity(protocol))
            or protocol.get("seeds") != SEEDS or protocol.get("orders") != ORDERS):
        raise EvidenceError("Resolved protocol hash or mandatory seed/order panel differs")
    evidence = Evidence(root, protocol)
    if split == "test" and not evidence.ledger.get("final_test_opened"):
        raise EvidenceError("Final-test evaluation has not been opened by the experiment runner")
    expected = {j["key"]: j for j in core_plan(protocol)["jobs"]}
    for plan in plans:
        validate_plan(protocol, plan)
        expected.update({j["key"]: j for j in plan["jobs"]})
    results, reports, missing_test = {}, {}, []
    for key in sorted(evidence.frozen["runs"]):
        result, snapshot = evidence.result(key)
        expected[key] = result["job"]
        results[key] = result
        reports[key] = _reports(evidence, result, snapshot, split)
        if not reports[key]:
            missing_test.append(key)
    groups = {}
    for key, job in expected.items():
        for language in ("en", "zh"):
            for stage in (["source", "final"] if job["kind"] == "target" else ["final"]):
                for view in _view_names(job):
                    quantities = ["score"]
                    if job["kind"] == "target" and stage == "final":
                        quantities += ["source_change", "forgetting"] if language == job["order"][0] else ["target_only_gain"]
                    for quantity in quantities:
                        cell = reports.get(key, {}).get((stage, view, language))
                        reference = None
                        if quantity in {"source_change", "forgetting"}:
                            reference = reports.get(key, {}).get(("source", view, language))
                        elif quantity == "target_only_gain":
                            reference = reports.get(f"S-{language}-s{job['seed']}", {}).get(("final", "direct", language))
                        for metric in METRICS:
                            meta = _meta(job, language, stage, view, quantity, metric, protocol)
                            group = groups.setdefault(_group_key(meta), {"meta": meta, "seeds": {}})
                            value = cell["metrics"].get(metric) if cell else None
                            if quantity != "score":
                                before = reference["metrics"].get(metric) if reference else None
                                value = None if value is None or before is None else value - before
                                if quantity == "forgetting" and value is not None:
                                    value = -value
                            group["seeds"][job["seed"]] = {"value": value, "available": cell is not None and (quantity == "score" or reference is not None),
                                "cell": cell, "reference": reference, "job_key": key}
    rows = []
    prediction_cache, bootstrap_cache = {}, {}
    for group_key, group in sorted(groups.items(), key=lambda item: str(item[0])):
        meta, seeds = group["meta"], group["seeds"]
        available = [s for s in SEEDS if seeds.get(s, {}).get("available")]
        defined = [s for s in SEEDS if seeds.get(s, {}).get("value") is not None]
        complete = available == SEEDS
        if complete:
            counts = {seeds[s][tag]["metrics"]["n"] for s in SEEDS for tag in ("cell", "reference")
                      if seeds[s][tag] is not None}
            if len(counts) != 1:
                raise EvidenceError("Participant counts differ across paired seeds/comparators")
        values = [seeds[s]["value"] for s in SEEDS] if defined == SEEDS else None
        row = dict(meta, seed_panel=SEEDS, available_seeds=available, missing_seeds=[s for s in SEEDS if s not in available],
                   seeds_complete=complete, metric_defined_for_all_seeds=defined == SEEDS,
                   seed_values={str(s): seeds.get(s, {}).get("value") for s in SEEDS},
                   mean=float(np.mean(values)) if complete and values else None,
                   sample_sd=float(np.std(values, ddof=1)) if complete and values else None,
                   uncertainty=None)
        if meta["kind"] == "target":
            opposite = dict(meta, order="->".join(reversed(meta["order"].split("->"))))
            if meta["quantity"] != "score":
                opposite["evaluated_language"] = "zh" if meta["evaluated_language"] == "en" else "en"
            peer = groups.get(_group_key(opposite))
            row["both_orders_complete"] = bool(complete and peer and all(peer["seeds"].get(s, {}).get("available") for s in SEEDS))
        else:
            row["both_orders_complete"] = None
        row["per_run_confidence_intervals"] = {str(s): seeds[s]["cell"]["metrics"].get("confidence_intervals")
                                                 for s in available} if meta["quantity"] == "score" else {}
        identities, labels, probabilities, reference_probabilities = None, None, {}, {}
        binding = []
        for s in available:
            for tag, cell in (("value", seeds[s]["cell"]), ("reference", seeds[s]["reference"])):
                if cell is None:
                    continue
                cache_key = (cell["snapshot"], cell["prediction_path"])
                if cache_key not in prediction_cache:
                    prediction_cache[cache_key] = _predictions(evidence, cell, meta["evaluated_language"], split)
                ids, y, probs = prediction_cache[cache_key]
                if identities is not None and (ids != identities or not np.array_equal(y, labels)):
                    raise EvidenceError("Participant IDs or labels differ across paired seeds/comparators")
                identities, labels = ids, y
                (probabilities if tag == "value" else reference_probabilities)[s] = probs
                binding.append((s, tag, *cache_key))
        if n_bootstrap and complete:
            cache_key = tuple(binding)
            if cache_key not in bootstrap_cache:
                bootstrap_cache[cache_key] = paired_seed_bootstrap(labels, probabilities,
                    reference_by_seed=reference_probabilities or None, n_bootstrap=n_bootstrap,
                    confidence=confidence, seed=bootstrap_seed)
            interval = dict(bootstrap_cache[cache_key]["intervals"][meta["metric"]])
            if meta["quantity"] == "forgetting":
                interval = dict(interval, estimate=-interval["estimate"] if interval["estimate"] is not None else None,
                                lower=-interval["upper"] if interval["upper"] is not None else None,
                                upper=-interval["lower"] if interval["lower"] is not None else None)
            row["uncertainty"] = {k: v for k, v in bootstrap_cache[cache_key].items() if k != "intervals"}
            row["uncertainty"]["interval"] = interval
            if meta["quantity"] == "forgetting":
                row["uncertainty"]["difference_direction"] = "reference_minus_model"
                row["uncertainty"]["estimand"] = "mean_seed_reference_minus_model"
        rows.append(row)
    return {"schema_version": 1, "split": split, "protocol_hash": protocol["protocol_hash"],
            "reporting_manifest_hash": evidence.frozen["content_hash"], "seed_panel": SEEDS, "sd_ddof": 1,
            "verification": "Offline SHA256/receipt/frozen-manifest checks; remote verification is attested by the saved ledger receipts.",
            "definitions": {"score": "Participant-level metric; mean and sample SD across the three fixed seeds.",
                "source_change": "Final minus source-stage score on source language, using the same inference view.",
                "forgetting": "Source-stage minus final score on source language; negative values mean improvement.",
                "target_only_gain": "Final target-language score minus independently trained target-language-only direct baseline, seed paired; NOT forward transfer (FWT).",
                "both_orders_complete": "Same method/scope/fraction/view/stage/quantity has all three seeds in both orders; per-order selected scopes may intentionally differ."},
            "coverage": {"expected_runs": len(expected), "frozen_runs": len(results),
                         "missing_from_frozen_manifest": sorted(set(expected) - set(results)),
                         "missing_verified_test_reports": missing_test},
            "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Private campaign root")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--plan", type=Path, action="append", default=[], help="Additional B/D/C plans to audit; repeatable")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True, help="New JSON path beneath an ignored runs/ directory")
    parser.add_argument("--bootstrap-samples", type=int, default=0, help="0 disables; 1000 enables paired participant intervals")
    parser.add_argument("--confidence", type=float, default=.95)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    csv_output = output.with_suffix(".csv")
    if "runs" not in output.parts or output.suffix != ".json" or output.exists() or csv_output.exists():
        parser.error("Choose a new .json output path under ignored runs/; existing JSON/CSV artifacts are never overwritten")
    report = summarize(args.root, _json(args.protocol), split=args.split, plans=[_json(p) for p in args.plan],
                       n_bootstrap=args.bootstrap_samples, confidence=args.confidence, bootstrap_seed=args.bootstrap_seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    flat = []
    for row in report["rows"]:
        item = {key: value for key, value in row.items() if key not in {
            "uncertainty", "per_run_confidence_intervals", "seed_values", "seed_panel", "available_seeds", "missing_seeds"}}
        item.update({f"seed_{seed}": row["seed_values"][str(seed)] for seed in SEEDS})
        item["missing_seeds"] = ";".join(map(str, row["missing_seeds"]))
        interval = (row["uncertainty"] or {}).get("interval", {})
        item.update(ci_lower=interval.get("lower"), ci_upper=interval.get("upper"),
                    ci_valid_resamples=interval.get("valid_resamples"))
        flat.append(item)
    with csv_output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps({"output": str(output), "csv": str(csv_output), "rows": len(report["rows"]), "coverage": report["coverage"]}, indent=2))


if __name__ == "__main__":
    main()
