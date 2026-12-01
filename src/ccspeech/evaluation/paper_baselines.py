"""Offline S6/J3 class-F1 comparisons from verified prediction artifacts.

All three participant aggregation rules are reported for the same checkpoints.
This module never selects checkpoints, reads raw labels, restores files, contacts
remote storage, or changes the campaign. Missing evidence is an error.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from ccspeech.backup.snapshot import safe_relative
from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.paper_baselines import PROTOCOL_ID, baseline_plan, engine_config
from ccspeech.training.v2_protocol import SEEDS, resolved_identity
from .metrics import aggregate_speech_predictions, classification_metrics

AGGREGATIONS = ("current_two_stage_mean", "legacy_one_stage_probability_mean",
                "legacy_one_stage_majority_vote")


class EvidenceError(ValueError):
    """Required local evidence is absent, altered, or internally inconsistent."""


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


class _Evidence:
    """Read one ledger generation; verify saved receipts without remote access."""

    def __init__(self, root, protocol, split, expected):
        self.root, self.protocol = Path(root).resolve(), protocol
        self.ledger = json.loads(self.read("ledger/ledger.json"))
        if self.ledger.get("campaign_id") != protocol["campaign_id"]:
            raise EvidenceError("Ledger campaign identity differs")
        self.cache, self.frozen = {}, None
        if split == "test" and self.ledger.get("final_test_opened") is not True:
            raise EvidenceError("Final-test gate has not been opened by the runner")
        manifest_path = self.root / "reports/reporting_manifest.json"
        if split == "test" or manifest_path.exists():
            raw = self.read("reports/reporting_manifest.json")
            frozen = json.loads(raw)
            body = {k: v for k, v in frozen.items() if k != "content_hash"}
            if (frozen.get("kind") != "reporting_manifest"
                    or frozen.get("content_hash") != canonical_hash(body)
                    or frozen.get("protocol_hash") != protocol["protocol_hash"]):
                raise EvidenceError("Frozen reporting manifest binding differs")
            if set(frozen.get("runs", {})) != set(expected):
                raise EvidenceError("Frozen manifest requires exactly all nine runs and three seeds")
            found = False
            for sid in self.find("report", "reporting_manifest"):
                entries = self.snapshot(sid)["files"]
                if any(e["path"] == "reports/reporting_manifest.json" and e["sha256"] == _sha(raw)
                       for e in entries):
                    self.file(sid, "reports/reporting_manifest.json")
                    found = True
            if not found:
                raise EvidenceError("Frozen reporting manifest has no verified snapshot")
            self.frozen = frozen

    def read(self, relative):
        try:
            return safe_relative(self.root, relative).read_bytes()
        except (OSError, RuntimeError) as error:
            raise EvidenceError(f"Required local artifact unavailable or unsafe: {relative}") from error

    def find(self, kind, key):
        return sorted(sid for sid, value in self.ledger["snapshots"].items()
                      if value.get("state") == "verified" and value.get("kind") == kind
                      and value.get("job_key") == key)

    def snapshot(self, sid):
        if not isinstance(sid, str) or Path(sid).name != sid or sid in {"", ".", ".."}:
            raise EvidenceError("Unsafe or absent snapshot identifier")
        if sid in self.cache:
            return self.cache[sid]
        record = self.ledger["snapshots"].get(sid, {})
        if record.get("state") != "verified":
            raise EvidenceError("Snapshot is not verified")
        manifest = record["manifest"]
        body = {k: v for k, v in manifest.items() if k not in {"snapshot_id", "content_sha256", "created_unix"}}
        raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        if (manifest.get("snapshot_id") != sid or manifest.get("content_sha256") != canonical_hash(body)
                or manifest.get("campaign_id") != self.protocol["campaign_id"]
                or _sha(raw) != record.get("manifest_sha256")
                or any(record.get(k) != manifest.get(k) for k in ("kind", "job_key", "label"))):
            raise EvidenceError("Snapshot manifest binding differs")
        receipt_raw = self.read(f"backups/staging/{sid}/control/VERIFIED.json")
        receipt = json.loads(receipt_raw)
        if (_sha(receipt_raw) != record.get("receipt_sha256") or receipt.get("snapshot_id") != sid
                or receipt.get("manifest_sha256") != record["manifest_sha256"]):
            raise EvidenceError("Snapshot verification receipt binding differs")
        self.cache[sid] = manifest
        return manifest

    def file(self, sid, relative):
        entries = [e for e in self.snapshot(sid)["files"] if e["path"] == relative]
        if len(entries) != 1:
            raise EvidenceError("Artifact missing or duplicated in verified snapshot")
        raw = self.read(relative)
        if _sha(raw) != entries[0]["sha256"] or len(raw) != entries[0]["size"]:
            raise EvidenceError(f"Artifact SHA256 or size differs: {relative}")
        return raw

    def result(self, job):
        key = job["key"]
        record = self.ledger["jobs"].get(key, {})
        if not all(record.get("status", {}).get(k) for k in ("trained", "evaluated", "backed_up")):
            raise EvidenceError("All nine runs and three seeds require verified completion")
        entry = self.frozen["runs"][key] if self.frozen else record
        if (record.get("directory") != f"jobs/{key}"
                or any(record.get(k) != entry.get(k) for k in ("completion_snapshot", "result_sha256"))):
            raise EvidenceError("Run differs from frozen completion entry")
        sid = entry.get("completion_snapshot")
        snap = self.snapshot(sid)
        if snap.get("job_key") != key or snap.get("kind") != job["kind"] or snap.get("label") != "complete":
            raise EvidenceError("Completion snapshot belongs to another run")
        raw = self.file(sid, f"jobs/{key}/result.json")
        result = json.loads(raw)
        identity = canonical_hash(semantic_config(engine_config(self.protocol, job)))
        if (_sha(raw) != entry.get("result_sha256") or result.get("job") != job
                or result.get("identity") != identity or record.get("identity") != identity
                or result.get("protocol_hash") != self.protocol["protocol_hash"]
                or result.get("protocol_id") != PROTOCOL_ID or result.get("smoke") or result.get("pilot")):
            raise EvidenceError("Run result hash or paper-recipe identity differs")
        for split, expected in self.protocol["data"]["manifest_sha256"].items():
            path = f"{self.protocol['data']['speech_dir']}/{split}.csv"
            if result.get("data_fingerprint", {}).get(path) != expected:
                raise EvidenceError("Run data fingerprint differs")
        return result, sid

    def test_snapshot(self, key, completion):
        candidates = []
        for sid in self.find("final_test", key):
            snap = self.snapshot(sid)
            if (snap.get("label") == "test" and completion in snap["dependencies"]
                    and snap["metadata"].get("reporting_manifest_hash") == self.frozen["content_hash"]):
                candidates.append(sid)
        if not candidates:
            raise EvidenceError("All nine runs and three seeds require frozen, verified final-test reports")
        signatures = {canonical_hash(sorted((e["path"], e["sha256"], e["size"])
                                             for e in self.snapshot(sid)["files"])) for sid in candidates}
        if len(signatures) != 1:
            raise EvidenceError("Conflicting final-test snapshots; no rerun selection is permitted")
        return candidates[0]


def _predictions(raw, language, split, *, examples=False):
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    required = {"participant_id", "label", "split", "p_0", "p_1"}
    if examples:
        required |= {"segment_id", "recording_id"}
    if (not rows or any(not required <= r.keys() or any(r[k] in (None, "") for k in required)
                        or r.get("language", r.get("domain")) != language
                        or ("domain" in r and r["domain"] != language) or r["split"] != split for r in rows)):
        raise EvidenceError("Prediction columns, language, split or identifiers differ")
    key = "segment_id" if examples else "participant_id"
    if len({r[key] for r in rows}) != len(rows):
        raise EvidenceError("Duplicate prediction units")
    rows.sort(key=lambda r: r[key])
    try:
        labels = np.asarray([int(r["label"]) for r in rows])
        probabilities = np.asarray([[float(r["p_0"]), float(r["p_1"])] for r in rows])
        classification_metrics(labels, probabilities, 2)
    except (TypeError, ValueError) as error:
        raise EvidenceError("Invalid prediction labels or probabilities") from error
    return rows, labels, probabilities


def _scores(labels, predictions):
    hc, mci = f1_score(labels, predictions, labels=[0, 1], average=None, zero_division=0)
    return {"f1_hc": float(hc), "f1_mci": float(mci), "macro_f1": float((hc + mci) / 2)}


def _cell(evidence, sid, prefix, language, split, reported):
    participants, labels, current = _predictions(
        evidence.file(sid, f"{prefix}/{language}_participants.csv"), language, split)
    examples, _, probabilities = _predictions(
        evidence.file(sid, f"{prefix}/{language}_examples.csv"), language, split, examples=True)
    try:
        aggregated, recomputed = aggregate_speech_predictions(examples, probabilities)
    except ValueError as error:
        raise EvidenceError("Example ownership or labels are inconsistent") from error
    roster = tuple((r["participant_id"], int(r["label"])) for r in participants)
    if (roster != tuple((r["participant_id"], r["label"]) for r in aggregated)
            or not np.allclose(current, recomputed, rtol=0, atol=1e-10)):
        raise EvidenceError("Participant predictions differ from two-stage example aggregation")
    metrics = classification_metrics(labels, current, 2)
    if (reported.get("evaluation_unit") != "participant" or reported.get("n") != metrics["n"]
            or reported.get("num_classes") != 2 or reported.get("label_counts") != metrics["label_counts"]):
        raise EvidenceError("Participant counts, classes or evaluation unit differ from bound report")
    for name in ("accuracy", "macro_f1", "balanced_accuracy", "auroc"):
        a, b = metrics[name], reported.get(name)
        if ((a is None) != (b is None)
                or a is not None and (type(b) not in (int, float) or not np.isclose(a, b, rtol=0, atol=1e-10))):
            raise EvidenceError("Participant metrics differ from bound report")
    grouped = defaultdict(list)
    for row, probability in zip(examples, probabilities):
        grouped[row["participant_id"]].append(probability)
    means, votes = [], []
    for participant, _ in roster:
        values = np.asarray(grouped[participant])
        means.append(values.mean(axis=0).argmax())
        # argmax resolves each segment tie to 0; bincount.argmax resolves a
        # participant vote tie to 0, matching the declared legacy convention.
        votes.append(np.bincount(values.argmax(axis=1), minlength=2).argmax())
    scores = dict(zip(AGGREGATIONS, (_scores(labels, current.argmax(axis=1)),
                                   _scores(labels, means), _scores(labels, votes))))
    window_roster = tuple((r["segment_id"], r["recording_id"], r["participant_id"], int(r["label"]))
                          for r in examples)
    counts = {"participants": len(roster), "recordings": len({r["recording_id"] for r in examples}),
              "examples": len(examples), "hc": int(np.sum(labels == 0)), "mci": int(np.sum(labels == 1))}
    return scores, roster, window_roster, counts


def summarize(root: Path, protocol: dict, split="test") -> dict:
    """Return all fixed-seed F1 comparisons, without participant identifiers.

    Validation needs nine verified completions; a frozen reporting manifest is
    checked if present. Test additionally requires that manifest, the runner's
    opened-test gate and nine test snapshots bound to the frozen completions.
    """
    if split not in {"validation", "test"}:
        raise ValueError("split must be validation or test")
    if (protocol.get("protocol_id") != PROTOCOL_ID or protocol.get("baseline_only") is not True
            or protocol.get("smoke") or protocol.get("pilot") or protocol.get("seeds") != SEEDS
            or protocol.get("protocol_hash") != canonical_hash(resolved_identity(protocol))
            or protocol.get("contract_hash") != canonical_hash(protocol.get("baseline_recipes"))):
        raise EvidenceError("Expected the unchanged, non-pilot three-seed paper-baseline protocol")
    jobs = baseline_plan(protocol)["jobs"]
    evidence = _Evidence(root, protocol, split, {j["key"] for j in jobs})
    cells, rosters, counts, bindings = {}, {}, {}, {}
    for job in jobs:
        result, completion = evidence.result(job)
        sid = evidence.test_snapshot(job["key"], completion) if split == "test" else completion
        name = "baseline_direct" if split == "validation" and job["kind"] == "source" else "final_direct"
        prefix = f"jobs/{job['key']}/{split}/{name}"
        report = (json.loads(evidence.file(sid, prefix + ".json")) if split == "test" else
                  result["baseline" if job["kind"] == "source" else "final"])
        if set(report.get("domains", {})) != {"en", "zh"}:
            raise EvidenceError("Every checkpoint must report both evaluated languages")
        training_language = job.get("language", "en+zh")
        for language in ("en", "zh"):
            scores, roster, windows, population = _cell(
                evidence, sid, prefix, language, split, report["domains"][language]["metrics"])
            if language in rosters and rosters[language] != (roster, windows):
                raise EvidenceError("Participant/example rosters or labels differ across seeds/comparators")
            rosters[language], counts[language] = (roster, windows), population
            cells[training_language, language, job["seed"]] = scores
        bindings[job["key"]] = {"completion_snapshot": completion, "prediction_snapshot": sid,
                                "result_sha256": evidence.ledger["jobs"][job["key"]]["result_sha256"]}
    rows = []
    for training_language in ("en", "zh", "en+zh"):
        for language in ("en", "zh"):
            for aggregation in AGGREGATIONS:
                seeds = {str(s): cells[training_language, language, s][aggregation] for s in SEEDS}
                rows.append({"kind": "joint" if training_language == "en+zh" else "source",
                             "training_language": training_language, "evaluated_language": language,
                             "aggregation": aggregation, "counts": counts[language], "seed_values": seeds,
                             "mean": {m: float(np.mean([seeds[str(s)][m] for s in SEEDS])) for m in seeds[str(SEEDS[0])]},
                             "sample_sd": {m: float(np.std([seeds[str(s)][m] for s in SEEDS], ddof=1)) for m in seeds[str(SEEDS[0])]}})
    return {"schema_version": 1, "kind": "paper_baseline_aggregation_comparison", "split": split,
            "protocol_hash": protocol["protocol_hash"],
            "reporting_manifest_hash": evidence.frozen["content_hash"] if evidence.frozen else None,
            "seed_panel": list(SEEDS), "sd_ddof": 1, "label_mapping": {"0": "HC", "1": "MCI"},
            "coverage": {"expected_runs": 9, "verified_runs": len(jobs), "complete": True},
            "definitions": {AGGREGATIONS[0]: "Mean window probabilities within recording, then equal mean over a participant's recordings.",
                            AGGREGATIONS[1]: "Equal mean over all of a participant's window probabilities, then argmax.",
                            AGGREGATIONS[2]: "Each window contributes one argmax class vote; participant majority vote.",
                            "ties": "Probability argmax ties and majority-vote ties choose class 0 (HC).",
                            "f1": "Per-class F1 with labels [0,1], zero_division=0; macro F1 is their arithmetic mean.",
                            "seeds": "Metrics computed separately per checkpoint; mean and sample SD over three fixed seeds, never pooled or ensembled.",
                            "selection": "All three aggregation rules are reported; no best rule or checkpoint is selected using test scores."},
            "verification": "Offline snapshot, receipt, SHA256, identity, roster and metric checks; saved ledger receipts attest prior remote verification.",
            "evidence": bindings, "rows": rows}
