"""Synthetic, locally archived evidence; no model or clinical inputs are read."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ccspeech.backup import Ledger, LocalDirRemote, build_snapshot, publish_snapshot
from ccspeech.evaluation.metrics import aggregate_speech_predictions, classification_metrics
from ccspeech.evaluation.paper_baselines import AGGREGATIONS, EvidenceError, summarize
from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.paper_baselines import baseline_plan, engine_config, resolve
from ccspeech.training.v2_protocol import resolve_protocol

REPO = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class World:
    def __init__(self, tmp_path):
        self.root = tmp_path / "campaign"
        base = resolve_protocol(json.loads((REPO / "configs/protocols/speech_vast_v2.json").read_text()))
        recipes = json.loads((REPO / "configs/protocols/speech_paper_lora_baselines.json").read_text())
        self.protocol = resolve(base, recipes)
        self.jobs = baseline_plan(self.protocol)["jobs"]
        self.ledger = Ledger(self.root / "ledger/ledger.json", self.protocol["campaign_id"])
        self.remote = LocalDirRemote(tmp_path / "remote")

    def snapshot(self, kind, key, label, paths, **kwargs):
        directory = build_snapshot(self.root, self.root / "backups/staging", self.ledger,
            kind=kind, job_key=key, label=label, files=[str(p.relative_to(self.root)) for p in paths],
            metadata=kwargs.get("metadata", {}), dependencies=kwargs.get("dependencies", []))
        publish_snapshot(directory, self.remote, self.ledger)
        return directory.name

    def predictions(self, prefix, split, seed, mutate=None):
        paths, report = [], {"domains": {}}
        for language in ("en", "zh"):
            rows, probs = [], []
            # Unequal recording lengths distinguish both means; the last
            # participant also has an exact 1:1 class vote, which must choose 0.
            groups = [([.6, .6, .6], [.1]), ([.8, .8, .8], [.1]),
                      ([.4, .4, .4], [.9]), ([.2], [.9])]
            for person, recordings in enumerate(groups):
                for recording, windows in enumerate(recordings):
                    for window, p0 in enumerate(windows):
                        if seed == 42:
                            p0 = 1 - p0
                        elif seed == 200:
                            p0 = .9 if person < 2 else .1
                        rows.append({"participant_id": f"{language}-private-synthetic-{person}",
                                     "recording_id": f"{language}-rec-{person}-{recording}",
                                     "segment_id": f"{language}-seg-{person}-{recording}-{window}",
                                     "language": language, "domain": language, "split": split,
                                     "label": int(person >= 2)})
                        probs.append([p0, 1 - p0])
            if mutate:
                mutate(rows, probs, language)
            participants, current = aggregate_speech_predictions(rows, probs)
            report["domains"][language] = {"metrics": dict(
                classification_metrics([r["label"] for r in participants], current), evaluation_unit="participant")}
            for name, records, values in (("examples", rows, probs), ("participants", participants, current)):
                path = prefix / f"{language}_{name}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                # Match the runner's exported prediction columns.
                fields = sorted(set(records[0]) - {"segments", "recordings"}) + ["p_0", "p_1"]
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fields)
                    writer.writeheader()
                    for row, probability in zip(records, values):
                        writer.writerow(dict({k: row[k] for k in fields if k in row}, p_0=probability[0], p_1=probability[1]))
                paths.append(path)
        return paths, report

    def add(self, job, mutate=None, report_mutate=None, files_mutate=None):
        key = job["key"]
        folder = self.root / "jobs" / key
        name = "baseline_direct" if job["kind"] == "source" else "final_direct"
        paths, report = self.predictions(folder / "validation" / name, "validation", job["seed"], mutate)
        if report_mutate:
            report_mutate(report)
        identity = canonical_hash(semantic_config(engine_config(self.protocol, job)))
        result = {"job": job, "identity": identity, "protocol_id": self.protocol["protocol_id"],
                  "protocol_hash": self.protocol["protocol_hash"], "smoke": False, "pilot": False,
                  "data_fingerprint": {f"{self.protocol['data']['speech_dir']}/{s}.csv": h
                                       for s, h in self.protocol["data"]["manifest_sha256"].items()},
                  "baseline" if job["kind"] == "source" else "final": report}
        result_path = folder / "result.json"
        write_json(result_path, result)
        if files_mutate:
            files_mutate(paths)
        self.ledger.update_job(key, directory=f"jobs/{key}", identity=identity,
                               status={"trained": True, "evaluated": True, "backed_up": False})
        sid = self.snapshot(job["kind"], key, "complete", paths + [result_path])
        self.ledger.update_job(key, completion_snapshot=sid, result_sha256=sha(result_path), status={"backed_up": True})

    def complete(self):
        for job in self.jobs:
            self.add(job)

    def freeze(self):
        frozen = {"schema_version": 1, "kind": "reporting_manifest", "protocol_hash": self.protocol["protocol_hash"],
                  "runs": {k: {"completion_snapshot": r["completion_snapshot"], "result_sha256": r["result_sha256"]}
                           for k, r in self.ledger.read()["jobs"].items()}, "selections": {}, "groups": {}}
        frozen["content_hash"] = canonical_hash(frozen)
        path = self.root / "reports/reporting_manifest.json"
        write_json(path, frozen)
        self.snapshot("report", "reporting_manifest", "frozen", [path])
        self.frozen = frozen

    def test(self, job, binding=None, seed=None):
        key = job["key"]
        prefix = self.root / "jobs" / key / "test/final_direct"
        paths, report = self.predictions(prefix, "test", job["seed"] if seed is None else seed)
        write_json(prefix.with_suffix(".json"), report)
        self.ledger.mark_final_test_opened()
        return self.snapshot("final_test", key, "test", paths + [prefix.with_suffix(".json")],
            metadata={"reporting_manifest_hash": binding or self.frozen["content_hash"]},
            dependencies=[self.frozen["runs"][key]["completion_snapshot"]])


def test_all_rules_f1_fixed_seed_mean_sample_sd_and_no_identifiers(tmp_path):
    world = World(tmp_path)
    world.complete()
    before = {str(p): sha(p) for p in world.root.rglob("*") if p.is_file()}
    report = summarize(world.root, world.protocol, "validation")
    assert {str(p): sha(p) for p in world.root.rglob("*") if p.is_file()} == before
    assert report["reporting_manifest_hash"] is None
    assert report["coverage"] == {"expected_runs": 9, "verified_runs": 9, "complete": True}
    assert report["seed_panel"] == [31, 42, 200] and report["sd_ddof"] == 1
    assert len(report["rows"]) == 18
    cells = {r["aggregation"]: r for r in report["rows"]
             if r["training_language"] == r["evaluated_language"] == "en"}
    current, mean, votes = [cells[name] for name in AGGREGATIONS]
    assert current["seed_values"]["31"] == {"f1_hc": 0., "f1_mci": 0., "macro_f1": 0.}
    assert mean["seed_values"]["31"] == {"f1_hc": .4, "f1_mci": 0., "macro_f1": .2}
    assert votes["seed_values"]["31"]["f1_hc"] == .8
    assert votes["seed_values"]["31"]["f1_mci"] == pytest.approx(2/3)
    assert current["mean"]["f1_hc"] == pytest.approx(2/3)
    assert current["sample_sd"]["f1_hc"] == pytest.approx(np.std([0, 1, 1], ddof=1))
    assert current["counts"] == {"participants": 4, "recordings": 8, "examples": 14, "hc": 2, "mci": 2}
    serialized = json.dumps(report)
    assert "private-synthetic" not in serialized and "en-rec-" not in serialized and "en-seg-" not in serialized
    assert "ties choose class 0" in report["definitions"]["ties"]
    assert "no best rule" in report["definitions"]["selection"]


def test_test_requires_gate_freeze_and_all_verified_test_snapshots(tmp_path):
    world = World(tmp_path)
    world.complete()
    with pytest.raises(EvidenceError, match="gate"):
        summarize(world.root, world.protocol)
    world.ledger.mark_final_test_opened()
    with pytest.raises(EvidenceError, match="artifact unavailable"):
        summarize(world.root, world.protocol)
    world.freeze()
    for job in world.jobs[:-1]:
        world.test(job)
    with pytest.raises(EvidenceError, match="nine runs and three seeds"):
        summarize(world.root, world.protocol)
    world.test(world.jobs[-1], binding="wrong-frozen-manifest")
    with pytest.raises(EvidenceError, match="nine runs and three seeds"):
        summarize(world.root, world.protocol)
    world.test(world.jobs[-1])
    report = summarize(world.root, world.protocol)
    assert report["split"] == "test" and len(report["rows"]) == 18
    assert report["reporting_manifest_hash"] == world.frozen["content_hash"]


@pytest.mark.parametrize("split", ["validation", "test"])
def test_missing_seed_never_yields_partial_or_substituted_mean(tmp_path, split):
    world = World(tmp_path)
    for job in world.jobs[:-1]:
        world.add(job)
    if split == "test":
        world.freeze()
        world.ledger.mark_final_test_opened()
    with pytest.raises(EvidenceError, match="nine runs and three seeds"):
        summarize(world.root, world.protocol, split)


@pytest.mark.parametrize("target", ["examples", "participants", "result", "receipt", "frozen", "test_examples"])
def test_file_tampering_is_rejected(tmp_path, target):
    world = World(tmp_path)
    world.complete()
    world.freeze()
    split = "validation"
    if target in {"examples", "participants"}:
        path = world.root / f"jobs/J-s31/validation/final_direct/en_{target}.csv"
    elif target == "result":
        path = world.root / "jobs/J-s31/result.json"
    elif target == "receipt":
        sid = world.ledger.job("J-s31")["completion_snapshot"]
        path = world.root / f"backups/staging/{sid}/control/VERIFIED.json"
    elif target == "frozen":
        path = world.root / "reports/reporting_manifest.json"
        value = json.loads(path.read_text())
        value["runs"]["J-s31"]["result_sha256"] = "0" * 64
        write_json(path, value)
    else:
        for job in world.jobs:
            world.test(job)
        split = "test"
        path = world.root / "jobs/J-s31/test/final_direct/en_examples.csv"
    if target != "frozen":
        path.write_text(path.read_text() + " ")
    with pytest.raises(EvidenceError, match="differs"):
        summarize(world.root, world.protocol, split)


@pytest.mark.parametrize("change", ["participant", "label", "window"])
def test_hash_bound_mismatched_rosters_and_labels_are_rejected(tmp_path, change):
    world = World(tmp_path)
    def mutate(rows, probabilities, language):
        if change == "participant":
            for row in rows:
                row["participant_id"] += "-changed"
        elif change == "label":
            for row in rows:
                row["label"] = 1 - row["label"]
        else:
            rows[0]["segment_id"] += "-changed"
    for job in world.jobs:
        world.add(job, mutate=mutate if job["key"] == "J-s200" else None)
    with pytest.raises(EvidenceError, match="rosters or labels differ"):
        summarize(world.root, world.protocol, "validation")


def test_hash_bound_inconsistent_report_metrics_are_rejected(tmp_path):
    world = World(tmp_path)
    for job in world.jobs:
        def mutate(report):
            report["domains"]["en"]["metrics"]["macro_f1"] = .123
        world.add(job, report_mutate=mutate if job["key"] == "J-s200" else None)
    with pytest.raises(EvidenceError, match="metrics differ"):
        summarize(world.root, world.protocol, "validation")


def test_hash_bound_participant_probabilities_must_match_examples(tmp_path):
    world = World(tmp_path)
    def mutate(paths):
        path = next(p for p in paths if p.name == "en_participants.csv")
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        # Preserve the class prediction and all reported metrics while changing
        # its probability: checking only metric equality would miss this error.
        rows[0].update(p_0="0.8", p_1="0.2")
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
    for job in world.jobs:
        world.add(job, files_mutate=mutate if job["key"] == "J-s200" else None)
    with pytest.raises(EvidenceError, match="two-stage example aggregation"):
        summarize(world.root, world.protocol, "validation")


def test_conflicting_verified_test_reruns_cannot_be_selected(tmp_path):
    world = World(tmp_path)
    world.complete()
    world.freeze()
    for job in world.jobs:
        world.test(job)
    world.test(world.jobs[-1], seed=31)
    with pytest.raises(EvidenceError, match="Conflicting final-test"):
        summarize(world.root, world.protocol)


def test_other_protocol_identity_is_not_a_paper_baseline(tmp_path):
    world = World(tmp_path)
    changed = deepcopy(world.protocol)
    changed["baseline_recipes"]["recipes"]["en"]["lr"] *= 2
    with pytest.raises(EvidenceError, match="protocol"):
        summarize(world.root, changed, "validation")
