"""Synthetic frozen artifact tests; no model, clinical data or remote services."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ccspeech.backup import Ledger, LocalDirRemote, build_snapshot, publish_snapshot
from ccspeech.evaluation.metrics import classification_metrics
from ccspeech.evaluation.v2_reporting import EvidenceError, main, summarize
from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.v2_protocol import (engine_config, joint_job, resolve_protocol, source_job, target_job)

CONTRACT = Path(__file__).resolve().parents[1] / "configs/protocols/speech_vast_v2.json"
SEEDS = [31, 42, 200]
LABELS = [0, 0, 1, 1]


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probabilities(correct):
    prediction = np.array(LABELS)
    prediction[correct:] = 1 - prediction[correct:]
    return np.array([[.9, .1] if p == 0 else [.1, .9] for p in prediction])


def metric_report(correct):
    return {"domains": {lang: {"metrics": dict(classification_metrics(LABELS, probabilities(correct)),
                                                 evaluation_unit="participant")}
                        for lang in ("en", "zh")}}


class World:
    def __init__(self, tmp_path):
        self.root = tmp_path / "campaign"
        self.protocol = resolve_protocol(json.loads(CONTRACT.read_text()))
        self.ledger = Ledger(self.root / "ledger/ledger.json", self.protocol["campaign_id"])
        self.remote = LocalDirRemote(tmp_path / "remote")
        self.jobs, self.results = {}, {}

    def snapshot(self, kind, key, label, paths, metadata=None, dependencies=None):
        directory = build_snapshot(self.root, self.root / "backups/staging", self.ledger,
            kind=kind, job_key=key, label=label, files=[str(p.relative_to(self.root)) for p in paths],
            metadata=metadata or {}, dependencies=dependencies or [])
        publish_snapshot(directory, self.remote, self.ledger)
        return directory.name

    def predictions(self, prefix, correct, split):
        paths = []
        for language in ("en", "zh"):
            path = prefix / f"{language}_participants.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["participant_id", "language", "split", "label", "p_0", "p_1"])
                writer.writeheader()
                for i, (label, probability) in enumerate(zip(LABELS, probabilities(correct))):
                    writer.writerow(dict(participant_id=f"{language}-synthetic-{i}", language=language,
                                         split=split, label=label, p_0=probability[0], p_1=probability[1]))
            paths.append(path)
        return paths

    def add(self, job, correct=3, before=2):
        key, folder = job["key"], self.root / "jobs" / job["key"]
        identity = canonical_hash(semantic_config(engine_config(self.protocol, job)))
        result = {"job": job, "identity": identity, "protocol_id": self.protocol["protocol_id"],
                  "protocol_hash": self.protocol["protocol_hash"], "smoke": False, "pilot": False,
                  "data_fingerprint": {f"{self.protocol['data']['speech_dir']}/{s}.csv": h
                                       for s, h in self.protocol["data"]["manifest_sha256"].items()}}
        paths = []
        if job["kind"] == "target":
            views = ["direct", "nearest_local", "random_local"] if job["method"] == "mbpa_speech" else ["direct"]
            result["views"] = {stage: {view: metric_report(c) for view in views}
                               for stage, c in (("source", before), ("final", correct))}
            for stage, c in (("source", before), ("final", correct)):
                for view in views:
                    paths += self.predictions(folder / "validation" / f"{stage}_{view}", c, "validation")
        else:
            result["baseline" if job["kind"] == "source" else "final"] = metric_report(correct)
            name = "baseline_direct" if job["kind"] == "source" else "final_direct"
            paths += self.predictions(folder / "validation" / name, correct, "validation")
        result_path = folder / "result.json"
        write(result_path, result)
        self.ledger.update_job(key, directory=f"jobs/{key}", identity=identity,
                               status={"trained": True, "evaluated": True, "backed_up": False})
        sid = self.snapshot(job["kind"], key, "complete", paths + [result_path])
        self.ledger.update_job(key, completion_snapshot=sid, result_sha256=sha(result_path), status={"backed_up": True})
        self.jobs[key], self.results[key] = job, result
        return job

    def freeze(self):
        data = self.ledger.read()
        frozen = {"schema_version": 1, "kind": "reporting_manifest", "protocol_hash": self.protocol["protocol_hash"],
                  "runs": {k: {"completion_snapshot": r["completion_snapshot"], "result_sha256": r["result_sha256"]}
                           for k, r in data["jobs"].items()}, "selections": {}, "groups": {}}
        frozen["content_hash"] = canonical_hash(frozen)
        path = self.root / "reports/reporting_manifest.json"
        write(path, frozen)
        self.snapshot("report", "reporting_manifest", "frozen", [path])
        self.frozen = frozen

    def test(self, job, correct=3, before=2, binding=None):
        key = job["key"]
        paths = []
        for stage, c in ([("source", before), ("final", correct)] if job["kind"] == "target" else [("final", correct)]):
            views = ["direct", "nearest_local", "random_local"] if job.get("method") == "mbpa_speech" else ["direct"]
            for view in views:
                prefix = self.root / "jobs" / key / "test" / f"{stage}_{view}"
                write(prefix.with_suffix(".json"), metric_report(c))
                paths.append(prefix.with_suffix(".json"))
                paths += self.predictions(prefix, c, "test")
        self.ledger.mark_final_test_opened()
        return self.snapshot("final_test", key, "test", paths,
            metadata={"reporting_manifest_hash": binding or self.frozen["content_hash"]},
            dependencies=[self.frozen["runs"][key]["completion_snapshot"]])


def row(report, **wanted):
    matches = [r for r in report["rows"] if all(r[k] == v for k, v in wanted.items())]
    assert len(matches) == 1
    return matches[0]


def score(report, **kwargs):
    return row(report, evaluated_language="en", stage="final", view="direct", quantity="score", metric="accuracy", **kwargs)


def test_mean_sample_sd_seed_panel_and_baselines(tmp_path):
    world = World(tmp_path)
    for seed, correct in zip(SEEDS, [2, 3, 4]):
        world.add(source_job("en", seed), correct)
        world.add(joint_job(seed), correct)
    world.freeze()
    report = summarize(world.root, world.protocol, split="validation")
    for kind in ("source", "joint"):
        actual = score(report, kind=kind, training_language="en" if kind == "source" else "en+zh")
        assert actual["mean"] == .75
        assert actual["sample_sd"] == .25  # ddof=1, NOT population SD .2041.
        assert actual["seed_values"] == {"31": .5, "42": .75, "200": 1.0}
        assert actual["seeds_complete"] and actual["both_orders_complete"] is None
    assert report["coverage"]["expected_runs"] == 39


def test_missing_seed_never_becomes_complete_mean(tmp_path):
    world = World(tmp_path)
    for seed in [31, 42]:
        world.add(source_job("en", seed))
    world.freeze()
    report = summarize(world.root, world.protocol, split="validation")
    actual = score(report, kind="source", training_language="en")
    assert actual["available_seeds"] == [31, 42] and actual["missing_seeds"] == [200]
    assert not actual["seeds_complete"] and actual["mean"] is actual["sample_sd"] is None
    assert "S-en-s200" in report["coverage"]["missing_from_frozen_manifest"]


def test_domain_order_scope_capacity_and_paired_changes(tmp_path):
    world = World(tmp_path)
    for seed in SEEDS:
        for lang in ("en", "zh"):
            world.add(source_job(lang, seed), correct=2)
        world.add(target_job(["en", "zh"], "er", "full", .1, seed, "A:er"), correct=3, before=4)
        world.add(target_job(["zh", "en"], "er", "full", .1, seed, "A:er"), correct=4, before=3)
        world.add(target_job(["en", "zh"], "er", "added_only", .2, seed, "D:20"), correct=2)
    world.freeze()
    report = summarize(world.root, world.protocol, split="validation", n_bootstrap=10)
    en = score(report, kind="target", order="en->zh", method="er", scope="full", memory_fraction=.1)
    zh = score(report, kind="target", order="zh->en", method="er", scope="full", memory_fraction=.1)
    assert en["mean"] == .75 and zh["mean"] == 1.0
    assert en["both_orders_complete"] and zh["both_orders_complete"]
    assert en["memory_capacity"] == 27 and zh["memory_capacity"] == 31
    changed = score(report, kind="target", order="en->zh", method="er", scope="added_only", memory_fraction=.2)
    assert changed["mean"] == .5 and not changed["both_orders_complete"]
    base = dict(kind="target", order="en->zh", method="er", scope="full", memory_fraction=.1,
                stage="final", view="direct", metric="accuracy")
    loss = row(report, **base, evaluated_language="en", quantity="source_change")
    forgetting = row(report, **base, evaluated_language="en", quantity="forgetting")
    gain = row(report, **base, evaluated_language="zh", quantity="target_only_gain")
    assert loss["mean"] == -.25 and forgetting["mean"] == gain["mean"] == .25
    assert loss["uncertainty"]["n_units"] == 4  # not 12 seed replicas.
    assert loss["both_orders_complete"] and gain["both_orders_complete"]
    assert forgetting["uncertainty"]["interval"]["lower"] == -loss["uncertainty"]["interval"]["upper"]
    assert "NOT forward transfer" in report["definitions"]["target_only_gain"]


def test_final_reports_require_frozen_snapshot_binding(tmp_path):
    world = World(tmp_path)
    jobs = [world.add(joint_job(seed)) for seed in SEEDS]
    world.freeze()
    world.test(jobs[0])
    world.test(jobs[1], binding="wrong-frozen-hash")
    partial = summarize(world.root, world.protocol)
    actual = score(partial, kind="joint")
    assert actual["available_seeds"] == [31] and actual["mean"] is None
    assert sorted(partial["coverage"]["missing_verified_test_reports"]) == ["J-s200", "J-s42"]
    for job in jobs[1:]:
        world.test(job)
    complete = summarize(world.root, world.protocol, n_bootstrap=10)
    assert score(complete, kind="joint")["mean"] == .75
    assert score(complete, kind="joint")["uncertainty"]["n_units"] == 4
    # A raw locked-label file is neither needed nor opened.
    assert not (world.root / "locked").exists()


@pytest.mark.parametrize("tamper", ["result", "frozen", "receipt", "prediction", "metric"])
def test_modified_artifacts_rejected(tmp_path, tamper):
    world = World(tmp_path)
    for seed in SEEDS:
        world.add(joint_job(seed))
    world.freeze()
    if tamper == "result":
        path = world.root / "jobs/J-s31/result.json"
        path.write_text(path.read_text() + " ")
    elif tamper == "frozen":
        path = world.root / "reports/reporting_manifest.json"
        value = json.loads(path.read_text())
        value["runs"]["J-s31"]["result_sha256"] = "0" * 64
        write(path, value)
    elif tamper == "receipt":
        sid = world.ledger.job("J-s31")["completion_snapshot"]
        path = world.root / "backups/staging" / sid / "control/VERIFIED.json"
        path.write_text(path.read_text() + " ")
    elif tamper == "prediction":
        path = world.root / "jobs/J-s31/validation/final_direct/en_participants.csv"
        path.write_text(path.read_text().replace("0.9", "0.8"))
    else:
        # Legitimately hash-bound but internally inconsistent synthetic metric;
        # bootstrap must recompute and reject it against the prediction CSV.
        path = world.root / "jobs/J-s31/result.json"
        value = json.loads(path.read_text())
        value["final"]["domains"]["en"]["metrics"]["accuracy"] = .123
        write(path, value)
        sid = world.snapshot("joint", "J-s31", "complete", [path] + list((path.parent / "validation").rglob("*.csv")))
        world.ledger.update_job("J-s31", completion_snapshot=sid, result_sha256=sha(path))
        world.freeze()
    with pytest.raises(EvidenceError):
        summarize(world.root, world.protocol, split="validation", n_bootstrap=5)


def test_no_raw_test_label_access_and_cli_no_overwrite(tmp_path):
    world = World(tmp_path)
    for seed in SEEDS:
        world.add(joint_job(seed))
    world.freeze()
    with pytest.raises(EvidenceError, match="not been opened"):
        summarize(world.root, world.protocol)
    protocol_file = tmp_path / "protocol.json"
    write(protocol_file, world.protocol)
    output = tmp_path / "runs/aggregate/report.json"
    args = ["--root", str(world.root), "--protocol", str(protocol_file), "--split", "validation", "--output", str(output)]
    main(args)
    assert json.loads(output.read_text())["sd_ddof"] == 1
    with pytest.raises(SystemExit):
        main(args)


@pytest.mark.parametrize("n_bootstrap", [0, 5])
def test_report_rejects_different_people_across_seeds_even_when_scores_match(tmp_path, n_bootstrap):
    world = World(tmp_path)
    for seed in SEEDS:
        world.add(joint_job(seed))
    path = world.root / "jobs/J-s42/validation/final_direct/en_participants.csv"
    path.write_text(path.read_text().replace("en-synthetic-0", "en-another-person"))
    result_path = path.parents[2] / "result.json"
    sid = world.snapshot("joint", "J-s42", "complete", [result_path] + list((result_path.parent / "validation").rglob("*.csv")))
    world.ledger.update_job("J-s42", completion_snapshot=sid)
    world.freeze()
    with pytest.raises(EvidenceError, match="Participant IDs or labels"):
        summarize(world.root, world.protocol, split="validation", n_bootstrap=n_bootstrap)


def test_report_refuses_pilot_evidence(tmp_path):
    world = World(tmp_path)
    world.add(joint_job(31))
    world.freeze()
    protocol = deepcopy(world.protocol)
    protocol["pilot"] = True
    from ccspeech.training.v2_protocol import resolved_identity
    protocol["protocol_hash"] = canonical_hash(resolved_identity(protocol))
    with pytest.raises(EvidenceError, match="non-pilot"):
        summarize(world.root, protocol, split="validation")
