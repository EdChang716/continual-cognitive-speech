"""End-to-end speech_vast_v2 runner on synthetic v4-shaped data and a tiny real
Whisper encoder-decoder MCIVoice model, with a local filesystem remote.

One module-scoped campaign runs the complete S6 + J3 + A30 core plan; tests
that mutate state operate on independent copies.
"""
import json
from pathlib import Path

import pytest
import torch

from ccspeech.backup import sha256_file
from ccspeech.training import v2_select
from ccspeech.training.state import read_checkpoint
from ccspeech.training.v2_protocol import (REPLAY_METHODS, SCOPES, core_plan, preflight, source_job,
                                           target_job)
from ccspeech.training.v2_runner import AdmissionError, DependencyError, RecoveryBlocked

from v2_fixtures import (campaign, clone, make_data, operational, patch_tokenizer, session,
                         smoke_protocol)

ORDERS = (["en", "zh"], ["zh", "en"])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    patcher = pytest.MonkeyPatch()
    patch_tokenizer(patcher)
    torch.set_num_threads(1)
    base = tmp_path_factory.mktemp("v2world")
    hashes = make_data(base / "data")
    protocol = smoke_protocol(base / "data", hashes)
    plan = core_plan(protocol)
    run = campaign(protocol, base / "campaign", base / "remote", session=session(),
                   operational=operational(remote_resume_interval_seconds=1e-9))
    report = run.run_plan(plan)
    yield {"protocol": protocol, "plan": plan, "root": base / "campaign", "remote": base / "remote",
           "report": report, "data": base / "data"}
    patcher.undo()


def _open(world, **kwargs):
    return campaign(world["protocol"], world["root"], world["remote"], **kwargs)


def _result(world, key):
    return json.loads((world["root"] / "jobs" / key / "result.json").read_text())


def _isolated(world, tmp_path):
    return clone(world, tmp_path)


# ------------------------------------------------------------------ core run
def test_core_plan_completes_every_group_with_verified_backups(world):
    run = _open(world)
    status = run.status()
    assert status["jobs"] == {"trained": 39, "evaluated": 39, "backed_up": 39}
    assert status["groups_verified"] == sorted(["S", "J", "A:sequential", "A:er", "A:derpp",
                                                "A:smart_replay_adaptive", "A:mbpa_speech"])
    assert status["snapshots"]["verified"] >= 39 + 7 and not status["active"]
    data = run.ledger.read()
    for key, job in data["jobs"].items():
        snapshot = job["completion_snapshot"]
        assert (world["remote"] / "snapshots" / snapshot / "VERIFIED.json").is_file()
        assert data["snapshots"][snapshot]["state"] == "verified"
    # Resume snapshots were taken at quiescent epoch boundaries and verified.
    assert any(s["kind"] == "resume" and s["state"] == "verified" for s in data["snapshots"].values())
    # A rerun is archive-aware: nothing retrains, nothing is missing.
    again = run.run_plan(world["plan"])
    assert again["ran"] == [] and len(again["skipped_complete"]) == 39


def test_targets_reuse_byte_identical_source_weights_and_memory(world):
    for seed in world["protocol"]["seeds"]:
        for order in ORDERS:
            source = _result(world, f"S-{order[0]}-s{seed}")
            for method in ["sequential", *REPLAY_METHODS]:
                result = _result(world, target_job(order, method, "full", .1, seed, "A")["key"])
                assert result["source"]["best_sha256"] == source["best_sha256"]
                expected_memory = None if method == "sequential" else source["memories"]["m10"]["sha256"]
                assert result["source"]["memory_sha256"] == expected_memory
                # Source-only predictions equal the single-language baseline artifacts.
                assert result["source_direct_max_probability_difference_vs_baseline"] == 0.0
    shas = {_result(world, f"S-en-s{seed}")["best_sha256"] for seed in world["protocol"]["seeds"]}
    assert len(shas) == 3  # Three genuinely distinct source fits.


def test_source_fit_builds_four_capacities_from_one_stream(world):
    protocol = world["protocol"]
    for language, count in (("en", 24), ("zh", 30)):
        result = _result(world, f"S-{language}-s42")
        for fraction, expected in zip(protocol["memory"]["fractions"], protocol["memory"]["capacity"][language]):
            memory = result["memories"][f"m{round(fraction * 100):02d}"]
            assert memory["entries"] == memory["capacity"] == expected
            assert memory["stream_examples_seen"] == count
        assert result["selection"] == "own_language_participant_macro_f1"
        # Baseline rows cover both validation languages from the same weights.
        assert set(result["baseline"]["domains"]) == {"en", "zh"}
    english = _result(world, "S-en-s31")
    assert english["early_stopped"] and english["epochs_completed"] == 2  # min 2 / patience 1 fixture


def test_same_budget_initial_memory_is_identical_across_methods(world):
    run = _open(world)
    for order in ORDERS:
        states = []
        for method in REPLAY_METHODS:
            job = target_job(order, method, "full", .1, 200, "A")
            source = run.source_artifacts(job)
            states.append(sha256_file(source["memory"]))
            result = _result(world, job["key"])
            assert result["memory"]["initial"]["entries"] == world["protocol"]["memory"]["capacity"][order[0]][1]
            # Each distinct target window admitted once, despite several passes.
            assert result["memory"]["final"]["stream_examples_seen"] == (
                {"en": 24, "zh": 30}[order[0]] + {"en": 24, "zh": 30}[order[1]])
        assert len(set(states)) == 1


def test_method_specific_behavior_is_recorded(world):
    for order, triggers in ((["en", "zh"], 3), (["zh", "en"], 2)):
        mbpa = _result(world, target_job(order, "mbpa_speech", "full", .1, 31, "A")["key"])
        assert mbpa["sparse_replay_updates"] == triggers
        assert set(mbpa["views"]["source"]) == set(mbpa["views"]["final"]) == {"direct", "nearest_local",
                                                                              "random_local"}
        assert mbpa["ranking_view"] == "nearest_local"
        smart = _result(world, target_job(order, "smart_replay_adaptive", "full", .1, 31, "A")["key"])
        stats = smart["training_stats"]
        target_windows = {"en": 24, "zh": 30}[order[1]]
        assert stats["smart_current_presentations"] == target_windows * smart["epochs_completed"]
        assert smart["smart_controller"]["realised"]["controller_steps"] > 0
        sequential = _result(world, target_job(order, "sequential", "full", .1, 31, "A")["key"])
        assert sequential["training_stats"]["replay_presentations"] == 0
        assert sequential["memory"]["initial"] is None
        for result in (mbpa, smart, sequential):
            assert result["epochs_completed"] == world["protocol"]["profiles"][order[1]]["epochs"]
            assert result["updates"]["policy"] == "full"


def test_completed_runs_evict_only_eligible_copies_and_pin_sources(world):
    data = _open(world).ledger.read()
    pinned = set(data["pinned"])
    assert len(pinned) == 6 * 5  # Six source best.pt + four memories each.
    for path in pinned:
        assert (world["root"] / path).is_file()
    for key, job in data["jobs"].items():
        for relative, record in job["files"].items():
            if record.get("residency") == "evicted":
                assert relative not in pinned and relative.endswith(("stage/last.pt", "stage/best.pt"))
                assert not (world["root"] / relative).exists()
        if key.startswith("S-"):
            assert job["files"][f"{job['directory']}/stage/last.pt"]["residency"] == "evicted"


# ------------------------------------------------------------- selections
def test_per_order_selection_b_d_c_planning_and_immutability(world, tmp_path):
    copy = _isolated(world, tmp_path)
    run = campaign(world["protocol"], copy["root"], copy["remote"])
    selections = {}
    for order in ORDERS:
        selection = v2_select.select_method(run, order)
        assert [c["method"] for c in selection["candidates"]] == REPLAY_METHODS
        assert all(len(c["cells"]) == 6 for c in selection["candidates"])
        assert selection["winner"]["method"] in REPLAY_METHODS
        ranked = min(selection["candidates"], key=lambda c: (-c["score"], REPLAY_METHODS.index(c["method"])))
        assert ranked["method"] == selection["winner"]["method"]
        assert v2_select.select_method(run, order) == selection  # Idempotent, immutable.
        selections[tuple(order)] = selection
    plan_b = v2_select.plan_b(run)
    assert len(plan_b["jobs"]) == 24 and [g["name"] for g in plan_b["groups"]] == [
        "B:added_only", "B:encoder_lora", "B:decoder_lora", "B:both_lora"]
    for job in plan_b["jobs"]:
        assert job["method"] == selections[tuple(job["order"])]["winner"]["method"]
    with pytest.raises(DependencyError):
        v2_select.plan_d(run)  # No pair selection yet.
    report = run.run_plan(plan_b)
    assert len(report["ran"]) == 24
    for order in ORDERS:
        pair = v2_select.select_scope(run, order)
        assert [c["scope"] for c in pair["candidates"]] == SCOPES  # A's full cell is the fifth candidate.
        lora = _result(copy, target_job(order, pair["winner"]["method"], "encoder_lora", .1, 31, "B")["key"])
        assert lora["updates"]["adapter_modules"] and lora["updates"]["policy"] == "lora_classifier"
    plan_d = v2_select.plan_d(run)  # Valid A+B selection, no C required.
    assert [g["name"] for g in plan_d["groups"]] == ["D:05", "D:20", "D:15"]
    assert len(plan_d["jobs"]) == 18 and {j["fraction"] for j in plan_d["jobs"]} == {.05, .2, .15}
    with pytest.raises(DependencyError):
        v2_select.plan_c(run, plan_d)  # C only after D groups are verified.
    run.run_plan(plan_d, groups=["D:05"])
    for job in [j for j in plan_d["jobs"] if j["group"] == "D:05"]:
        result = _result(copy, job["key"])
        capacity = world["protocol"]["memory"]["capacity"][job["order"][0]][0]
        assert result["memory"]["initial"]["entries"] == capacity
        assert result["source"]["best_sha256"] == _result(copy, f"S-{job['order'][0]}-s{job['seed']}")["best_sha256"]
    run.run_plan(plan_d, groups=["D:20", "D:15"])
    plan_c = v2_select.plan_c(run, plan_d)
    assert [g["name"] for g in plan_c["groups"]] == [f"C:{m}" for m in REPLAY_METHODS]
    for group in plan_c["groups"]:  # Bilateral: both directions x three seeds per method.
        members = [j for j in plan_c["jobs"] if j["group"] == group["name"]]
        assert len(members) == 6 and {tuple(j["order"]) for j in members} == set(map(tuple, ORDERS))
        for job in members:
            assert job["scope"] == v2_select.pair_selection(run, job["order"])["winner"]["scope"]
    assert 0 <= plan_c["evidence"]["new_fits"] <= 18
    winners = {tuple(o): v2_select.pair_selection(run, o)["winner"] for o in ORDERS}
    for order, winner in winners.items():
        assert target_job(list(order), winner["method"], winner["scope"], .1, 31, "C")["key"] in \
            plan_c["evidence"]["reused_cells"]
    frozen_path = copy["root"] / "selections" / "pair_en2zh.json"
    edited = json.loads(frozen_path.read_text())
    edited["winner"]["score"] += .1
    frozen_path.write_text(json.dumps(edited))
    with pytest.raises(v2_select.SelectionError, match="edited"):
        v2_select.plan_d(run)


def test_selection_rejects_missing_seed_edited_artifact_and_smoke_mixing(world, tmp_path):
    copy = _isolated(world, tmp_path)
    run = campaign(world["protocol"], copy["root"], copy["remote"])
    job = target_job(["en", "zh"], "er", "full", .1, 42, "A")
    path = copy["root"] / "jobs" / job["key"] / "result.json"
    original = path.read_text()
    edited = json.loads(original)
    edited["cells"]["direct"]["en"] = 1.0
    path.write_text(json.dumps(edited))
    with pytest.raises(v2_select.SelectionError, match="edited"):
        v2_select.select_method(run, ["en", "zh"])
    path.write_text(original)
    with run.ledger.transaction() as data:
        data["jobs"][job["key"]]["status"]["backed_up"] = False
    with pytest.raises(v2_select.SelectionError, match="unverified"):
        v2_select.select_method(run, ["en", "zh"])
    with run.ledger.transaction() as data:
        data["jobs"][job["key"]]["status"]["backed_up"] = True
    research = dict(world["protocol"], smoke=False)
    gib = 1024 ** 3
    research_run = campaign(research, copy["root"], copy["remote"],
                            operational=operational(minimum_reserve_bytes=40 * gib, reserve_bytes=40 * gib))
    with pytest.raises(ValueError, match="campaign identity"):
        v2_select.verified_result(research_run, job)  # Smoke ledgers never satisfy research selection.
    with pytest.raises(ValueError, match="40 GiB"):
        campaign(research, copy["root"], copy["remote"])


def test_identity_ignores_group_labels(world):
    run = _open(world)
    a = target_job(["zh", "en"], "derpp", "full", .1, 31, "A:derpp")
    selection = dict(a, group="selection")
    assert v2_select.verified_result(run, selection)["job"]["key"] == a["key"]


# ------------------------------------------------- archive-aware recovery
def test_evicted_completed_run_restores_identical_model_for_inference(world, tmp_path):
    copy = _isolated(world, tmp_path)
    run = campaign(world["protocol"], copy["root"], copy["remote"])
    job = target_job(["zh", "en"], "mbpa_speech", "full", .1, 42, "A")
    record = run.ledger.job(job["key"])
    relative = f"{record['directory']}/stage/best.pt"
    assert not (copy["root"] / relative).exists()
    path = run.verified_local(job["key"], relative)
    checkpoint = read_checkpoint(path)
    assert sha256_file(path) == _result(copy, job["key"])["best_sha256"]
    assert len(checkpoint["memory_state"]["entries"]) == world["protocol"]["memory"]["capacity"]["zh"][1]
    # A corrupted local copy is quarantined and replaced, never loaded.
    path.write_bytes(b"corrupt")
    repaired = run.verified_local(job["key"], relative)
    assert sha256_file(repaired) == _result(copy, job["key"])["best_sha256"]
    with pytest.raises(RecoveryBlocked):
        repaired.write_bytes(b"x")
        run.verified_local(job["key"], relative, repair=False)


def test_missing_archive_blocks_recovery_instead_of_retraining(world, tmp_path):
    copy = _isolated(world, tmp_path)
    run = campaign(world["protocol"], copy["root"], copy["remote"])
    job = target_job(["en", "zh"], "er", "full", .1, 31, "A")
    record = run.ledger.job(job["key"])
    relative = f"{record['directory']}/stage/best.pt"
    origin = record["files"][relative]["archive"]
    (copy["remote"] / "snapshots" / origin["snapshot_id"] / "payload" / origin["path"]).write_bytes(b"bad")
    with pytest.raises(RecoveryBlocked):
        run.verified_local(job["key"], relative)
    report = run.run_plan(world["plan"])
    assert report["ran"] == []  # Archived-complete is not missing work.


def test_training_complete_evaluation_pending_resumes_without_global_refit(world, tmp_path, monkeypatch):
    copy = _isolated(world, tmp_path)
    run = campaign(world["protocol"], copy["root"], copy["remote"], operational=operational(retention_enabled=False))
    job = target_job(["en", "zh"], "mbpa_speech", "added_only", .05, 31, "B:added_only")
    original = type(run)._evaluate

    def crash(self, *args, **kwargs):
        if Path(args[7]).name == "final_nearest_local.json":
            raise RuntimeError("crash during local evaluation")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(type(run), "_evaluate", crash)
    with pytest.raises(RuntimeError, match="local evaluation"):
        run.run_job(job)
    directory = copy["root"] / "jobs" / job["key"]
    last = directory / "stage" / "last.pt"
    before = (last.stat().st_mtime_ns, sha256_file(last))
    assert run.ledger.job(job["key"])["status"]["trained"] and not run.ledger.job(job["key"])["status"]["evaluated"]
    monkeypatch.setattr(type(run), "_evaluate", original)
    calls = []
    import ccspeech.training.loop as loop_module
    real = loop_module.train_stage

    def counting(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append(result["training_stats"]["current_batches"])
        return result
    monkeypatch.setattr(loop_module, "train_stage", counting)
    result = run.run_job(job)
    assert (last.stat().st_mtime_ns, sha256_file(last)) == before  # No further global updates.
    assert calls == [read_checkpoint(last)["training_stats"]["current_batches"]]
    # Matching capacity/scope for the source-local baseline of this branch.
    assert result["memory"]["initial"]["entries"] == world["protocol"]["memory"]["capacity"]["en"][0]
    assert result["updates"]["policy"] == "classifier_only"
    assert set(result["views"]["source"]) == {"direct", "nearest_local", "random_local"}


def test_interrupted_run_resumes_from_verified_remote_resume_snapshot(world, tmp_path, monkeypatch):
    copy = _isolated(world, tmp_path)
    ops = operational(retention_enabled=False, remote_resume_interval_seconds=1e-9)
    run = campaign(world["protocol"], copy["root"], copy["remote"], operational=ops)
    job = target_job(["zh", "en"], "derpp", "decoder_lora", .1, 200, "B:decoder_lora")
    original = type(run).resume_hook

    def crashing_hook(self, spec, directory):
        hook = original(self, spec, directory)

        def wrapped(event, info):
            hook(event, info)
            if event == "epoch_end" and info["epoch"] == 1:
                self.worker.wait()
                raise RuntimeError("host lost after first epoch")
        return wrapped
    monkeypatch.setattr(type(run), "resume_hook", crashing_hook)
    with pytest.raises(RuntimeError, match="host lost"):
        run.run_job(job)
    monkeypatch.setattr(type(run), "resume_hook", original)
    directory = copy["root"] / "jobs" / job["key"]
    for path in (directory / "stage").iterdir():
        path.unlink()  # Local working copies lost with the host.
    fresh = campaign(world["protocol"], copy["root"], copy["remote"], operational=ops)
    fresh.ledger.update_job(job["key"], active=False)
    resumed = fresh.run_job(job)
    reference_dir = tmp_path / "reference"
    reference = campaign(world["protocol"], reference_dir / "campaign", copy["remote"].parent / "ref_remote",
                         operational=operational(retention_enabled=False))
    # Rebuild the same branch uninterrupted from the same source artifacts.
    import shutil
    shutil.copytree(copy["root"] / "jobs" / f"S-zh-s200", reference_dir / "campaign" / "jobs" / "S-zh-s200")
    with reference.ledger.transaction() as data:
        data["jobs"]["S-zh-s200"] = json.loads(json.dumps(fresh.ledger.job("S-zh-s200")))
        data["snapshots"].update({k: v for k, v in fresh.ledger.read()["snapshots"].items()
                                  if v["job_key"] == "S-zh-s200"})
    shutil.copytree(copy["remote"] / "snapshots", reference_dir.parent / "ref_remote" / "snapshots",
                    dirs_exist_ok=True)
    expected = reference.run_job(job)
    first = read_checkpoint(directory / "stage" / "best.pt")["model_state"]
    second = read_checkpoint(reference_dir / "campaign" / "jobs" / job["key"] / "stage" / "best.pt")["model_state"]
    assert all(torch.equal(first[k], second[k]) for k in first)
    assert resumed["training_stats"]["current_presentations"] == expected["training_stats"]["current_presentations"]
    assert resumed["cells"] == expected["cells"]


# ---------------------------------------------------------- guards/deadline
def test_admission_respects_deadline_reserve_and_unmeasured_costs(world, tmp_path):
    copy = _isolated(world, tmp_path)
    job = target_job(["en", "zh"], "er", "added_only", .2, 31, "X")
    tight = campaign(world["protocol"], tmp_path / "tight", copy["remote"], session=session(hours=4.5),
                     operational=operational(estimates_seconds={"target": 3600}))
    with pytest.raises(AdmissionError, match="final reserve"):
        tight.admit_group("X", [job])
    unmeasured = campaign(world["protocol"], copy["root"], copy["remote"], operational=operational(estimates_seconds={}))
    with pytest.raises(AdmissionError, match="pilot"):
        unmeasured.admit_group("X", [job])
    with pytest.raises(AdmissionError):
        campaign(world["protocol"], tmp_path / "nosession", copy["remote"], session=None).admit_group("X", [job])
    with pytest.raises(ValueError, match="original persisted deadline"):
        campaign(world["protocol"], copy["root"], copy["remote"], session=session(hours=48))


def test_final_test_requires_frozen_manifest_and_then_locks_training(world, tmp_path):
    copy = _isolated(world, tmp_path)
    run = campaign(world["protocol"], copy["root"], copy["remote"])
    job = target_job(["zh", "en"], "er", "full", .1, 31, "A:er")
    with pytest.raises(v2_select.SelectionError, match="Freeze"):
        v2_select.final_test(run, job)
    assert not run.ledger.read()["final_test_opened"]
    manifest = v2_select.freeze_report(run)
    assert job["key"] in manifest["runs"]
    outcome = v2_select.final_test(run, job)
    assert outcome["reporting_manifest_hash"] == manifest["content_hash"]
    data = run.ledger.read()
    assert data["final_test_opened"] and data["snapshots"][outcome["test_snapshot"]]["state"] == "verified"
    before = json.dumps(data["jobs"], sort_keys=True)
    with pytest.raises(AdmissionError):
        run.run_plan(world["plan"])
    with pytest.raises(AdmissionError):
        run.run_job(target_job(["en", "zh"], "er", "added_only", .2, 31, "X"))
    with pytest.raises(v2_select.SelectionError):
        v2_select.select_method(run, ["en", "zh"])
    assert not (copy["root"] / "jobs" / "T-en2zh-er-added_only-m20-s31").exists()
    assert json.dumps(run.ledger.read()["jobs"], sort_keys=True) == before


def test_restart_retries_outstanding_backups_before_admission(world, tmp_path):
    copy = _isolated(world, tmp_path)
    run = campaign(world["protocol"], copy["root"], copy["remote"], operational=operational(retention_enabled=False))
    job = target_job(["en", "zh"], "er", "added_only", .1, 31, "X")
    from ccspeech.backup import LocalDirRemote
    run.remote = LocalDirRemote(copy["remote"], fail_after_files=0)
    with pytest.raises(RuntimeError):
        run.run_job(job)
        run.worker.wait()
    assert not run.ledger.job(job["key"])["status"]["backed_up"]
    failing = campaign(world["protocol"], copy["root"], copy["remote"])
    failing.remote = LocalDirRemote(copy["remote"], fail_after_files=0)
    with pytest.raises(AdmissionError, match="still fails"):
        failing.run_plan(world["plan"])  # Fresh process, persisted failure still blocks.
    healthy = campaign(world["protocol"], copy["root"], copy["remote"])
    report = healthy.run_plan(world["plan"])
    assert report["ran"] == [] and report["recovered_backups"]["republished"]
    assert healthy.ledger.job(job["key"])["status"]["backed_up"]


def test_preflight_on_synthetic_release_and_plan(world):
    result = preflight(world["protocol"], world["plan"])
    assert result["sparse_triggers"] == {"en2zh": 3, "zh2en": 2}
    assert result["test_labels_read"] is False
    assert result["plan"]["groups"]["S"] == 6 and len(result["job_identities"]) == 39
    edited = json.loads(json.dumps(world["plan"]))
    edited["jobs"][0]["lr"] = 1.0
    with pytest.raises(ValueError):
        preflight(world["protocol"], edited)


def test_source_fan_out_requires_exact_source_identity(world, tmp_path):
    copy = _isolated(world, tmp_path)
    changed = json.loads(json.dumps(world["protocol"]))
    changed["profiles"]["en"]["lr"] = .001  # A different source recipe.
    from ccspeech.training.config import canonical_hash
    from ccspeech.training.v2_protocol import resolved_identity
    changed["protocol_hash"] = canonical_hash(resolved_identity(changed))
    with pytest.raises(ValueError, match="different resolved protocol"):
        campaign(changed, copy["root"], copy["remote"])
    (copy["root"] / "control" / "protocol.json").unlink()  # Defense in depth below the root binding.
    run = campaign(changed, copy["root"], copy["remote"])
    job = target_job(["en", "zh"], "er", "added_only", .2, 31, "X")
    with pytest.raises(DependencyError, match="identity"):
        run.source_artifacts(job)
    with pytest.raises(RecoveryBlocked):
        run.is_complete(source_job("en", 31))  # Never silently retrained under a new identity.
    assert not (copy["root"] / "jobs" / job["key"]).exists()
    # The Mandarin source recipe is unchanged and still fans out.
    assert run.source_artifacts(target_job(["zh", "en"], "er", "added_only", .2, 31, "X"))["key"] == "S-zh-s31"


def test_admission_uses_conservative_end_to_end_costs(world):
    run = _open(world, operational=operational(estimates_seconds={"target": 600}))
    job = target_job(["en", "zh"], "er", "full", .1, 31, "A:er")
    record = run.ledger.job(job["key"])
    assert record["end_to_end_seconds"] >= record["compute_seconds"] > 0
    assert run.estimate_seconds(job) == 600  # Pilot maximum is not replaced by a faster observation.
    measured_only = _open(world, operational=operational(estimates_seconds={}))
    upload = run.ledger.snapshot(record["completion_snapshot"])["publish_seconds"]
    assert measured_only.estimate_seconds(job) >= record["end_to_end_seconds"] + upload


def test_direct_run_job_cannot_bypass_persisted_failed_backup(world, tmp_path):
    copy = _isolated(world, tmp_path)
    from ccspeech.backup import LocalDirRemote
    first = campaign(world["protocol"], copy["root"], copy["remote"], operational=operational(retention_enabled=False))
    first.remote = LocalDirRemote(copy["remote"], fail_after_files=0)
    first.worker._publish = first._publish
    job = target_job(["zh", "en"], "er", "added_only", .1, 42, "X")
    first.run_job(job)
    with pytest.raises(RuntimeError):
        first.worker.wait()
    failed = [k for k, v in first.ledger.read()["snapshots"].items() if v["state"] == "failed"]
    assert failed
    # New process (fresh worker) with a still-failing remote: the direct entry
    # point recovers first and blocks before any training call.
    import ccspeech.training.loop as loop_module
    calls = []
    real = loop_module.train_stage
    loop_module.train_stage = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        restarted = campaign(world["protocol"], copy["root"], copy["remote"])
        restarted.remote = LocalDirRemote(copy["remote"], fail_after_files=0)
        with pytest.raises(AdmissionError, match="still fails"):
            restarted.run_job(target_job(["en", "zh"], "er", "added_only", .1, 42, "X"))
        assert calls == []
        healthy = campaign(world["protocol"], copy["root"], copy["remote"])
        healthy.run_job(job)  # Already trained: only the archive is completed.
        assert calls == [] and healthy.ledger.job(job["key"])["status"]["backed_up"]
    finally:
        loop_module.train_stage = real


def test_fresh_root_bootstrap_recovers_control_state_without_retraining(world, tmp_path):
    copy = _isolated(world, tmp_path)
    original = json.loads((copy["root"] / "control" / "session.json").read_text())
    fresh_root = tmp_path / "fresh"
    from ccspeech.backup import LocalDirRemote
    from ccspeech.training.v2_runner import Campaign
    import ccspeech.training.loop as loop_module
    calls = []
    real = loop_module.train_stage
    loop_module.train_stage = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        run = Campaign.bootstrap(world["protocol"], fresh_root, remote=LocalDirRemote(copy["remote"]),
                                 operational=operational())
        assert run.session == original  # Original deadline preserved, not reset.
        assert run.status()["jobs"] == {"trained": 39, "evaluated": 39, "backed_up": 39}
        report = run.run_plan(world["plan"])
        assert report["ran"] == [] and len(report["skipped_complete"]) == 39 and calls == []
        # Dependencies come back from verified archives on demand.
        job = target_job(["en", "zh"], "er", "encoder_lora", .1, 31, "X")
        source = run.source_artifacts(job)
        assert sha256_file(source["best"]) == _result(world, "S-en-s31")["best_sha256"]
        result = run.run_job(job)
        assert result["source"]["best_sha256"] == _result(world, "S-en-s31")["best_sha256"]
        assert len(calls) == 1
    finally:
        loop_module.train_stage = real
    with pytest.raises(Exception, match="existing local ledger"):
        Campaign.bootstrap(world["protocol"], fresh_root, remote=LocalDirRemote(copy["remote"]))


def test_pilot_source_to_target_fan_out_stays_isolated(world, tmp_path):
    from v2_fixtures import smoke_contract, TINY_MODEL
    from ccspeech.training.config import canonical_hash
    from ccspeech.training.v2_protocol import resolve_protocol, resolved_identity
    hashes = {split: world["protocol"]["data"]["manifest_sha256"][split] for split in ("train", "validation")}
    pilot = resolve_protocol(smoke_contract(hashes), data_root=str(world["data"]), smoke=True, pilot=True,
                             runtime={"device": "cpu", "num_threads": 1, "max_steps_per_stage": 4})
    pilot["model"] = json.loads(json.dumps(TINY_MODEL))
    pilot["max_length"] = 64
    pilot["protocol_hash"] = canonical_hash(resolved_identity(pilot))
    run = campaign(pilot, tmp_path / "pilot", tmp_path / "pilot_remote", session=session())
    assert run.campaign_id.endswith("_pilot")
    source = run.run_job(source_job("en", 31))
    assert source["pilot"] and not source["source_coverage"]["complete"]
    assert source["source_coverage"]["observed_windows"] == 8 < source["source_coverage"]["train_windows"]
    target = run.run_job(target_job(["en", "zh"], "mbpa_speech", "full", .1, 31, "P"))
    assert target["pilot"] and target["source"]["best_sha256"] == source["best_sha256"]
    with pytest.raises(v2_select.SelectionError, match="Pilot"):
        v2_select.verified_result(run, target_job(["en", "zh"], "mbpa_speech", "full", .1, 31, "P"))
    with pytest.raises(v2_select.SelectionError):
        v2_select.select_method(run, ["en", "zh"])
    # Research campaigns never see pilot artifacts (different campaign identity).
    research = _open(world)
    assert research.ledger.job("T-en2zh-mbpa_speech-full-m10-s31")["identity"] != target["identity"] or \
        not research.verified_result(target_job(["en", "zh"], "mbpa_speech", "full", .1, 31, "A")).get("pilot")


def test_admit_group_itself_refuses_persisted_unresolved_backup(world, tmp_path):
    copy = _isolated(world, tmp_path)
    run = campaign(world["protocol"], copy["root"], copy["remote"])
    some = sorted(run.ledger.read()["snapshots"])[0]
    with run.ledger.transaction() as data:
        data["snapshots"][some]["state"] = "failed"
    restarted = campaign(world["protocol"], copy["root"], copy["remote"])
    with pytest.raises(AdmissionError, match="unresolved"):
        restarted.admit_group("X", [target_job(["en", "zh"], "er", "added_only", .2, 31, "X")])


def test_amended_campaign_selects_among_er_derpp_smart_per_order(world, tmp_path):
    from v2_fixtures import smoke_contract, TINY_MODEL
    from ccspeech.training.config import canonical_hash
    from ccspeech.training.v2_protocol import resolve_protocol, resolved_identity
    amendment = json.loads((Path(__file__).resolve().parents[1]
                            / "configs/protocols/speech_vast_v2_r4_amendment1.json").read_text())
    hashes = {split: world["protocol"]["data"]["manifest_sha256"][split] for split in ("train", "validation")}
    protocol = resolve_protocol(smoke_contract(hashes), data_root=str(world["data"]), smoke=True, amendment=amendment,
                                runtime={"device": "cpu", "num_threads": 1})
    protocol["model"] = json.loads(json.dumps(TINY_MODEL))
    protocol["max_length"] = 64
    protocol["evaluation"]["bootstrap_samples"] = 20
    protocol["protocol_hash"] = canonical_hash(resolved_identity(protocol))
    run = campaign(protocol, tmp_path / "amended", tmp_path / "amended_remote", session=session())
    plan = core_plan(protocol)
    report = run.run_plan(plan)
    assert len(report["ran"]) == 33 and "A:mbpa_speech" not in report["completed_groups"]
    for order in ORDERS:
        selection = v2_select.select_method(run, order)
        assert [c["method"] for c in selection["candidates"]] == ["er", "derpp", "smart_replay_adaptive"]
        assert all(len(c["cells"]) == 6 for c in selection["candidates"])
        assert selection["amendment"] == "r4_amendment1_mbpa_deferred_20261130"
    plan_b = v2_select.plan_b(run)
    assert len(plan_b["jobs"]) == 24 and all(j["method"] != "mbpa_speech" for j in plan_b["jobs"])
    # Same source identity as the unamended campaign: weights are reusable evidence.
    assert run.ledger.job("S-en-s31")["identity"] == _open(world).ledger.job("S-en-s31")["identity"]
