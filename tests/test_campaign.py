"""Speech campaign coverage, immutable plans and measured-cost queue behavior."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from ccspeech.training.budgets import fraction_capacity
from ccspeech.training.campaign import (
    DATASET_CONTRACT, TRAIN_WINDOWS, build_campaign, campaign_status, load_campaign,
    run_campaign, validate_timings, write_campaign,
)
from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.suites import run_name


def spec():
    return {"schema_version": 1, "phase": "speech", "seeds": [42, 43, 44]}


@pytest.fixture(autouse=True)
def ample_synthetic_disk(monkeypatch):
    monkeypatch.setattr("ccspeech.training.campaign.shutil.disk_usage",
                        lambda path: SimpleNamespace(free=2 * 1024**4))


def timing(plan, seconds=1.):
    return {"schema_version": 1, "measurement_provenance": "Synthetic test timings only",
            "safety_factor": 1.5,
            "comparison_seconds": {g["comparison"]: seconds for g in plan["comparisons"]}}


def fake_runner(calls, advance=None, fail=None):
    def run(config, *, output_root, resume):
        assert resume is True
        calls.append((config["method"], config["seed"], tuple(config["domains"])))
        if fail and fail(config):
            raise RuntimeError("synthetic failure")
        destination = output_root / run_name(config)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "result.json").write_text(json.dumps({
            "config_hash": canonical_hash(semantic_config(config)), "smoke": False}))
        if advance:
            advance()
        return destination
    return run


def test_campaign_has_teacher_comparisons_three_seeds_and_unique_references():
    configs, groups = build_campaign(spec())
    assert len(configs) == 144
    assert dict(Counter(g["priority"] for g in groups)) == {0: 2, 1: 3, 2: 5, 3: 1, 4: 3, 5: 9, 6: 2}
    assert sum(len(g["indices"]) for g in groups) == len(configs)
    assert len({canonical_hash(semantic_config(c)) for c in configs}) == len(configs)
    for group in groups:
        rows = [configs[i] for i in group["indices"]]
        assert {c["seed"] for c in rows} == {42, 43, 44}
        if group["priority"] == 0:
            assert len(rows) == 3
            assert {c["method"] for c in rows} <= {"joint", "separate"}
            assert all(c["memory"]["capacity"] == 0 and "capacity_fraction" not in c["memory"] for c in rows)
        else:
            assert len(rows) == 6
            assert [c["seed"] for c in rows] == [42, 42, 43, 43, 44, 44]
            assert {tuple(c["domains"]) for c in rows} == {("en", "zh"), ("zh", "en")}
        assert all(c["data"]["speech_dir"] == "processed/speech_v3" for c in rows)
        assert all(not c["runtime"].get("smoke") for c in rows)
    assert {configs[g["indices"][0]]["updates"].get("placement") for g in groups
            if g["comparison"].startswith("placement_")} == {"early", "late"}


def test_fraction_sweep_has_explicit_source_denominator_and_constant_replay_batch():
    configs, _ = build_campaign(spec())
    expected = {"en": {.05: 17, .1: 33, .15: 49, .2: 65},
                "zh": {.05: 19, .1: 38, .15: 56, .2: 75}}
    for config in configs:
        if "capacity_fraction" not in config["memory"]:
            continue
        memory, source = config["memory"], config["domains"][0]
        assert memory["capacity_fraction_denominator"] == "source_training_windows"
        assert memory["capacity_resolved_source_count"] == TRAIN_WINDOWS[source]
        assert memory["capacity"] == expected[source][memory["capacity_fraction"]]
        assert memory["capacity"] == fraction_capacity(memory["capacity_fraction"], TRAIN_WINDOWS[source])
        assert memory["replay_batch_size"] == 2
    for method in ("er", "derpp", "smart_er"):
        fractions = {c["memory"]["capacity_fraction"] for c in configs
                     if c["method"] == method and c["updates"]["policy"] == "full"}
        assert fractions == {.05, .1, .15, .2}


def test_mcivoice_campaign_uses_common_multimodal_model_and_explicit_adapter_sites(tmp_path):
    mcivoice_spec = json.loads((Path(__file__).parents[1] /
                               "configs/campaigns/speech_mcivoice_priority.json").read_text())
    configs, groups = build_campaign(mcivoice_spec)
    assert len(configs) == 162
    assert len(groups) == 28
    assert Counter(g["priority"] for g in groups)[2] == 8
    assert all(c["model"] == configs[0]["model"] for c in configs)
    assert all(c["model"]["architecture"] == "mcivoice_caf" for c in configs)
    for group in groups:
        rows = [configs[i] for i in group["indices"]]
        assert {c["seed"] for c in rows} == {42, 43, 44}
        assert len(rows) == (3 if group["priority"] == 0 else 6)
    module_configs = [configs[g["indices"][0]] for g in groups
                      if g["priority"] == 2 and not g["comparison"].startswith("placement_")]
    assert {(c["updates"]["policy"], c["updates"].get("scope")) for c in module_configs} == {
        ("classifier_only", None), ("encoder_lora_only", "encoder"),
        ("lora_classifier", "encoder"), ("lora_classifier", "decoder"),
        ("lora_classifier", "both"), ("lora_classifier", "decoder_cross_attention"),
    }
    write_campaign(mcivoice_spec, tmp_path)
    assert load_campaign(tmp_path / "plan.json")[1] == configs


@pytest.mark.parametrize("change", [
    {"model": {"architecture": "unknown"}},
    {"updates": {"scope": "decoder"}},
    {"model": {"architecture": "mcivoice_caf", "enc_use_layers": 0}},
    {"model": {"architecture": "mcivoice_caf", "prompt_prefix_style": "native"}},
])
def test_campaign_rejects_invalid_architecture_and_scope(change):
    with pytest.raises(ValueError):
        build_campaign({**spec(), "overrides": change})


@pytest.mark.parametrize("change", [
    {"phase": "text"}, {"seeds": [42]}, {"seeds": [42, 42, 44]},
    {"overrides": {"runtime": {"smoke": True}}},
    {"overrides": {"data": {"speech_dir": "processed/speech_v2"}}},
])
def test_campaign_rejects_incomplete_seed_or_changed_protocol(change):
    with pytest.raises(ValueError):
        build_campaign({**spec(), **change})


def test_plan_is_relocatable_but_not_silently_rewritable(tmp_path):
    plan = write_campaign(spec(), tmp_path)
    assert len(load_campaign(tmp_path / "plan.json")[1]) == 144
    assert write_campaign(spec(), tmp_path) == plan
    changed = {**spec(), "overrides": {"training": {"lr": 1e-5}}}
    with pytest.raises(FileExistsError):
        write_campaign(changed, tmp_path)
    config = json.loads((tmp_path / "0006.json").read_text())
    config["seed"] = 100
    (tmp_path / "0006.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="changed"):
        load_campaign(tmp_path / "plan.json")


def test_plan_rejects_modified_priority_and_path(tmp_path):
    plan = write_campaign(spec(), tmp_path)
    plan["runs"][0]["priority"] = 5
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="ordering"):
        load_campaign(tmp_path / "plan.json")
    plan["runs"][0]["config"] = "../outside.json"
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Unsafe"):
        load_campaign(tmp_path / "plan.json")


def test_queue_requires_measurements_and_whole_comparison_budget(tmp_path):
    plan = write_campaign(spec(), tmp_path / "plan")
    calls = []
    estimates = timing(plan)
    estimates["comparison_seconds"] = {}
    state = run_campaign(tmp_path / "plan/plan.json", through_priority=1, timings=estimates,
                         output_root=tmp_path / "runs", runner=fake_runner(calls), clock=lambda: 100.)
    assert state["stop_reason"] == "measurement_required"
    assert not calls
    estimates = timing(plan, 100_000.)
    state = run_campaign(tmp_path / "plan/plan.json", through_priority=1, timings=estimates,
                         output_root=tmp_path / "runs", runner=fake_runner(calls), clock=lambda: 110.)
    assert state["stop_reason"] == "insufficient_time_for_complete_comparison"
    assert state["deadline_unix"] == 100. + 48 * 3600
    assert not calls


def test_queue_resumes_and_finishes_three_seed_groups_before_lower_priority(tmp_path):
    plan = write_campaign(spec(), tmp_path / "plan")
    calls = []
    run = fake_runner(calls)
    first = run_campaign(tmp_path / "plan/plan.json", through_priority=0, timings=timing(plan),
                         output_root=tmp_path / "runs", runner=run, clock=lambda: 100.)
    assert first["stop_reason"] == "requested_priority_complete"
    assert len(calls) == 6
    assert [r[0] for r in calls] == ["separate"] * 3 + ["joint"] * 3
    second = run_campaign(tmp_path / "plan/plan.json", through_priority=1, timings=timing(plan),
                          output_root=tmp_path / "runs", runner=run, clock=lambda: 200.)
    assert second["deadline_unix"] == first["deadline_unix"]
    assert len(calls) == 24
    assert [r[0] for r in calls[6:]] == ["sequential"] * 6 + ["er"] * 6 + ["derpp"] * 6
    assert sum(r["status"] == "complete" for r in second["records"].values()) == 24
    with pytest.raises(ValueError, match="deadline"):
        run_campaign(tmp_path / "plan/plan.json", through_priority=1, timings=timing(plan),
                     output_root=tmp_path / "runs", runner=run, hours=72, clock=lambda: 200.)


def test_failed_run_stops_lower_priority_and_can_resume(tmp_path):
    plan = write_campaign(spec(), tmp_path / "plan")
    calls = []
    with pytest.raises(RuntimeError, match="synthetic failure"):
        run_campaign(tmp_path / "plan/plan.json", through_priority=1, timings=timing(plan),
                     output_root=tmp_path / "runs", runner=fake_runner(calls, fail=lambda c: c["seed"] == 43),
                     clock=lambda: 100.)
    state = json.loads((tmp_path / "plan/campaign_state.json").read_text())
    assert state["status"] == "failed"
    assert len(calls) == 2
    resumed = run_campaign(tmp_path / "plan/plan.json", through_priority=0, timings=timing(plan),
                           output_root=tmp_path / "runs", runner=fake_runner(calls), clock=lambda: 200.)
    assert len(calls) == 7  # One failed attempt plus six completed reference configs.
    assert all(r["status"] == "complete" for r in resumed["records"].values())


def test_deleted_result_is_retried_but_corrupted_identity_rejected(tmp_path):
    plan = write_campaign(spec(), tmp_path / "plan")
    calls = []
    kwargs = dict(through_priority=0, timings=timing(plan), output_root=tmp_path / "runs",
                  runner=fake_runner(calls), clock=lambda: 100.)
    state = run_campaign(tmp_path / "plan/plan.json", **kwargs)
    result = tmp_path / "runs" / state["records"]["0"]["result_path"] / "result.json"
    result.unlink()
    status = campaign_status(tmp_path / "plan/plan.json")
    assert status["comparisons"][0]["complete"] == 2
    assert status["comparisons"][0]["missing_results"] == 1
    run_campaign(tmp_path / "plan/plan.json", **kwargs)
    assert len(calls) == 7
    result.write_text('{"config_hash": "wrong"}')
    with pytest.raises(ValueError, match="identity"):
        run_campaign(tmp_path / "plan/plan.json", **kwargs)
    with pytest.raises(ValueError, match="planned full"):
        campaign_status(tmp_path / "plan/plan.json")


def test_first_production_launch_and_resume_pin_dataset_manifests(tmp_path, monkeypatch):
    plan = write_campaign(spec(), tmp_path / "plan")
    calls, fingerprints = [], [dict(DATASET_CONTRACT["manifest_sha256"])]
    fingerprints[0]["processed/speech_v3/train.csv"] = "changed-but-same-row-count"
    engine = SimpleNamespace(data_fingerprint=lambda config: fingerprints[0],
                             run_experiment=fake_runner(calls))
    monkeypatch.setitem(sys.modules, "ccspeech.training.engine", engine)
    kwargs = dict(through_priority=0, timings=timing(plan), output_root=tmp_path / "runs", clock=lambda: 100.)
    with pytest.raises(ValueError, match="pinned v3"):
        run_campaign(tmp_path / "plan/plan.json", **kwargs)
    assert not calls
    fingerprints[0] = dict(DATASET_CONTRACT["manifest_sha256"])
    # Record data hashes too, as the real production engine does.
    inner = fake_runner(calls)
    def complete(config, **options):
        root = inner(config, **options)
        path = root / "result.json"
        result = json.loads(path.read_text())
        result["data_fingerprint"] = fingerprints[0]
        path.write_text(json.dumps(result))
        return root
    engine.run_experiment = complete
    run_campaign(tmp_path / "plan/plan.json", **kwargs)
    assert len(calls) == 6
    fingerprints[0] = {**fingerprints[0], "processed/speech_v3/validation.csv": "changed"}
    with pytest.raises(ValueError, match="pinned v3"):
        run_campaign(tmp_path / "plan/plan.json", **kwargs)
    assert len(calls) == 6


def test_low_disk_prevents_job_admission(tmp_path, monkeypatch):
    plan = write_campaign(spec(), tmp_path / "plan")
    calls = []
    monkeypatch.setattr("ccspeech.training.campaign.shutil.disk_usage",
                        lambda path: SimpleNamespace(free=19 * 1024**3))
    state = run_campaign(tmp_path / "plan/plan.json", through_priority=0, timings=timing(plan),
                         output_root=tmp_path / "runs", runner=fake_runner(calls), clock=lambda: 100.)
    assert state["stop_reason"] == "insufficient_free_disk"
    assert state["min_free_gb"] == 20
    assert not calls


def test_status_rejects_state_from_another_plan(tmp_path):
    plan = write_campaign(spec(), tmp_path / "plan")
    run_campaign(tmp_path / "plan/plan.json", through_priority=0, timings=timing(plan),
                 output_root=tmp_path / "runs", runner=fake_runner([]), clock=lambda: 100.)
    path = tmp_path / "plan/campaign_state.json"
    state = json.loads(path.read_text())
    state["contract"]["plan_hash"] = "another-plan"
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="another campaign"):
        campaign_status(tmp_path / "plan/plan.json")


def test_underestimated_runtime_stops_between_jobs_without_shortening_runs(tmp_path):
    plan = write_campaign(spec(), tmp_path / "plan")
    current = [0.]
    calls = []
    def advance():
        current[0] += 1800.
    state = run_campaign(tmp_path / "plan/plan.json", through_priority=1, timings=timing(plan, 100.),
                         output_root=tmp_path / "runs", runner=fake_runner(calls, advance),
                         clock=lambda: current[0], hours=1, reserve_hours=0)
    assert state["stop_reason"] == "deadline_before_next_job"
    assert len(calls) == 2
    assert len(state["records"]) == 2


@pytest.mark.parametrize("bad", [None, 0, -1, True, float("nan"), float("inf")])
def test_timing_validation_rejects_placeholder_or_nonpositive_values(bad):
    with pytest.raises(ValueError):
        validate_timings({"schema_version": 1, "measurement_provenance": "measured",
                          "comparison_seconds": {"reference_joint": bad}})
