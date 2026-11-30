"""Staged selection uses complete validation evidence and freezes descendants."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from ccspeech.training.campaign import DATASET_CONTRACT, load_campaign, run_campaign
from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.staged import (
    CRITERION, EXPECTED_RECORDS, VALIDATION_PARTICIPANTS, build_staged,
    select_artifact, start_session, write_selection, write_staged_plan,
)
from ccspeech.training.suites import run_name


@pytest.fixture
def spec():
    return json.loads((Path(__file__).parents[1] / "configs/campaigns/speech_staged.json").read_text())


def fake_results(plan_path, root, scores=None):
    """Synthetic aggregate evidence only; never represents a real GPU run."""
    plan, configs = load_campaign(plan_path)
    outputs = []
    for entry, config in zip(plan["runs"], configs):
        score = (scores or {}).get(entry["comparison"], {
            "core_er": .62, "core_derpp": .70, "core_smart_er": .65,
            "scope_head": .72, "scope_encoder": .76, "scope_decoder": .74, "scope_both": .75,
            "confirm_er": .79, "confirm_smart_er": .77,
        }.get(entry["comparison"], .60))
        final = {"selection_score": score, "domains": {domain: {"metrics": {
            "evaluation_unit": "participant", "accuracy": score, "n": VALIDATION_PARTICIPANTS[domain],
        }} for domain in ("en", "zh")}}
        common = {"schema_version": 1, "config": config, "config_hash": canonical_hash(semantic_config(config)),
                  "data_fingerprint": DATASET_CONTRACT["manifest_sha256"]}
        result = {**deepcopy(common), "smoke": False, "validation": {"final": final}}
        metadata = {**deepcopy(common), "records": EXPECTED_RECORDS,
                    "model": {"architecture": "mcivoice_caf", "pretrained": True,
                    "name": config["model"]["name"], "num_classes": 2,
                    "requested_revision": config["model"]["revision"]}}
        path = root / run_name(config)
        path.mkdir(parents=True, exist_ok=True)
        (path / "result.json").write_text(json.dumps(result))
        (path / "run.json").write_text(json.dumps(metadata))
        outputs.append(path)
    return outputs


def core(spec, tmp_path):
    folder = tmp_path / "core"
    write_staged_plan(spec, "core", folder)
    root = tmp_path / "runs"
    fake_results(folder / "plan.json", root)
    selection_path = tmp_path / "method.json"
    artifact = write_selection([folder / "plan.json"], root, "method", selection_path)
    return folder / "plan.json", root, selection_path, artifact


def test_core_has_three_seeds_both_orders_and_matched_replay(spec, tmp_path):
    plan = write_staged_plan(spec, "core", tmp_path)
    _, configs = load_campaign(tmp_path / "plan.json")
    assert plan["count"] == 30 and len(plan["comparisons"]) == 6
    assert sum(c["method"] in {"joint", "separate"} for c in configs) == 6
    for group in plan["comparisons"]:
        rows = [configs[i] for i in group["indices"]]
        assert {c["seed"] for c in rows} == {42, 43, 44}
        assert len(rows) == (3 if group["priority"] == 0 else 6)
        if group["priority"] != 0:
            assert {tuple(c["domains"]) for c in rows} == {("en", "zh"), ("zh", "en")}
    for config in configs:
        assert config["memory"]["total_replay_presentations_per_update"] == 4
        assert config["memory"]["replay_microbatch_size"] == 2
        assert config["protocol"]["replay_comparison"] == "matched_presentations_v1"
        if config["method"] in {"er", "smart_er"}:
            assert config["memory"]["replay_batch_size"] == 4
        elif config["method"] == "derpp":
            assert config["memory"]["replay_batch_size"] == 2


def test_full_staged_search_confirms_joint_pair_then_only_sweeps_winner(spec, tmp_path):
    core_path, root, method_path, method = core(spec, tmp_path)
    assert method["winner"]["method"] == "derpp"
    assert len(method["validated_runs"]) == 30
    assert method["criterion"] == CRITERION
    assert all(len(c["validation_cells"]) == 12 for c in method["candidates"])
    assert write_selection([core_path], root, "method", method_path) == method
    scopes = tmp_path / "scopes"
    plan = write_staged_plan(spec, "scopes", scopes, method_path)
    assert plan["count"] == 24
    fake_results(scopes / "plan.json", root)
    scope_path = tmp_path / "scope.json"
    scope = write_selection([scopes / "plan.json", core_path], root, "scope", scope_path)
    assert len(scope["candidates"]) == 5
    assert scope["winner"]["updates"]["scope"] == "encoder"
    confirm = tmp_path / "confirm"
    assert write_staged_plan(spec, "confirm", confirm, scope_path)["count"] == 12
    fake_results(confirm / "plan.json", root)
    pair_path = tmp_path / "pair.json"
    pair = write_selection([core_path, scopes / "plan.json", confirm / "plan.json"], root, "pair", pair_path)
    # Confirmation can change the method; never independently compose winners.
    assert pair["winner"]["method"] == "er"
    assert pair["winner"]["updates"]["scope"] == "encoder"
    assert len(pair["validated_runs"]) == 66
    assert len(pair["candidates"]) == 9
    budgets = tmp_path / "budgets"
    assert write_staged_plan(spec, "budgets", budgets, pair_path)["count"] == 18
    _, configs = load_campaign(budgets / "plan.json")
    assert {c["method"] for c in configs} == {"er"}
    assert {c["updates"]["scope"] for c in configs} == {"encoder"}
    assert {c["memory"]["capacity_fraction"] for c in configs} == {.05, .15, .20}
    assert all(c["memory"]["replay_batch_size"] == 4 for c in configs)
    # Generated plans execute portably; new selections still need their evidence.
    shutil.rmtree(root)
    assert len(load_campaign(budgets / "plan.json")[1]) == 18
    with pytest.raises(ValueError, match="complete"):
        write_staged_plan(spec, "budgets", tmp_path / "another", pair_path)


def test_full_scope_winner_produces_explicit_empty_confirmation_plan(spec, tmp_path):
    core_path, root, method_path, _ = core(spec, tmp_path)
    scopes = tmp_path / "scopes"
    write_staged_plan(spec, "scopes", scopes, method_path)
    fake_results(scopes / "plan.json", root, {f"scope_{s}": .5 for s in ("head", "encoder", "decoder", "both")})
    selection_path = tmp_path / "scope.json"
    scope = write_selection([core_path, scopes / "plan.json"], root, "scope", selection_path)
    assert scope["winner"]["updates"]["policy"] == "full"
    confirm = tmp_path / "confirm"
    assert write_staged_plan(spec, "confirm", confirm, selection_path)["count"] == 0
    state = run_campaign(confirm / "plan.json", through_priority=3,
        timings={"schema_version": 1, "measurement_provenance": "No new jobs; prior full-scope rows reused",
                 "comparison_seconds": {}}, output_root=root, hours=1, reserve_hours=0)
    assert state["stop_reason"] == "all_priorities_complete"
    pair = select_artifact([core_path, scopes / "plan.json", confirm / "plan.json"], root, "pair")
    assert pair["winner"]["method"] == "derpp"
    assert len(pair["validated_runs"]) == 54


@pytest.mark.parametrize("problem", ["missing_reference", "missing_seed", "smoke", "data", "config",
    "schema", "metadata", "missing_metadata", "record_counts", "resolved_revision", "nan", "window_unit", "population", "selection_score", "test_exists"])
def test_selection_rejects_incomplete_or_incomparable_evidence(spec, tmp_path, problem, monkeypatch):
    plan_path = tmp_path / "core/plan.json"
    write_staged_plan(spec, "core", plan_path.parent)
    root = tmp_path / "runs"
    paths = fake_results(plan_path, root)
    path = paths[6] / "result.json"
    result = json.loads(path.read_text())
    if problem == "missing_reference":
        (paths[0] / "result.json").unlink()
    elif problem == "missing_seed":
        (paths[-1] / "result.json").unlink()
    elif problem == "smoke":
        result["smoke"] = True
    elif problem == "data":
        result["data_fingerprint"] = {"changed": "hash"}
    elif problem == "config":
        result["config"]["training"]["lr"] = .9
    elif problem == "schema":
        result["schema_version"] = 9
    elif problem == "metadata":
        metadata = json.loads((paths[6] / "run.json").read_text())
        metadata["model"]["architecture"] = "encoder_classifier"
        (paths[6] / "run.json").write_text(json.dumps(metadata))
    elif problem == "missing_metadata":
        (paths[6] / "run.json").unlink()
    elif problem in {"record_counts", "resolved_revision"}:
        metadata = json.loads((paths[6] / "run.json").read_text())
        if problem == "record_counts":
            metadata["records"]["validation"]["en"] = 1
        else:
            metadata["model"]["resolved_revision"] = "another-checkpoint"
        (paths[6] / "run.json").write_text(json.dumps(metadata))
    elif problem == "nan":
        result["validation"]["final"]["domains"]["en"]["metrics"]["accuracy"] = float("nan")
    elif problem == "window_unit":
        result["validation"]["final"]["domains"]["en"]["metrics"]["evaluation_unit"] = "window"
    elif problem == "population":
        result["validation"]["final"]["domains"]["en"]["metrics"]["n"] = 11
    elif problem == "selection_score":
        result["validation"]["final"]["selection_score"] = .99
    elif problem == "test_exists":
        (paths[6] / "test.json").write_text('Do not read this locked test content')
        original = Path.read_text
        def guarded(file, *args, **kwargs):
            assert file.name != "test.json", "Selection attempted to read test report content"
            return original(file, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", guarded)
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        select_artifact([plan_path], root, "method")


def test_selection_rejects_missing_plan_duplicate_plan_and_changed_protocol(spec, tmp_path):
    core_path, root, method_path, _ = core(spec, tmp_path)
    with pytest.raises(ValueError, match="exactly"):
        select_artifact([core_path], root, "scope")
    with pytest.raises(ValueError, match="distinct"):
        select_artifact([core_path, core_path], root, "method")
    modified = deepcopy(spec)
    modified["overrides"]["training"]["lr"] = 9e-5
    with pytest.raises(ValueError, match="protocol"):
        write_staged_plan(modified, "scopes", tmp_path / "scopes", method_path)
    with pytest.raises(ValueError, match="stage"):
        select_artifact([core_path], root, "test")


def test_frozen_selection_and_source_hashes_cannot_be_silently_replaced(spec, tmp_path):
    core_path, root, method_path, artifact = core(spec, tmp_path)
    tampered = deepcopy(artifact)
    tampered["winner"]["method"] = "smart_er"
    tampered["content_hash"] = canonical_hash({k: v for k, v in tampered.items() if k != "content_hash"})
    method_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="ranking"):
        write_staged_plan(spec, "scopes", tmp_path / "bad", method_path)
    method_path.write_text(json.dumps(artifact))
    # Even a score-neutral edit to a source result invalidates its locked hash.
    result_path = Path(artifact["validated_runs"][0]["result_path"])
    result = json.loads(result_path.read_text())
    result["extra_note"] = "changed after selection"
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="evidence changed"):
        write_staged_plan(spec, "scopes", tmp_path / "bad", method_path)
    with pytest.raises(FileExistsError):
        write_selection([core_path], root, "method", method_path)


def test_ties_follow_declared_method_and_scope_preferences(spec, tmp_path):
    plan_path = tmp_path / "core/plan.json"
    write_staged_plan(spec, "core", plan_path.parent)
    root = tmp_path / "runs"
    fake_results(plan_path, root, {"core_er": .7, "core_derpp": .7, "core_smart_er": .7})
    method_path = tmp_path / "method.json"
    assert write_selection([plan_path], root, "method", method_path)["winner"]["method"] == "er"
    scopes = tmp_path / "scopes"
    write_staged_plan(spec, "scopes", scopes, method_path)
    fake_results(scopes / "plan.json", root, {f"scope_{s}": .7 for s in ("head", "encoder", "decoder", "both")})
    winner = select_artifact([plan_path, scopes / "plan.json"], root, "scope")["winner"]
    assert winner["updates"]["policy"] == "classifier_only"


@pytest.mark.parametrize("change", [
    {"seeds": [42, 43]}, {"design": "other"},
    {"overrides": {"runtime": {"smoke": True}}},
    {"overrides": {"memory": {"total_replay_presentations_per_update": 8}}},
])
def test_invalid_staged_spec_is_rejected(spec, change):
    from ccspeech.training.config import merge_config
    with pytest.raises(ValueError):
        build_staged(merge_config(spec, change))


def test_bare_winner_cannot_create_followup_plan(spec, tmp_path):
    with pytest.raises(ValueError, match="frozen"):
        write_staged_plan(spec, "scopes", tmp_path)
    manual = deepcopy(spec)
    manual.update(stage="scopes", selection={"winner": {"method": "derpp"}})
    with pytest.raises(ValueError, match="identity"):
        build_staged(manual)


def test_session_budget_is_fixed_before_pilots_and_does_not_reset(tmp_path):
    path = tmp_path / "session.json"
    first = start_session(path, hours=48, clock=lambda: 100.)
    assert first["deadline_unix"] == 100. + 48 * 3600
    assert start_session(path, hours=48, clock=lambda: 100_000.) == first
    with pytest.raises(ValueError, match="differs"):
        start_session(path, hours=72, clock=lambda: 100_000.)


def test_multiple_queues_share_deadline_and_resume_cannot_extend_it(spec, tmp_path):
    timing = {"schema_version": 1, "measurement_provenance": "Synthetic admission test",
              "comparison_seconds": {"reference_separate": 100_000.}}
    runner = lambda *args, **kwargs: pytest.fail("No oversized group should be admitted")
    for name, now in (("first", 100.), ("second", 500.)):
        folder = tmp_path / name
        write_staged_plan(spec, "core", folder)
        result = run_campaign(folder / "plan.json", through_priority=1, timings=timing,
            output_root=tmp_path / "runs", runner=runner, clock=lambda: now,
            hours=48, reserve_hours=0, session_deadline_unix=1000.)
        assert result["deadline_unix"] == 1000.
        assert result["stop_reason"] == "insufficient_time_for_complete_comparison"
    # An expired existing queue remains inspectable/resumable but admits no work.
    result = run_campaign(tmp_path / "second/plan.json", through_priority=1, timings=timing,
        output_root=tmp_path / "runs", runner=runner, clock=lambda: 1200.,
        hours=48, reserve_hours=0, session_deadline_unix=1000.)
    assert result["deadline_unix"] == 1000.
    with pytest.raises(ValueError, match="another"):
        run_campaign(tmp_path / "second/plan.json", through_priority=1, timings=timing,
            output_root=tmp_path / "runs", runner=runner, clock=lambda: 600.,
            hours=48, reserve_hours=0, session_deadline_unix=2000.)
    write_staged_plan(spec, "core", tmp_path / "late")
    with pytest.raises(ValueError, match="already passed"):
        run_campaign(tmp_path / "late/plan.json", through_priority=1, timings=timing,
            output_root=tmp_path / "runs", runner=runner, clock=lambda: 1200.,
            hours=48, reserve_hours=0, session_deadline_unix=1000.)
