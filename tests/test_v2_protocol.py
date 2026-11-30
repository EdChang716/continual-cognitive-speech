"""Resolved r4 protocol, identities, plans and v4 preflight guards."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import pytest

from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.v2_protocol import (CAMPAIGN_ID, PROTOCOL_ID, core_plan, engine_config, joint_job, make_plan,
                                           preflight, resolve_protocol, scope_updates, source_job,
                                           tail_rule_violations, target_job, validate_plan)

CONTRACT = Path(__file__).resolve().parents[1] / "configs/protocols/speech_vast_v2.json"
DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def contract():
    return json.loads(CONTRACT.read_text())


@pytest.fixture
def protocol(contract):
    return resolve_protocol(contract, data_root=str(DATA))


def _identity(protocol, job):
    return canonical_hash(semantic_config(engine_config(protocol, job)))


def test_research_resolution_pins_r4_contract(contract, protocol):
    assert protocol["protocol_id"] == PROTOCOL_ID and protocol["campaign_id"] == CAMPAIGN_ID
    assert protocol["seeds"] == [31, 42, 200] and protocol["orders"] == [["en", "zh"], ["zh", "en"]]
    assert protocol["data"]["speech_dir"] == "processed/speech_v4" and not protocol["smoke"]
    assert protocol["memory"]["capacity"] == {"en": [14, 27, 40, 54], "zh": [16, 31, 47, 62]}
    for change, message in (
            (lambda c: c.update(seeds=[42, 43, 44]), "31/42/200"),
            (lambda c: c["model"].update(enc_use_layers=10, dec_use_layers=10), "mixture-6"),
            (lambda c: c["data"].update(speech_dir="processed/speech_v3"), "speech_v4"),
            (lambda c: c["methods"]["er"].update(replay_ce_weight=1.0), "committed r4"),
            (lambda c: c.update(orders=[["en", "zh"]]), None)):
        edited = deepcopy(contract)
        change(edited)
        with pytest.raises(ValueError, match=message):
            resolve_protocol(edited)
    with pytest.raises(ValueError, match="smoke"):
        resolve_protocol(contract, runtime={"max_steps_per_stage": 3})


def test_engine_configs_carry_exact_recipes(protocol):
    source = engine_config(protocol, source_job("en", 31))
    assert source["training"] | {} == source["training"]
    assert (source["training"]["lr"], source["training"]["weight_decay"], source["training"]["epochs"]) == (5e-6, .001, 10)
    assert source["training"]["early_stopping"] == {"min_epochs": 5, "patience": 3}
    assert source["training"]["lr_schedule"] == {"type": "step", "step_size": 2, "gamma": .1}
    assert source["training"]["clip_scope"] == "global" and source["training"]["max_grad_norm"] == 1.0
    assert source["training"]["batch_size"] == 2 and source["training"]["precision"] == "float32"
    mandarin = engine_config(protocol, source_job("zh", 31))
    assert mandarin["training"]["early_stopping"] is None and mandarin["training"]["lr"] == 5e-5
    assert mandarin["training"]["lr_schedule"]["step_size"] == 3 and mandarin["training"]["epochs"] == 7
    joint = engine_config(protocol, joint_job(42))
    assert (joint["training"]["lr"], joint["training"]["weight_decay"], joint["training"]["epochs"]) == (1e-4, .01, 10)
    assert joint["training"]["early_stopping"] == {"min_epochs": 5, "patience": 3}
    for method in ("sequential", "er", "derpp", "smart_replay_adaptive", "mbpa_speech"):
        target = engine_config(protocol, target_job(["en", "zh"], method, "full", .1, 31, "A"))
        # Every A method uses the TARGET-language full-FT anchor; no early stop.
        assert target["training"]["lr"] == 5e-5 and target["training"]["epochs"] == 7
        assert target["training"]["early_stopping"] is None
        assert target["memory"]["capacity"] == (0 if method == "sequential" else 27)
    er = engine_config(protocol, target_job(["zh", "en"], "er", "full", .1, 31, "A"))
    assert er["memory"]["capacity"] == 31 and er["memory"]["replay_ce_weight"] == .7525521892463037
    assert er["memory"]["replay_batch_size"] == 4 and er["memory"]["replay_microbatch_size"] == 2
    der = engine_config(protocol, target_job(["en", "zh"], "derpp", "full", .1, 31, "A"))["memory"]
    assert (der["alpha"], der["beta"], der["replay_batch_size"]) == (.6727537999848822, .762724222601884, 2)
    smart = engine_config(protocol, target_job(["en", "zh"], "smart_replay_adaptive", "full", .1, 31, "A"))["memory"]
    assert smart["smart"]["logical_batch_size"] == 4 and smart["smart"]["maximum_replay_fraction"] == .75
    mbpa = engine_config(protocol, target_job(["en", "zh"], "mbpa_speech", "full", .05, 31, "D"))
    assert mbpa["memory"]["capacity"] == 14
    assert (mbpa["memory"]["sparse_frequency"], mbpa["memory"]["sparse_batch_size"]) == (100, 8)
    assert mbpa["local_adaptation"] == {"neighbors": 8, "steps": 30, "lr": .001, "anchor_strength": .001,
                                        "optimizer": "adam", "microbatch_size": 2, "max_grad_norm": 1.0}
    assert scope_updates(protocol, "added_only") == {"policy": "classifier_only"}
    both = scope_updates(protocol, "both_lora")
    assert (both["scope"], both["rank"], both["alpha"], both["dropout"], both["num_layers"], both["placement"]) == (
        "both", 16, 32, .05, 10, "late")


def test_source_identity_excludes_target_settings_but_not_source_recipe(contract):
    base = resolve_protocol(contract, smoke=True)
    edited = deepcopy(contract)
    edited["methods"]["er"]["replay_ce_weight"] = 1.0
    edited["methods"]["mbpa_speech"]["neighbors"] = 4
    edited["staging"]["lora"]["rank"] = 8
    other = resolve_protocol(edited, smoke=True)
    assert other["protocol_hash"] != base["protocol_hash"]
    for job in (source_job("en", 31), source_job("zh", 200), joint_job(42)):
        assert _identity(base, job) == _identity(other, job)
    assert _identity(base, target_job(["en", "zh"], "er", "full", .1, 31, "A")) != \
        _identity(other, target_job(["en", "zh"], "er", "full", .1, 31, "A"))
    retuned = deepcopy(contract)
    retuned["optimization_priors"]["en"]["lr"] = 1e-5
    changed = resolve_protocol(retuned, smoke=True)
    assert _identity(base, source_job("en", 31)) != _identity(changed, source_job("en", 31))
    assert _identity(base, source_job("zh", 31)) == _identity(changed, source_job("zh", 31))
    # The target records which source identity it branches from.
    target = target_job(["en", "zh"], "derpp", "full", .1, 31, "A")
    assert engine_config(base, target)["source_identity"] == _identity(base, source_job("en", 31))
    assert _identity(base, source_job("en", 31)) != _identity(base, source_job("en", 42))
    assert _identity(base, dict(target, group="B")) == _identity(base, target)


def test_core_plan_priority_and_completeness(protocol):
    plan = core_plan(protocol)
    keys = [job["key"] for job in plan["jobs"]]
    assert len(keys) == 39 and keys[:6] == ["S-en-s31", "S-zh-s31", "S-en-s42", "S-zh-s42", "S-en-s200", "S-zh-s200"]
    assert keys[6:9] == ["J-s31", "J-s42", "J-s200"]
    assert [g["name"] for g in plan["groups"]] == ["S", "J", "A:sequential", "A:er", "A:derpp",
                                                  "A:smart_replay_adaptive", "A:mbpa_speech"]
    assert keys[9:15] == [f"T-{o}-sequential-full-m10-s{s}" for s in (31, 42, 200) for o in ("en2zh", "zh2en")]
    assert all(len(g["jobs"]) == 6 for g in plan["groups"][2:])
    validate_plan(protocol, plan)
    edited = deepcopy(plan)
    edited["jobs"][12]["method"] = "smart_er"
    with pytest.raises(ValueError):
        validate_plan(protocol, edited)
    staged = make_plan(protocol, "core", [target_job(["en", "zh"], "er", "full", .1, 43, "A")])
    with pytest.raises(ValueError, match="seed"):
        validate_plan(protocol, staged)
    with pytest.raises(ValueError):
        target_job(["en", "zh"], "smart_er", "full", .1, 31, "A")  # Legacy heuristic is not an A method.


def test_tail_rule_detection():
    rows = [{"recording_id": "r1", "segment_id": "a", "num_samples": 480000},
            {"recording_id": "r1", "segment_id": "b", "num_samples": 239999},
            {"recording_id": "r2", "segment_id": "c", "num_samples": 100},
            {"recording_id": "r3", "segment_id": "d", "num_samples": 480000},
            {"recording_id": "r3", "segment_id": "e", "num_samples": 240000}]
    assert tail_rule_violations(rows, 240000) == ["b"]


@pytest.mark.skipif(not (DATA / "processed/speech_v4/train.csv").is_file(), reason="restored v4 data absent")
def test_real_v4_preflight_counts_capacities_and_triggers(protocol):
    result = preflight(protocol, core_plan(protocol))
    assert result["records"] == {"train": {"en": 266, "zh": 309}, "validation": {"en": 71, "zh": 99}}
    assert result["sparse_triggers"] == {"en2zh": 3, "zh2en": 2}
    assert result["test_labels_read"] is False
    assert result["mbpa_neighbors_below_smallest_capacity"] == [8, 14]


def test_preflight_rejects_mismatched_hash_counts_and_labeled_test(tmp_path, contract):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from v2_fixtures import make_data, smoke_protocol
    hashes = make_data(tmp_path / "data")
    protocol = smoke_protocol(tmp_path / "data", hashes)
    assert preflight(protocol)["sparse_triggers"] == {"en2zh": 3, "zh2en": 2}
    stale = deepcopy(protocol)
    stale["data"]["manifest_sha256"]["train"] = contract["data"]["manifest_sha256"]["train"]
    with pytest.raises(ValueError, match="SHA256"):
        preflight(stale)
    counts = deepcopy(protocol)
    counts["data"]["train_windows"]["en"] += 1
    with pytest.raises(ValueError, match="counts"):
        preflight(counts)
    test = tmp_path / "data/processed/speech_v4/test.csv"
    with test.open() as source:
        rows = list(csv.DictReader(source))
    with test.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=[*rows[0], "label"])
        writer.writeheader()
        writer.writerows(dict(row, label=0) for row in rows)
    with pytest.raises(ValueError, match="labels"):
        preflight(protocol)


def test_local_query_subsampling_is_pilot_only(contract):
    with pytest.raises(ValueError, match="pilot"):
        resolve_protocol(contract, smoke=True, runtime={"pilot_local_query_limit": 2})
    with pytest.raises(ValueError):
        resolve_protocol(contract, pilot=True, runtime={"pilot_local_query_limit": 2})
    pilot = resolve_protocol(contract, smoke=True, pilot=True, runtime={"pilot_local_query_limit": 2})
    config = engine_config(pilot, target_job(["en", "zh"], "mbpa_speech", "full", .1, 31, "P"))
    assert config["runtime"]["pilot_local_query_limit"] == 2
    assert config["local_adaptation"]["neighbors"] == 8 and config["local_adaptation"]["steps"] == 30


AMENDMENT = Path(__file__).resolve().parents[1] / "configs/protocols/speech_vast_v2_r4_amendment1.json"


def test_mbpa_deferral_amendment_is_versioned_and_keeps_source_identities(contract):
    amendment = json.loads(AMENDMENT.read_text())
    base = resolve_protocol(contract)
    amended = resolve_protocol(contract, amendment=amendment)
    assert amended["protocol_hash"] != base["protocol_hash"]
    assert amended["amendment"]["amendment_id"] == "r4_amendment1_mbpa_deferred_20261130"
    plan = core_plan(amended)
    assert len(plan["jobs"]) == 6 + 3 + 24
    assert [g["name"] for g in plan["groups"]] == ["S", "J", "A:sequential", "A:er", "A:derpp",
                                                  "A:smart_replay_adaptive"]
    assert all(len(g["jobs"]) == 6 for g in plan["groups"][2:])  # both orders x 3 seeds
    for job in (source_job("en", 31), source_job("zh", 200), joint_job(42),
                target_job(["en", "zh"], "er", "full", .1, 31, "A")):
        assert _identity(base, job) == _identity(amended, job)  # No needless retraining.
    smuggled = make_plan(amended, "core", [target_job(["en", "zh"], "mbpa_speech", "full", .1, 31, "A")])
    with pytest.raises(ValueError, match="deferred"):
        validate_plan(amended, smuggled)
    for change in (lambda a: a.update(deferred_methods=["er"]), lambda a: a.update(applies_to_protocol="x"),
                   lambda a: a.update(seeds=[42]), lambda a: a.update(deferred_methods=[])):
        edited = deepcopy(amendment)
        change(edited)
        with pytest.raises(ValueError):
            resolve_protocol(contract, amendment=edited)
