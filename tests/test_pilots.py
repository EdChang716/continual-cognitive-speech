"""Synthetic timing evidence tests; no GPU/model/data download is performed."""
from copy import deepcopy
import json
import math

import pytest

from ccspeech.training.campaign import TRAIN_WINDOWS, write_campaign
from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.pilots import (
    DATA_FINGERPRINT, PILOT_STEPS, estimate_timings, load_pilots, write_pilots,
)


@pytest.fixture
def plan(tmp_path):
    write_campaign({"schema_version": 1, "phase": "speech", "seeds": [42, 43, 44]}, tmp_path / "campaign")
    return tmp_path / "campaign/plan.json"


def write_fake_result(campaign, pilot_path, runs_root, comparison):
    _, _, manifest, pilots = load_pilots(campaign, pilot_path)
    index = next(i for i, row in enumerate(manifest["runs"]) if row["comparison"] == comparison)
    entry, config = manifest["runs"][index], pilots[index]
    metadata = {
        "config": config, "config_hash": canonical_hash(semantic_config(config)),
        "data_fingerprint": deepcopy(DATA_FINGERPRINT),
        "model": {"name": config["model"]["name"], "modality": "audio", "num_classes": 2,
                  "pretrained": True, "requested_revision": config["model"]["revision"],
                  "resolved_revision": config["model"]["revision"]},
        "records": {"train": dict(TRAIN_WINDOWS), "validation": {"en": 4, "zh": 6}},
        "environment": {"cuda_available": True, "gpu": "synthetic-unit-test-GPU", "cuda_runtime": "12.8",
                        "versions": {"torch": "2.8.0", "transformers": "4.51.3"}},
    }
    stage = {"current_batches": 20, "current_presentations": 40, "elapsed_seconds": 4.}
    report = {"domains": {d: {"cost": {"queries": n, "evaluation_wall_seconds": n / 10},
                               "metrics": {"accuracy": .5}} for d, n in metadata["records"]["validation"].items()}}
    result = {"config": config, "config_hash": metadata["config_hash"], "data_fingerprint": deepcopy(DATA_FINGERPRINT),
              "smoke": True, "wall_seconds": 20., "validation": {"source": deepcopy(report), "final": deepcopy(report)}}
    if config["method"] in {"joint", "separate"}:
        result["training_stats"] = {d: deepcopy(stage) for d in (["joint"] if config["method"] == "joint" else ["en", "zh"])}
        result["validation"].pop("source")
        if config["method"] == "separate":
            result["reference_matrix"] = {d: deepcopy(report) for d in ("en", "zh")}
    else:
        result.update(training_stats=deepcopy(stage), source_training_stats=deepcopy(stage),
                      source_training_environment=deepcopy(metadata["environment"]))
    directory = runs_root / entry["run"]
    directory.mkdir(parents=True)
    (directory / "run.json").write_text(json.dumps(metadata))
    (directory / "result.json").write_text(json.dumps(result))
    return directory, result, metadata


def test_generates_one_full_stream_pilot_per_comparison_without_launching_jobs(plan, tmp_path):
    manifest = write_pilots(plan, tmp_path / "pilots")
    assert manifest["count"] == 25
    _, full, _, pilots = load_pilots(plan, tmp_path / "pilots/plan.json")
    for entry, pilot in zip(manifest["runs"], pilots):
        assert pilot["domains"] == ["en", "zh"] and pilot["seed"] == 42
        assert pilot["runtime"]["smoke"] is True
        assert pilot["runtime"]["max_steps_per_stage"] == PILOT_STEPS == 20
        assert pilot["runtime"]["evaluation_limit"] == 1
        assert "train_limit" not in pilot["runtime"]
        assert pilot["training"]["source_epochs"] == pilot["training"]["target_epochs"] == 1
        assert pilot["evaluation"]["bootstrap_samples"] == 20
        assert pilot["local_adaptation"]["neighbors"] == 32
        assert pilot["local_adaptation"]["steps"] == 30
        original = next(c for c in full if canonical_hash(semantic_config(c)) == entry["full_config_hashes"][0])
        for key in ("model", "updates", "timescales", "memory", "local_adaptation"):
            assert pilot[key] == original[key]
        if "capacity_fraction" in pilot["memory"]:
            assert pilot["memory"]["capacity_resolved_source_count"] == 321
    assert not (tmp_path / "runs").exists()


def test_subset_is_ordered_by_priority_and_immutable(plan, tmp_path):
    output = tmp_path / "pilots"
    names = ["smart_er", "reference_joint"]
    manifest = write_pilots(plan, output, names)
    assert manifest["comparisons"] == ["reference_joint", "smart_er"]
    assert write_pilots(plan, output, names) == manifest
    with pytest.raises(FileExistsError):
        write_pilots(plan, output, ["core_er"])
    with pytest.raises(ValueError):
        write_pilots(plan, tmp_path / "bad", ["invented"])
    with pytest.raises(ValueError):
        write_pilots(plan, tmp_path / "bad", ["core_er", "core_er"])


def test_unmeasured_groups_have_no_invented_finite_cost(plan, tmp_path):
    write_pilots(plan, tmp_path / "pilots", ["core_er"])
    result = estimate_timings(plan, tmp_path / "pilots/plan.json", tmp_path / "runs")
    assert result["comparison_seconds"] == result["evidence"] == {}
    assert len(result["unmeasured_comparisons"]) == 25


def test_measured_stages_scale_to_full_both_order_work_and_report_evidence(plan, tmp_path):
    write_pilots(plan, tmp_path / "pilots", ["core_er"])
    pilot_path, root = tmp_path / "pilots/plan.json", tmp_path / "runs"
    directory, _, _ = write_fake_result(plan, pilot_path, root, "core_er")
    result = estimate_timings(plan, pilot_path, root)
    evidence = result["evidence"]["core_er"]
    components = evidence["components_seconds"]
    expected_stage = 4 / 20 * math.ceil(371 / 2) * 5
    assert components["source_warmup_projection"] == expected_stage
    assert components["target_stage_projection"] == expected_stage
    assert result["comparison_seconds"]["core_er"] == sum(components.values())
    assert result["comparison_seconds"]["core_er"] > 20
    assert result["safety_factor"] == 1.5
    assert evidence["result_path"] == str(directory / "result.json")
    assert evidence["source_cache_savings_credited"] is False
    assert "core_er" not in result["unmeasured_comparisons"]
    assert len(result["unmeasured_comparisons"]) == 24


@pytest.mark.parametrize("comparison", ["reference_joint", "reference_separate"])
def test_reference_costs_include_all_independently_trained_models(plan, tmp_path, comparison):
    write_pilots(plan, tmp_path / "pilots", [comparison])
    path, root = tmp_path / "pilots/plan.json", tmp_path / "runs"
    write_fake_result(plan, path, root, comparison)
    result = estimate_timings(plan, path, root)
    expected_batches = math.ceil(692 / 2) * 5 if comparison == "reference_joint" else sum(math.ceil(n / 2) * 5 for n in (321, 371))
    components = result["evidence"][comparison]["components_seconds"]
    assert components["training_stage_projection"] == pytest.approx(4 / 20 * expected_batches)
    assert components["additional_epoch_validation"] == pytest.approx(19.6 * 5)
    assert components["final_evaluation"] == pytest.approx(19.6 * (2 if comparison == "reference_separate" else 1))


@pytest.mark.parametrize("problem", ["cpu", "threads", "data", "model", "architecture", "loaded_revision", "random_model", "partial_train", "empty_eval", "zero_batches", "short_pilot", "nan_elapsed", "query_count", "missing_source", "source_hardware", "missing_source_hardware", "not_smoke", "missing_gpu"])
def test_invalid_pilot_evidence_is_rejected(plan, tmp_path, problem):
    write_pilots(plan, tmp_path / "pilots", ["core_er"])
    path, root = tmp_path / "pilots/plan.json", tmp_path / "runs"
    directory, result, metadata = write_fake_result(plan, path, root, "core_er")
    if problem == "cpu":
        result["config"]["runtime"]["device"] = "cpu"
    elif problem == "threads":
        result["config"]["runtime"]["num_threads"] += 1
    elif problem == "data":
        result["data_fingerprint"]["processed/speech_v3/train.csv"] = "different"
    elif problem == "model":
        result["config"]["model"]["name"] = "another-model"
    elif problem == "architecture":
        metadata["model"]["architecture"] = "mcivoice_caf"
    elif problem == "loaded_revision":
        metadata["model"]["resolved_revision"] = "different"
    elif problem == "random_model":
        metadata["model"]["pretrained"] = False
    elif problem == "partial_train":
        metadata["records"]["train"]["en"] = 20
    elif problem == "empty_eval":
        metadata["records"]["validation"]["en"] = 0
    elif problem == "zero_batches":
        result["training_stats"]["current_batches"] = 0
    elif problem == "short_pilot":
        result["training_stats"].update(current_batches=1, current_presentations=2)
    elif problem == "nan_elapsed":
        result["training_stats"]["elapsed_seconds"] = float("nan")
    elif problem == "query_count":
        result["validation"]["final"]["domains"]["en"]["cost"]["queries"] = 2
    elif problem == "missing_source":
        result.pop("source_training_stats")
    elif problem == "source_hardware":
        result["source_training_environment"]["gpu"] = "another-source-GPU"
    elif problem == "missing_source_hardware":
        result.pop("source_training_environment")
    elif problem == "not_smoke":
        result["smoke"] = False
    elif problem == "missing_gpu":
        metadata["environment"].pop("gpu")
    (directory / "result.json").write_text(json.dumps(result))
    (directory / "run.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        estimate_timings(plan, path, root)


def test_missing_metadata_and_modified_pilot_config_are_rejected(plan, tmp_path):
    manifest = write_pilots(plan, tmp_path / "pilots", ["core_er"])
    path, root = tmp_path / "pilots/plan.json", tmp_path / "runs"
    directory, _, metadata = write_fake_result(plan, path, root, "core_er")
    (directory / "run.json").unlink()
    with pytest.raises(ValueError, match="metadata"):
        estimate_timings(plan, path, root)
    (directory / "run.json").write_text(json.dumps(metadata))
    config_path = path.parent / manifest["runs"][0]["config"]
    config = json.loads(config_path.read_text())
    config["runtime"]["train_limit"] = 10
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="config changed"):
        estimate_timings(plan, path, root)


def test_costs_ignore_accuracy_and_reject_mixed_hardware(plan, tmp_path):
    write_pilots(plan, tmp_path / "pilots", ["core_er", "smart_er"])
    path, root = tmp_path / "pilots/plan.json", tmp_path / "runs"
    first, result, _ = write_fake_result(plan, path, root, "core_er")
    other, other_result, metadata = write_fake_result(plan, path, root, "smart_er")
    baseline = estimate_timings(plan, path, root)
    result["validation"]["final"]["domains"]["en"]["metrics"]["accuracy"] = 0.
    (first / "result.json").write_text(json.dumps(result))
    assert estimate_timings(plan, path, root)["comparison_seconds"] == baseline["comparison_seconds"]
    metadata["environment"]["gpu"] = "another-test-GPU"
    other_result["source_training_environment"] = deepcopy(metadata["environment"])
    (other / "run.json").write_text(json.dumps(metadata))
    (other / "result.json").write_text(json.dumps(other_result))
    with pytest.raises(ValueError, match="different GPUs"):
        estimate_timings(plan, path, root)


def test_invalid_safety_factor_fails_even_without_measurements(plan, tmp_path):
    write_pilots(plan, tmp_path / "pilots", ["core_er"])
    for value in (0, .9, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            estimate_timings(plan, tmp_path / "pilots/plan.json", tmp_path / "runs", safety_factor=value)


def test_pilot_checkpoint_size_measurements_are_preserved_without_extrapolation(plan, tmp_path):
    write_pilots(plan, tmp_path / "pilots", ["core_er"])
    path, root = tmp_path / "pilots/plan.json", tmp_path / "runs"
    directory, result, _ = write_fake_result(plan, path, root, "core_er")
    sizes = {"estimated_checkpoint_tensor_bytes": {"best": 1200, "last": 3600},
             "checkpoint_disk_bytes": {"best": 1400, "last": 4200}}
    result["training_stats"].update(sizes)
    (directory / "result.json").write_text(json.dumps(result))
    evidence = estimate_timings(plan, path, root)["evidence"]["core_er"]
    assert evidence["checkpoint_sizes"]["target"] == sizes
    assert "source" not in evidence["checkpoint_sizes"]


def test_separate_reference_missing_cross_domain_costs_is_rejected(plan, tmp_path):
    write_pilots(plan, tmp_path / "pilots", ["reference_separate"])
    path, root = tmp_path / "pilots/plan.json", tmp_path / "runs"
    directory, result, _ = write_fake_result(plan, path, root, "reference_separate")
    result.pop("reference_matrix")
    (directory / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="both models on both domains"):
        estimate_timings(plan, path, root)
