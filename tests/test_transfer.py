"""Transfer comparisons must match populations/protocols and keep seeds honest."""
from copy import deepcopy
import csv
import json

import pytest

from ccspeech.evaluation.transfer import transfer_report
from ccspeech.training.config import base_config


def _report(en=.7, zh=.6, n=12):
    return {"selection_score": (en + zh) / 2, "domains": {
        domain: {"metrics": {"accuracy": score, "macro_f1": score,
                            "balanced_accuracy": score, "auroc": None, "n": n}}
        for domain, score in (("en", en), ("zh", zh))}}


def _write(root, name, *, method="derpp", seed=42, order=("en", "zh"),
           change=None, fingerprint=None, final=None):
    config = base_config("speech")
    config.update(method=method, seed=seed, domains=list(order))
    config["data"]["speech_dir"] = "processed/speech_v3"
    if change:
        change(config)
    result = {"config": config, "smoke": False,
              "data_fingerprint": fingerprint or {"train.csv": "train-hash", "validation.csv": "valid-hash"},
              "validation": {"source": _report(.8, .4), "final": final or _report(.7, .6)}}
    if method == "separate":
        result["validation"] = {"final": final or _report(.5, .5)}
    folder = root / name
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps(result))
    return result


def _rows(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def test_three_seeds_both_orders_use_canonical_independent_references(tmp_path):
    for seed in (42, 43, 44):
        _write(tmp_path, f"reference{seed}", method="separate", seed=seed)
        _write(tmp_path, f"enzh{seed}", seed=seed)
        _write(tmp_path, f"zhen{seed}", seed=seed, order=("zh", "en"))
    output = tmp_path / "transfer.csv"
    result = transfer_report(tmp_path, output)
    assert result["matched_runs"] == 6 and result["complete_three_seed_groups"] == 2
    values = _rows(output)
    forward = next(v for v in values if v["order"] == "en->zh")
    reverse = next(v for v in values if v["order"] == "zh->en")
    assert float(forward["target_transfer_gain_accuracy"]) == pytest.approx(.1)
    assert float(reverse["target_transfer_gain_accuracy"]) == pytest.approx(.2)
    assert float(forward["forgetting_accuracy"]) == pytest.approx(.1)
    assert float(forward["preadaptation_target_accuracy"]) == .4
    assert forward["target_transfer_gain_auroc"] == ""
    assert "not standardized FWT" in forward["definition"]
    for group in _rows(tmp_path / "transfer_seeds.csv"):
        assert group["complete_matched_seed_set"] == "True"
        assert group["target_transfer_gain_accuracy_valid_seeds"] == "3"
        assert float(group["target_transfer_gain_accuracy_std"]) == 0


@pytest.mark.parametrize("change", [
    lambda c: c["model"].update(revision="another-revision"),
    lambda c: c["training"].update(target_epochs=9),
    lambda c: c["training"].update(source_epochs=9),
    lambda c: c["training"].update(precision="bfloat16"),
    lambda c: c["training"].update(lr=.2),
    lambda c: c["evaluation"].update(batch_size=19),
    lambda c: c["protocol"].update(speech_aggregation="window_only"),
    lambda c: c["data"].update(speech_dir="processed/speech_v2"),
])
def test_confounded_reference_is_not_used(tmp_path, change):
    _write(tmp_path, "reference", method="separate", change=change)
    _write(tmp_path, "adaptation")
    transfer_report(tmp_path, tmp_path / "transfer.csv")
    row = _rows(tmp_path / "transfer.csv")[0]
    assert row["status"] == "missing_compatible_target_only"
    assert row["target_transfer_gain_accuracy"] == ""


def test_data_fingerprints_and_participant_counts_must_match(tmp_path):
    _write(tmp_path, "reference", method="separate", fingerprint={"train.csv": "different", "validation.csv": "valid-hash"})
    _write(tmp_path, "adaptation")
    transfer_report(tmp_path, tmp_path / "transfer.csv")
    assert _rows(tmp_path / "transfer.csv")[0]["status"] == "missing_compatible_target_only"
    _write(tmp_path, "matching_protocol_wrong_population", method="separate", final=_report(n=11))
    transfer_report(tmp_path, tmp_path / "transfer.csv")
    row = _rows(tmp_path / "transfer.csv")[0]
    assert row["status"] == "target_population_mismatch"
    assert row["target_transfer_gain_accuracy"] == ""


def test_missing_reference_and_missing_seeds_are_explicit(tmp_path):
    _write(tmp_path, "adaptation")
    transfer_report(tmp_path, tmp_path / "transfer.csv")
    group = _rows(tmp_path / "transfer_seeds.csv")[0]
    assert group["complete_seed_set"] == "False"
    assert group["matched_seeds"] == "0"
    assert group["missing_seed_ids"] == "43,44"


def test_memory_fractions_never_pool_even_if_rounded_capacity_matches(tmp_path):
    _write(tmp_path, "reference", method="separate")
    for name, fraction in (("small", .05), ("large", .10)):
        _write(tmp_path, name, change=lambda c: c["memory"].update(capacity=2, capacity_fraction=fraction))
    result = transfer_report(tmp_path, tmp_path / "transfer.csv")
    assert result["groups"] == 2 and result["matched_runs"] == 2


def test_machine_paths_do_not_prevent_matching(tmp_path):
    def moved(config):
        config["data"]["root"] = "/new/workspace/data"
        config["runtime"].update(device="cpu", num_threads=1)
        config["model"].update(cache_dir="/new/cache", local_files_only=True)
    _write(tmp_path, "reference", method="separate", change=moved)
    _write(tmp_path, "adaptation")
    assert transfer_report(tmp_path, tmp_path / "transfer.csv")["matched_runs"] == 1


def test_canonical_reference_preferred_without_score_selection(tmp_path):
    _write(tmp_path, "reference_canonical", method="separate", final=_report(.5, .5))
    _write(tmp_path, "reference_reverse", method="separate", order=("zh", "en"), final=_report(.9, .9))
    _write(tmp_path, "adaptation")
    transfer_report(tmp_path, tmp_path / "transfer.csv")
    row = _rows(tmp_path / "transfer.csv")[0]
    assert row["target_only_run"].endswith("reference_canonical")
    assert float(row["target_transfer_gain_accuracy"]) == pytest.approx(.1)
    _write(tmp_path, "copied_reference", method="separate")
    transfer_report(tmp_path, tmp_path / "transfer.csv")
    assert _rows(tmp_path / "transfer.csv")[0]["status"] == "ambiguous_target_only"


def test_validation_does_not_read_test_outputs_and_test_matching_is_strict(tmp_path):
    baseline = _write(tmp_path, "reference", method="separate")
    adapted = _write(tmp_path, "adaptation")
    (tmp_path / "adaptation/test.json").write_text("invalid test content should not be opened")
    assert transfer_report(tmp_path, tmp_path / "validation.csv")["matched_runs"] == 1
    for name, result in (("reference", baseline), ("adaptation", adapted)):
        report = deepcopy(result["validation"])
        report["test_data_fingerprint"] = {"test.csv": "test-hash", "test_labels.csv": "label-hash"}
        (tmp_path / name / "test.json").write_text(json.dumps(report))
    assert transfer_report(tmp_path, tmp_path / "test.csv", "test")["matched_runs"] == 1
    other = json.loads((tmp_path / "reference/test.json").read_text())
    other["test_data_fingerprint"]["test_labels.csv"] = "different-labels"
    (tmp_path / "reference/test.json").write_text(json.dumps(other))
    assert transfer_report(tmp_path, tmp_path / "test.csv", "test")["matched_runs"] == 0


def test_missing_fingerprint_is_unverifiable_not_a_zero_gain(tmp_path):
    _write(tmp_path, "reference", method="separate")
    result = _write(tmp_path, "adaptation")
    result.pop("data_fingerprint")
    (tmp_path / "adaptation/result.json").write_text(json.dumps(result))
    transfer_report(tmp_path, tmp_path / "transfer.csv")
    row = _rows(tmp_path / "transfer.csv")[0]
    assert row["status"] == "unverifiable_protocol"
    assert row["target_transfer_gain_accuracy"] == ""


def test_missing_accuracy_is_not_reported_as_a_completed_comparison(tmp_path):
    final = _report()
    final["domains"]["zh"]["metrics"]["accuracy"] = None
    _write(tmp_path, "reference", method="separate", final=final)
    _write(tmp_path, "adaptation")
    result = transfer_report(tmp_path, tmp_path / "transfer.csv")
    assert result["matched_runs"] == 0
    row = _rows(tmp_path / "transfer.csv")[0]
    assert row["status"] == "missing_target_accuracy"
    assert row["target_transfer_gain_accuracy"] == ""


def test_smoke_excluded_and_duplicate_experiment_seeds_rejected(tmp_path):
    _write(tmp_path, "reference", method="separate")
    _write(tmp_path, "smoke", change=lambda c: c["runtime"].update(smoke=True))
    _write(tmp_path, "adaptation")
    result = transfer_report(tmp_path, tmp_path / "transfer.csv")
    assert result["runs"] == 1 and result["excluded"]["smoke"] == 1
    _write(tmp_path, "copied_adaptation")
    with pytest.raises(ValueError, match="Duplicate seeds"):
        transfer_report(tmp_path, tmp_path / "transfer.csv")


def test_architecture_matching_and_adapter_scope_reporting(tmp_path):
    def caf(config):
        config['model']['architecture'] = 'mcivoice_caf'

    _write(tmp_path, 'encoder_reference', method='separate')
    _write(tmp_path, 'caf_without_matching_reference', change=caf)
    output = tmp_path / 'transfer.csv'
    transfer_report(tmp_path, output)
    row = _rows(output)[0]
    assert row['architecture'] == 'mcivoice_caf'
    assert row['adapter_scope'] == 'not_applicable'
    assert row['status'] == 'missing_compatible_target_only'

    _write(tmp_path, 'caf_reference', method='separate', change=caf)
    for scope in ('encoder', 'decoder', 'both'):
        def variant(config, scope=scope):
            caf(config)
            config['updates'].update(policy='lora_classifier', scope=scope)
        _write(tmp_path, f'caf_{scope}', change=variant)
    result = transfer_report(tmp_path, output)
    assert result['runs'] == result['groups'] == result['matched_runs'] == 4
    for path in (output, tmp_path / 'transfer_seeds.csv'):
        rows = _rows(path)
        assert {row['architecture'] for row in rows} == {'mcivoice_caf'}
        assert {row['adapter_scope'] for row in rows} == {'encoder', 'decoder', 'both', 'not_applicable'}
    assert all(row['target_only_run'].endswith('caf_reference') for row in _rows(output))
