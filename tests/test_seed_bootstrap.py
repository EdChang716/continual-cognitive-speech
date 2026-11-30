"""Paired participant draws must not turn seed replicas into extra people."""
import numpy as np
import pytest

from ccspeech.evaluation.metrics import bootstrap_intervals
from ccspeech.evaluation.seed_bootstrap import SEED_PANEL, paired_seed_bootstrap


def probabilities(positive):
    values = np.asarray(positive)
    return np.column_stack((1 - values, values))


def panel(values):
    return {seed: values.copy() for seed in SEED_PANEL}


def test_identical_comparisons_have_exact_zero_paired_difference():
    labels = np.array([0, 0, 1, 1])
    models = {31: probabilities([.1, .7, .8, .4]),
              42: probabilities([.7, .2, .6, .3]),
              200: probabilities([.4, .6, .7, .8])}
    result = paired_seed_bootstrap(labels, models, models, n_bootstrap=200, seed=19)
    assert result["paired"] is True
    assert result["n_units"] == 4
    assert result["seed_panel"] == [31, 42, 200]
    for values in result["intervals"].values():
        assert values["estimate"] == values["lower"] == values["upper"] == 0
    assert 0 < result["intervals"]["auroc"]["valid_resamples"] < 200


def test_repeated_seed_predictions_have_single_model_bootstrap_width():
    labels = np.array([0, 0, 1, 1, 0, 1])
    values = probabilities([.1, .6, .7, .4, .3, .9])
    expected = bootstrap_intervals(labels, values, n_bootstrap=200, seed=8)
    result = paired_seed_bootstrap(labels, panel(values), n_bootstrap=200, seed=8)
    assert result["n_units"] == len(labels)  # Not three times the participant count.
    for metric, interval in expected["intervals"].items():
        actual = result["intervals"][metric]
        assert actual["lower"] == pytest.approx(interval["lower"], abs=1e-14)
        assert actual["upper"] == pytest.approx(interval["upper"], abs=1e-14)
        assert actual["valid_resamples"] == interval["valid_resamples"]


def test_metric_mean_is_not_probability_ensemble_and_difference_is_model_minus_reference():
    labels = np.array([0, 0, 1, 1])
    correct = probabilities([.2, .2, .8, .8])
    wrong = probabilities([.8, .8, .2, .2])
    models = {31: correct, 42: wrong, 200: correct}
    result = paired_seed_bootstrap(labels, models, n_bootstrap=20)
    assert result["intervals"]["accuracy"]["estimate"] == pytest.approx(2 / 3)
    # Averaging model probabilities first would give a perfect classifier.
    assert np.mean(np.mean(list(models.values()), axis=0).argmax(axis=1) == labels) == 1
    change = paired_seed_bootstrap(labels, models, panel(correct), n_bootstrap=20)
    assert change["intervals"]["accuracy"]["estimate"] == pytest.approx(-1 / 3)
    assert change["difference_direction"] == "model_minus_reference"


@pytest.mark.parametrize("reference", [False, True])
def test_missing_seed_rejected_for_either_panel(reference):
    values = panel(probabilities([.1, .9]))
    incomplete = {31: values[31], 42: values[42]}
    with pytest.raises(ValueError, match="exactly seeds"):
        paired_seed_bootstrap(np.array([0, 1]), values if reference else incomplete,
                              incomplete if reference else None)


def test_auc_with_one_original_class_stays_undefined():
    result = paired_seed_bootstrap(np.array([0, 0]), panel(probabilities([.2, .8])), n_bootstrap=20)
    assert result["intervals"]["auroc"] == {
        "estimate": None, "lower": None, "upper": None, "valid_resamples": 0,
    }
    assert result["intervals"]["accuracy"]["valid_resamples"] == 20
    assert "Conditional on the fitted models" in result["limitation"]


@pytest.mark.parametrize("labels, bad", [
    (["0", "1"], [[.2, .8], [.8, .2]]),
    ([0, 2], [[.2, .8], [.8, .2]]),
    ([0, 1], [[.2, .8]]),
    ([0, 1], [[.2, .9], [.8, .2]]),
    ([0, 1], [[np.nan, np.nan], [.8, .2]]),
])
def test_invalid_labels_or_seed_probability_arrays_are_rejected(labels, bad):
    with pytest.raises(ValueError):
        paired_seed_bootstrap(np.array(labels), panel(np.asarray(bad)), n_bootstrap=5)


@pytest.mark.parametrize("settings", [{"n_bootstrap": 0}, {"n_bootstrap": True}, {"n_bootstrap": 2.5},
                                      {"confidence": 1}, {"confidence": float("nan")}, {"seed": -1}])
def test_invalid_bootstrap_settings_rejected(settings):
    with pytest.raises(ValueError):
        paired_seed_bootstrap(np.array([0, 1]), panel(probabilities([.2, .8])), **settings)
