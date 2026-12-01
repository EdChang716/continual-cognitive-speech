"""Paper objective equations, train-only statistics, and stage integration.

All examples are synthetic and all updates run on CPU, without a backbone.
"""
from copy import deepcopy
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from ccspeech.methods.memory import ReservoirMemory
from ccspeech.training import loop
from ccspeech.training.config import base_config
from ccspeech.training.state import atomic_checkpoint, read_checkpoint
from ccspeech.training.supervised_loss import SupervisedLoss, resolve_loss_metadata


def records(labels=(0, 0, 0, 1)):
    return [{"example_id": f"window-{i}", "participant_id": f"person-{label}",
             "split": "train", "label": label, "domain": "en",
             "features": [i / 5., (i % 2) - .3]}
            for i, label in enumerate(labels)]


def criterion(settings, data=None, classes=2):
    return SupervisedLoss(resolve_loss_metadata(settings, records() if data is None else data,
                                                num_classes=classes))


@pytest.mark.parametrize("settings", [None, {}, {"type": "cross_entropy"},
                                      {"type": "cross_entropy", "class_weighting": "none"}])
def test_default_value_and_gradient_are_bitwise_legacy_ce(settings):
    logits = torch.tensor([[1.2, -.6], [-.2, .4], [.5, .7]], requires_grad=True)
    expected_logits = logits.detach().clone().requires_grad_()
    labels = torch.tensor([0, 1, 0])
    actual = criterion(settings)(logits, labels)
    expected = F.cross_entropy(expected_logits, labels)
    actual.backward(); expected.backward()
    assert torch.equal(actual, expected)
    assert torch.equal(logits.grad, expected_logits.grad)


def test_focal_gamma_two_matches_hand_value_and_analytic_gradient():
    probabilities = torch.tensor([[.9, .1], [.35, .65], [.8, .2]], dtype=torch.float64)
    logits = probabilities.log().requires_grad_()
    labels = torch.tensor([0, 1, 1])
    actual = criterion({"type": "focal", "gamma": 2.0}).double()(logits, labels)
    targets = [.9, .65, .2]
    expected = sum(-(1 - p) ** 2 * math.log(p) for p in targets) / 3
    gradient = probabilities.clone()
    gradient[torch.arange(3), labels] -= 1
    for i, p in enumerate(targets):
        gradient[i] *= ((1 - p) ** 2 - 2 * p * (1 - p) * math.log(p)) / 3
    actual.backward()
    assert actual.item() == pytest.approx(expected, abs=1e-14)
    torch.testing.assert_close(logits.grad, gradient, rtol=1e-12, atol=1e-14)


def test_inverse_frequency_ce_uses_target_weight_sum_not_batch_size():
    loss = criterion({"type": "cross_entropy", "class_weighting": "inverse_frequency"}).double()
    # Three class-0 TRAIN windows and one class-1 window: w=[2/3, 2].
    weights = torch.tensor([2 / 3, 2.], dtype=torch.float32).double()
    assert loss.metadata["training_class_counts"] == [3, 1]
    assert loss.metadata["class_weights"] == weights.tolist()
    probabilities = torch.tensor([[.75, .25], [.4, .6], [.9, .1]], dtype=torch.float64)
    labels = torch.tensor([0, 1, 1])
    logits = probabilities.log().requires_grad_()
    actual = loss(logits, labels)
    target_weights = weights[labels]
    weighted_terms = target_weights * torch.tensor([-math.log(.75), -math.log(.6), -math.log(.1)],
                                                  dtype=torch.float64)
    expected = weighted_terms.sum() / target_weights.sum()
    gradient = probabilities.clone()
    gradient[torch.arange(3), labels] -= 1
    gradient *= (target_weights / target_weights.sum())[:, None]
    actual.backward()
    assert actual.item() == pytest.approx(expected.item(), abs=1e-14)
    assert abs(actual.item() - (weighted_terms.sum() / len(labels)).item()) > .1
    torch.testing.assert_close(logits.grad, gradient, rtol=1e-12, atol=1e-14)
    # Independently verify parity with the original nn.CrossEntropyLoss API.
    reference_logits = logits.detach().clone().requires_grad_()
    reference = nn.CrossEntropyLoss(weight=weights)(reference_logits, labels)
    reference.backward()
    assert torch.equal(actual, reference)
    assert torch.equal(logits.grad, reference_logits.grad)


def test_weights_count_train_windows_not_participants_or_batch_composition():
    data = records((0, 0, 0, 1, 1))
    # Deliberately vary subject counts independently of window counts.
    data[-1]["participant_id"] = "third-person"
    metadata = resolve_loss_metadata({"type": "cross_entropy", "class_weighting": "inverse_frequency"},
                                     data, num_classes=2)
    assert metadata["training_class_counts"] == [3, 2]
    assert metadata["training_records"] == 5
    assert metadata["class_weights"] == pytest.approx([5 / 6, 5 / 4])
    # Preserve the pinned trainer's tensor arithmetic, including float32
    # reciprocal/multiply rounding rather than rounding Python quotients.
    original_counts = torch.bincount(torch.tensor([0, 0, 0, 1, 1]), minlength=2)
    original_weights = 5 / (2 * original_counts.float().clamp(min=1))
    assert metadata["class_weights"] == original_weights.tolist()
    assert metadata["counts_source"] == "train_records_only"
    assert metadata["reduction"] == "target_weight_sum_mean"


@pytest.mark.parametrize("split", ["validation", "test", None])
def test_any_nontrain_record_is_rejected_instead_of_counted_or_silently_filtered(split):
    data = records()
    data.append(dict(data[0], example_id="nontrain", split=split))
    with pytest.raises(ValueError, match="only labeled training"):
        resolve_loss_metadata({"type": "cross_entropy", "class_weighting": "inverse_frequency"},
                              data, num_classes=2)


def test_absent_class_is_rejected_for_weights_but_legacy_ce_remains_supported():
    data = records((0, 0))
    with pytest.raises(ValueError, match="every class"):
        criterion({"type": "cross_entropy", "class_weighting": "inverse_frequency"}, data)
    assert criterion(None, data).metadata["absent_class_policy"] == "allowed"
    assert criterion({"type": "focal", "gamma": 2}, data).metadata["class_weights"] is None


@pytest.mark.parametrize("settings", ["focal", {"type": "unknown"}, {"type": "focal", "gamma": -1},
                                      {"type": "focal", "gamma": float("nan")},
                                      {"type": "focal", "gamma": True},
                                      {"type": "focal", "class_weighting": "inverse_frequency"},
                                      {"type": "cross_entropy", "weights": [1., 2.]},
                                      {"type": "cross_entropy", "class_weighting": "balanced"}])
def test_unsupported_loss_configuration_fails(settings):
    with pytest.raises(ValueError):
        criterion(settings)


@pytest.mark.parametrize("labels", [(0, 2), (0, -.5), (0, None), (0, True)])
def test_invalid_training_labels_fail(labels):
    with pytest.raises(ValueError):
        criterion(None, records(labels))


class TinyClassifier(nn.Module):
    num_classes = 2

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2, 3), nn.Tanh())
        self.classifier = nn.Linear(3, 2)

    def forward(self, inputs):
        return self.classifier(self.encoder(inputs["features"]))

    def metadata(self):
        return {"name": "loss-test-only", "num_classes": 2}


def collate(data):
    return {"inputs": {"features": torch.tensor([r["features"] for r in data])},
            "labels": torch.tensor([r["label"] for r in data])}


def stage_config(tmp_path, settings=None):
    config = base_config("text")
    config["training"].update(batch_size=4, lr=.01, weight_decay=0., max_grad_norm=None,
                              checkpoint_every=1, clip_scope="global")
    if settings is not None:
        config["training"]["loss"] = settings
    config["memory"]["capacity"] = 0
    config["runtime"] = {"device": "cpu", "smoke": True}
    config["data"]["root"] = str(tmp_path)
    return config


@pytest.mark.parametrize("settings", [{"type": "focal", "gamma": 2.0},
                                      {"type": "cross_entropy", "class_weighting": "inverse_frequency"}])
def test_stage_update_matches_hand_objective_and_saves_resolved_train_weights(tmp_path, settings):
    torch.set_num_threads(1)
    torch.manual_seed(47)
    model = TinyClassifier()
    expected_model = deepcopy(model)
    config = stage_config(tmp_path, settings)
    data = records()
    order = loop._permutation(len(data), config["seed"], "source", 0)
    values = collate([data[i] for i in order])
    logprob = expected_model(values["inputs"]).log_softmax(dim=1)
    target_logprob = logprob[torch.arange(len(data)), values["labels"]]
    if settings["type"] == "focal":
        expected_loss = (-(1 - target_logprob.exp()).square() * target_logprob).mean()
    else:
        weights = torch.tensor([2 / 3, 2.])[values["labels"]]
        expected_loss = -(target_logprob * weights).sum() / weights.sum()
    optimizer = torch.optim.AdamW(expected_model.parameters(), lr=.01, weight_decay=0.)
    expected_loss.backward(); optimizer.step()
    result = loop.train_stage(model, None, collate, data, ReservoirMemory(0), config,
                              tmp_path / "run", stage="source", epochs=1, method="sequential",
                              validate_fn=lambda *_: {"selection_score": .5})
    assert result["training_stats"]["current_loss_sum"] == pytest.approx(expected_loss.item(), rel=1e-6)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected_model.state_dict()[name], rtol=1e-6, atol=1e-7)
    assert result["training_stats"]["supervised_loss"] == result["supervised_loss"]
    for key in ["last_checkpoint", "best_checkpoint"]:
        saved = read_checkpoint(Path(result[key]))
        assert saved["supervised_loss"] == result["supervised_loss"]
        assert saved["supervised_loss"]["training_class_counts"] == [3, 1]


@pytest.mark.parametrize("method", ["er", "derpp", "smart_er", "smart_replay_adaptive", "sparse_replay", "mbpa"])
def test_nondefault_losses_cannot_silently_change_replay(tmp_path, method):
    config = stage_config(tmp_path, {"type": "focal", "gamma": 2})
    with pytest.raises(ValueError, match="sequential stages only"):
        loop.train_stage(TinyClassifier(), None, collate, records(), ReservoirMemory(0), config,
                         tmp_path / "run", stage="source", epochs=1, method=method,
                         validate_fn=lambda *_: {"selection_score": .5})
    assert not (tmp_path / "run").exists()


class Interrupted(RuntimeError):
    pass


def test_weighted_resume_and_loss_metadata_integrity(tmp_path):
    config = stage_config(tmp_path, {"type": "cross_entropy", "class_weighting": "inverse_frequency"})
    base = TinyClassifier()
    full, partial = deepcopy(base), deepcopy(base)
    kwargs = dict(stage="source", epochs=3, method="sequential",
                  validate_fn=lambda *_: {"selection_score": .5})
    loop.train_stage(full, None, collate, records(), ReservoirMemory(0), config, tmp_path / "full", **kwargs)

    def stop(event, info):
        if event == "epoch_end" and info["epoch"] == 1:
            raise Interrupted()

    with pytest.raises(Interrupted):
        loop.train_stage(partial, None, collate, records(), ReservoirMemory(0), config,
                         tmp_path / "partial", on_checkpoint=stop, **kwargs)
    loop.train_stage(partial, None, collate, records(), ReservoirMemory(0), config,
                     tmp_path / "partial", resume=True, **kwargs)
    for name, value in full.state_dict().items():
        assert torch.equal(value, partial.state_dict()[name])
    path = tmp_path / "partial" / "last.pt"
    saved = read_checkpoint(path)
    saved["supervised_loss"]["class_weights"][0] = 99.
    atomic_checkpoint(path, saved)
    with pytest.raises(ValueError, match="resolved supervised loss"):
        loop.train_stage(partial, None, collate, records(), ReservoirMemory(0), config,
                         tmp_path / "partial", resume=True, **kwargs)


@pytest.mark.parametrize("tie_break,selected_epoch", [("first", 1), ("latest", 3)])
def test_tied_checkpoint_selection_never_resets_strict_early_stopping(tmp_path, tie_break, selected_epoch):
    config = stage_config(tmp_path)
    config["training"].update(checkpoint_tie_break=tie_break, early_stopping={"min_epochs": 3, "patience": 2})
    model = TinyClassifier()

    def stop(event, info):
        if event == "epoch_end" and info["epoch"] == 2:
            raise Interrupted()

    kwargs = dict(stage="source", epochs=6, method="sequential",
                  validate_fn=lambda *_: {"selection_score": .5})
    with pytest.raises(Interrupted):
        loop.train_stage(model, None, collate, records(), ReservoirMemory(0), config,
                         tmp_path / "run", on_checkpoint=stop, **kwargs)
    result = loop.train_stage(model, None, collate, records(), ReservoirMemory(0), config,
                              tmp_path / "run", resume=True, **kwargs)
    assert result["early_stopped"] and result["epochs_completed"] == 3
    assert result["last_improvement_epoch"] == 1
    assert result["best_epoch"] == selected_epoch
    assert read_checkpoint(Path(result["best_checkpoint"]))["best_epoch"] == selected_epoch


def test_default_loss_resumes_legacy_checkpoint_without_new_metadata(tmp_path):
    config = stage_config(tmp_path)
    model = TinyClassifier()
    kwargs = dict(stage="source", epochs=1, method="sequential",
                  validate_fn=lambda *_: {"selection_score": .5})
    result = loop.train_stage(model, None, collate, records(), ReservoirMemory(0), config,
                              tmp_path / "run", **kwargs)
    path = Path(result["last_checkpoint"])
    old = read_checkpoint(path)
    old.pop("supervised_loss"); old.pop("last_improvement_epoch"); old.pop("checkpoint_tie_break")
    old["training_stats"].pop("supervised_loss")
    atomic_checkpoint(path, old)
    resumed = loop.train_stage(model, None, collate, records(), ReservoirMemory(0), config,
                               tmp_path / "run", resume=True, **kwargs)
    assert resumed["training_stats"]["current_batches"] == 1
    assert resumed["last_improvement_epoch"] == 1
    assert resumed["supervised_loss"]["class_weighting"] == "none"
