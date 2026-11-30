"""Shared-loop semantics required by speech_vast_v2 (r4), on a real tiny BERT.

Covers StepLR, minimum-epoch/patience early stopping (including resume at a
durable early-stop boundary), ER replay weight, DER++ coefficient algebra,
first-encounter auxiliary reservoirs without RNG perturbation, adaptive Smart
full-pass allocation and exact resume, and sparse-trigger counts at v4 sizes.
"""
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from ccspeech.methods.memory import ReservoirMemory
from ccspeech.methods.smart_replay import AdaptiveSmartController, lambda_step, time_weight
from ccspeech.models import build_model, configure_updates
from ccspeech.training import loop
from ccspeech.training.config import base_config
from ccspeech.training.data import make_collator
from ccspeech.training.state import read_checkpoint, seed_everything

SMART = {"gamma": .9467685862873171, "delta_rho": 1.1179984898909545, "controller_interval": 2,
         "initial_replay_fraction": .2, "step_anchor": .5, "logical_batch_size": 4,
         "minimum_current_examples_per_update": 1, "maximum_replay_fraction": .75}


def _config(tmp_path, dropout=0.):
    tmp_path.mkdir(parents=True, exist_ok=True)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ngood\nbad\nreview\nnew\nold\n")
    config = base_config("text")
    config["model"] = {"modality": "text", "name": "offline-tiny-bert", "pretrained": False,
                       "vocab_file": str(vocab),
                       "random_config": {"vocab_size": 16, "hidden_size": 12, "num_hidden_layers": 2,
                                         "num_attention_heads": 2, "intermediate_size": 20,
                                         "max_position_embeddings": 32, "hidden_dropout_prob": dropout,
                                         "attention_probs_dropout_prob": dropout}}
    config["training"].update(batch_size=2, lr=.005, checkpoint_every=1, max_length=12, weight_decay=0.,
                              max_grad_norm=1., clip_scope="global")
    config["memory"] = {"capacity": 0, "replay_microbatch_size": 2}
    config["runtime"] = {"device": "cpu", "smoke": True}
    config["data"]["root"] = str(tmp_path / "data")
    config["seed"] = 31
    return config


def _records(count, prefix="new", label_mod=2):
    return [{"example_id": f"{prefix}-{i}", "split": "train", "domain": prefix,
             "text": f"{prefix} good review" if i % 2 else f"{prefix} bad review", "label": i % label_mod}
            for i in range(count)]


def _model(config, seed=17):
    torch.set_num_threads(1)
    seed_everything(seed)
    model = build_model(config["model"], 2)
    configure_updates(model, {"policy": "full"})
    retrieval = deepcopy(model).eval().requires_grad_(False)
    return model, retrieval, make_collator(config["model"], max_length=12)


def _seed_memory(model, retrieval, collator, records, capacity, seed=23):
    memory = ReservoirMemory(capacity, seed=seed)
    values = collator(records)
    model.eval()
    with torch.no_grad():
        logits, keys = model(values["inputs"]), retrieval.encode(values["inputs"])
    for record, logit, key in zip(records, logits, keys):
        memory.add(record, logit, key)
    return memory


def _scripted(scores):
    calls = []

    def evaluate(model, memory):
        calls.append(len(calls))
        return {"selection_score": scores[min(len(calls) - 1, len(scores) - 1)]}
    evaluate.calls = calls
    return evaluate


def _state(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _same(first, second):
    return first.keys() == second.keys() and all(torch.equal(first[k], second[k]) for k in first)


class Crash(RuntimeError):
    pass


class CrashingCollator:
    """Raise on the N-th call to simulate a host failure mid-epoch."""
    def __init__(self, inner, at):
        self.inner, self.at, self.calls = inner, at, 0

    def __call__(self, records):
        self.calls += 1
        if self.calls == self.at:
            raise Crash("injected")
        return self.inner(records)


# ------------------------------------------------------------- schedule/stop
def test_steplr_factor_is_applied_per_epoch_and_recorded(tmp_path):
    config = _config(tmp_path)
    config["training"]["lr_schedule"] = {"type": "step", "step_size": 2, "gamma": .1}
    model, _, collator = _model(config)
    seen = []

    def hook(event, info):
        if event == "epoch_end":
            state = read_checkpoint(Path(info["directory"]) / "last.pt")
            seen.append(state["optimizer_state"]["fast"]["param_groups"][0]["lr"])
    loop.train_stage(model, None, collator, _records(4), ReservoirMemory(0), config, tmp_path / "s",
                     stage="source", epochs=5, method="sequential", validate_fn=_scripted([.5]),
                     on_checkpoint=hook)
    assert seen == pytest.approx([.005, .005, .0005, .0005, .00005])
    assert loop.scheduled_lr_factor({"type": "step", "step_size": 3, "gamma": .1}, 6) == pytest.approx(.01)
    with pytest.raises(ValueError):
        loop.scheduled_lr_factor({"type": "cosine"}, 0)


@pytest.mark.parametrize("scores,expected_epochs,best_epoch,stopped", [
    ([.1 * i for i in range(1, 11)], 10, 10, False),        # monotonically improving: no stop
    ([.5, .6, .55, .55, .55, .55, .55, .55], 5, 2, True),    # minimum 5 dominates patience
    ([.5, .6, .61, .7, .6, .6, .6, .6, .6, .6], 7, 4, True),  # patience 3 after epoch 4
])
def test_minimum_epoch_and_patience_early_stopping(tmp_path, scores, expected_epochs, best_epoch, stopped):
    config = _config(tmp_path)
    config["training"]["early_stopping"] = {"min_epochs": 5, "patience": 3}
    model, _, collator = _model(config)
    result = loop.train_stage(model, None, collator, _records(4), ReservoirMemory(0), config, tmp_path / "s",
                              stage="source", epochs=10, method="sequential", validate_fn=_scripted(scores))
    assert result["epochs_completed"] == expected_epochs
    assert result["best_epoch"] == best_epoch
    assert result["early_stopped"] is stopped
    assert result["training_stats"]["current_presentations"] == 4 * expected_epochs
    assert read_checkpoint(Path(result["best_checkpoint"]))["best_epoch"] == best_epoch


def test_resume_at_durable_early_stop_boundary_matches_uninterrupted(tmp_path):
    config = _config(tmp_path)
    config["training"]["early_stopping"] = {"min_epochs": 5, "patience": 3}
    scores = [.5, .6, .55, .55, .55, .55, .55, .55, .55, .55]
    model, _, collator = _model(config)
    baseline = loop.train_stage(model, None, collator, _records(4), ReservoirMemory(0), config, tmp_path / "a",
                                stage="source", epochs=10, method="sequential", validate_fn=_scripted(scores))
    expected = _state(model)

    def crash(event, info):
        if event == "epoch_end" and info["epoch"] == 5:
            raise Crash("after durable early-stop save")
    model, _, collator = _model(config)
    with pytest.raises(Crash):
        loop.train_stage(model, None, collator, _records(4), ReservoirMemory(0), config, tmp_path / "b",
                         stage="source", epochs=10, method="sequential", validate_fn=_scripted(scores),
                         on_checkpoint=crash)
    assert read_checkpoint(tmp_path / "b" / "last.pt")["early_stopped"]
    model, _, collator = _model(config, seed=99)  # Different init: resume must restore everything.
    resumed = loop.train_stage(model, None, collator, _records(4), ReservoirMemory(0), config, tmp_path / "b",
                               stage="source", epochs=10, method="sequential", validate_fn=_scripted(scores),
                               resume=True)
    assert resumed["epochs_completed"] == baseline["epochs_completed"] == 5
    assert resumed["training_stats"]["current_presentations"] == baseline["training_stats"]["current_presentations"]
    assert _same(_state(model), expected)


# -------------------------------------------------------- source reservoirs
def test_auxiliary_reservoirs_fill_once_and_do_not_perturb_training_rng(tmp_path):
    config = _config(tmp_path, dropout=.1)  # Dropout makes RNG perturbation observable.
    records = _records(10)
    model, _, collator = _model(config)
    loop.train_stage(model, None, collator, records, ReservoirMemory(0), config, tmp_path / "plain",
                     stage="source", epochs=3, method="sequential", validate_fn=_scripted([.5]))
    plain = _state(model)
    model, retrieval, collator = _model(config)
    reservoirs = [ReservoirMemory(size, seed=100 + size) for size in (1, 2, 3, 4)]
    loop.train_stage(model, retrieval, collator, records, ReservoirMemory(0), config, tmp_path / "aux",
                     stage="source", epochs=3, method="sequential", validate_fn=_scripted([.5]),
                     admission_memories=reservoirs)
    assert _same(_state(model), plain)
    for size, reservoir in zip((1, 2, 3, 4), reservoirs):
        assert reservoir.seen == len(records)  # Three epochs, one admission each.
        assert len(reservoir) == size
        assert all(entry.key is not None and entry.logits is not None for entry in reservoir.entries)
        assert len({entry.example_id for entry in reservoir.entries}) == size
    saved = read_checkpoint(tmp_path / "aux" / "last.pt")["admission_memory_states"]
    assert [state["seen"] for state in saved] == [10, 10, 10, 10]


def test_source_with_reservoirs_resumes_exactly_mid_epoch(tmp_path):
    config = _config(tmp_path, dropout=.1)
    config["training"]["lr_schedule"] = {"type": "step", "step_size": 1, "gamma": .5}
    records = _records(9)
    model, retrieval, collator = _model(config)
    reservoirs = [ReservoirMemory(size, seed=7 + size) for size in (2, 3)]
    loop.train_stage(model, retrieval, collator, records, ReservoirMemory(0), config, tmp_path / "a",
                     stage="source", epochs=2, method="sequential", validate_fn=_scripted([.5, .7]),
                     admission_memories=reservoirs)
    expected, expected_memory = _state(model), [r.state_dict() for r in reservoirs]
    model, retrieval, collator = _model(config)
    crashing = CrashingCollator(collator, at=4)  # Mid first epoch.
    with pytest.raises(Crash):
        loop.train_stage(model, retrieval, crashing, records, ReservoirMemory(0), config, tmp_path / "b",
                         stage="source", epochs=2, method="sequential", validate_fn=_scripted([.5, .7]),
                         admission_memories=[ReservoirMemory(size, seed=7 + size) for size in (2, 3)])
    model, retrieval, collator = _model(config, seed=5)
    resumed = [ReservoirMemory(size, seed=7 + size) for size in (2, 3)]
    loop.train_stage(model, retrieval, collator, records, ReservoirMemory(0), config, tmp_path / "b",
                     stage="source", epochs=2, method="sequential", validate_fn=_scripted([.5, .7]),
                     admission_memories=resumed, resume=True)
    assert _same(_state(model), expected)
    for state, reservoir in zip(expected_memory, resumed):
        assert reservoir.seen == state["seen"] and reservoir.rng.getstate() == state["rng_state"]
        assert [e.example_id for e in reservoir.entries] == [e["record"]["example_id"] for e in state["entries"]]


# ----------------------------------------------------------- ER / DER++
def _replay_setup(tmp_path, method, **memory):
    config = _config(tmp_path)
    config["memory"].update(capacity=6, replay_batch_size=4, **memory)
    model, retrieval, collator = _model(config)
    old = _records(6, prefix="old")
    seeded = _seed_memory(model, retrieval, collator, old, 6)
    return config, model, retrieval, collator, seeded


def test_er_replay_weight_scales_the_replay_term_exactly(tmp_path):
    results = {}
    for weight in (0., .7525521892463037, 1.):
        config, model, retrieval, collator, memory = _replay_setup(tmp_path / str(weight), "er",
                                                                   replay_ce_weight=weight)
        probe = deepcopy(memory)
        initial = deepcopy(model)
        entries = probe.sample(4)
        values = collator([entry.record for entry in entries])
        initial.eval()  # Dropout is zero; train/eval forward are identical.
        with torch.no_grad():
            replay_ce = float(F.cross_entropy(initial(values["inputs"]), values["labels"]))
        result = loop.train_stage(model, retrieval, collator, _records(2), memory, config, tmp_path / f"er{weight}",
                                  stage="target", epochs=1, method="er", validate_fn=_scripted([.5]))
        stats = result["training_stats"]
        assert stats["objective_sum"] - stats["current_loss_sum"] == pytest.approx(weight * replay_ce, rel=1e-5)
        results[weight] = _state(model)
    config, model, retrieval, collator, memory = _replay_setup(tmp_path / "seq", "sequential")
    loop.train_stage(model, retrieval, collator, _records(2), memory, config, tmp_path / "seq-run",
                     stage="target", epochs=1, method="sequential", validate_fn=_scripted([.5]))
    assert _same(results[0.], _state(model))  # Zero weight == no replay gradient.
    assert not _same(results[1.], results[.7525521892463037])


def test_derpp_mean_mse_alpha_matches_sample_mean_class_sum_coefficient():
    old_coefficient = 0.3363768999924411
    alpha = 0.6727537999848822
    assert alpha == pytest.approx(2 * old_coefficient, abs=1e-15)
    generator = torch.Generator().manual_seed(3)
    predictions, stored = torch.randn(5, 2, generator=generator), torch.randn(5, 2, generator=generator)
    converted = alpha * F.mse_loss(predictions, stored)
    historical = old_coefficient * (predictions - stored).square().sum(dim=1).mean()
    assert float(converted) == pytest.approx(float(historical), rel=1e-6)


def test_derpp_loss_components_use_alpha_and_beta(tmp_path):
    alpha, beta = 0.6727537999848822, 0.762724222601884
    config, model, retrieval, collator, memory = _replay_setup(tmp_path, "derpp", alpha=alpha, beta=beta)
    config["memory"]["replay_batch_size"] = 2
    probe = deepcopy(memory)
    initial = deepcopy(model).eval()
    distill, labeled = probe.sample(2), probe.sample(2)
    with torch.no_grad():
        values = collator([entry.record for entry in distill])
        mse = F.mse_loss(initial(values["inputs"]), torch.stack([entry.logits for entry in distill]))
        values = collator([entry.record for entry in labeled])
        ce = F.cross_entropy(initial(values["inputs"]), values["labels"])
    result = loop.train_stage(model, retrieval, collator, _records(2), memory, config, tmp_path / "d",
                              stage="target", epochs=1, method="derpp", validate_fn=_scripted([.5]))
    stats = result["training_stats"]
    assert stats["objective_sum"] - stats["current_loss_sum"] == pytest.approx(float(alpha * mse + beta * ce), rel=1e-5)
    assert stats["distill_presentations"] == stats["label_replay_presentations"] == 2


# --------------------------------------------------------------- Smart
def test_smart_controller_math_allocation_and_state_roundtrip():
    assert time_weight(50, 100, 1.1179984898909545) == pytest.approx(torch.exp(torch.tensor(-.5589992449454773)).item())
    assert lambda_step(.2, 2., 1., 1., 1., .1, .75) > .2      # memory gradient dominates: more replay
    assert lambda_step(.2, .1, 1., -1., .5, .1, .75) < .2     # small/conflicting memory gradient: less
    assert lambda_step(.7, 10., 1., 1., 1., 1., .75) == .75   # declared replay cap
    controller = AdaptiveSmartController(dict(SMART, initial_replay_fraction=.75), 100, seed=1)
    for _ in range(50):
        current, replay = controller.allocate(10, 31)
        assert current >= 1 and replay <= 3 and current + replay == 4
    assert controller.allocate(1, 31)[0] == 1
    assert controller.allocate(5, 0) == (4, 0)
    clone = AdaptiveSmartController(dict(SMART, initial_replay_fraction=.75), 100, seed=1)
    clone.load_state_dict(controller.state_dict())
    assert [clone.allocate(9, 31) for _ in range(10)] == [controller.allocate(9, 31) for _ in range(10)]
    with pytest.raises(ValueError):
        AdaptiveSmartController(dict(SMART, maximum_replay_fraction=1.), 10, seed=1)
    with pytest.raises(ValueError):
        AdaptiveSmartController(dict(SMART, unexpected=1), 10, seed=1)


def _smart(tmp_path, collator_wrapper=None, resume=False, seed=17, directory="smart"):
    config = _config(tmp_path)
    config["memory"].update(capacity=6, smart=dict(SMART))
    config["training"]["lr_schedule"] = {"type": "step", "step_size": 1, "gamma": .5}
    model, retrieval, collator = _model(config)
    memory = _seed_memory(model, retrieval, collator, _records(6, prefix="old", label_mod=2), 6)
    if seed != 17:
        model, retrieval, collator = _model(config, seed=seed)
    result = loop.train_stage(model, retrieval, collator_wrapper(collator) if collator_wrapper else collator,
                              _records(9), memory, config, tmp_path / directory, stage="target", epochs=2,
                              method="smart_replay_adaptive", validate_fn=_scripted([.5, .6]), resume=resume)
    return result, model, memory


def test_smart_consumes_prescribed_stream_with_adaptive_variable_updates(tmp_path):
    result, _, memory = _smart(tmp_path)
    stats, controller = result["training_stats"], result["smart_controller"]
    assert stats["smart_current_presentations"] == stats["current_presentations"] == 2 * 9
    assert stats["smart_updates"] == controller["realised"]["updates"]
    assert stats["smart_replay_presentations"] == controller["realised"]["replay"] > 0
    assert stats["smart_updates"] < 2 * 9  # Batches of up to four mixed windows.
    assert controller["realised"]["controller_steps"] > 0
    assert any(entry["event"] == "update" and entry["lambda"] != entry["lambda_prev"]
               for entry in controller["trajectory"])
    assert stats["smart_controller_seconds"] >= 0
    assert memory.seen == 6 + 9  # Each target window admitted once despite two passes.


def test_smart_interrupted_resume_matches_uninterrupted(tmp_path):
    baseline, model, memory = _smart(tmp_path, directory="a")
    expected = _state(model)
    with pytest.raises(Crash):
        _smart(tmp_path, collator_wrapper=lambda c: CrashingCollator(c, at=9), directory="b")
    resumed, model2, memory2 = _smart(tmp_path, resume=True, seed=4, directory="b")
    assert _same(_state(model2), expected)
    assert resumed["smart_controller"] == baseline["smart_controller"]
    assert [e.example_id for e in memory2.entries] == [e.example_id for e in memory.entries]
    assert memory2.replay_rng.getstate() == memory.replay_rng.getstate()


# ------------------------------------------------------- MbPA sparse replay
@pytest.mark.parametrize("target_windows,triggers", [(309, 3), (266, 2)])
def test_sparse_global_replay_triggers_on_unique_new_windows_only(tmp_path, target_windows, triggers):
    config = _config(tmp_path)
    config["memory"].update(capacity=27, sparse_frequency=100, sparse_batch_size=8, sparse_microbatch_size=2)
    model, retrieval, collator = _model(config)
    memory = _seed_memory(model, retrieval, collator, _records(27, prefix="old"), 27)
    result = loop.train_stage(model, retrieval, collator, _records(target_windows), memory, config, tmp_path / "m",
                              stage="target", epochs=2, method="mbpa_speech", validate_fn=_scripted([.5]))
    stats = result["training_stats"]
    assert stats["sparse_replay_updates"] == triggers
    assert stats["sparse_replay_presentations"] == 8 * triggers
    assert stats["new_examples"] == target_windows and memory.seen == 27 + target_windows
