"""Matched replay exposure and bounded-memory protocol invariants.

These tests exercise the real stage loop with a small differentiable model.
They do not need a downloaded backbone, clinical records, or a GPU.
"""
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

from ccspeech.methods.memory import ReservoirMemory
from ccspeech.training import loop
from ccspeech.training.config import base_config, validate_config
from ccspeech.training.state import seed_everything


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(3, 8), nn.Tanh())
        self.classifier = nn.Linear(8, 2)
        self.forward_batch_sizes = []

    def encode(self, batch):
        return self.encoder(batch["features"])

    def forward(self, batch):
        self.forward_batch_sizes.append(len(batch["features"]))
        return self.classifier(self.encode(batch))

    def metadata(self):
        return {"name": "protocol-test-only", "pretrained": False}


def collate(records):
    return {"inputs": {"features": torch.tensor([row["features"] for row in records])},
            "labels": torch.tensor([row["label"] for row in records]), "records": records}


def examples(prefix, count):
    return [{"example_id": f"{prefix}-{i}", "participant_id": f"{prefix}-person-{i}",
             "domain": prefix, "split": "train", "label": i % 2,
             "features": [float(i + 1), float(i % 2), -0.5 if prefix == "old" else .5],
             "matched_transcript": f"synthetic paired text {i}"}
            for i in range(count)]


class TracedReservoir(ReservoirMemory):
    """Record membership at sampling/admission boundaries without changing RNG."""

    def __init__(self, capacity, seed):
        super().__init__(capacity, seed)
        self.admissions = []
        self.draws = []

    def add(self, record, logits=None, key=None):
        accepted = super().add(record, logits, key)
        self.admissions.append((record["example_id"], accepted, self.seen,
                                tuple(entry.example_id for entry in self.entries)))
        return accepted

    def _draw(self, selected):
        available = tuple(entry.example_id for entry in self.entries)
        ids = tuple(entry.example_id for entry in selected)
        assert set(ids) <= set(available)
        self.draws.append((self.seen, available, ids))

    def sample(self, count, *, purpose="replay"):
        selected = super().sample(count, purpose=purpose)
        if purpose == "replay":
            self._draw(selected)
        return selected

    def smart_sample(self, count, *, candidate_pool_size=32):
        selected, stats = super().smart_sample(count, candidate_pool_size=candidate_pool_size)
        self._draw(selected)
        return selected, stats


def test_matched_replay_has_identical_admissions_and_four_presentations_every_update(tmp_path):
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seed_everything(73)
        base = TinyClassifier()
        retrieval = deepcopy(base).eval().requires_grad_(False)
        source, target = examples("old", 4), examples("new", 6)
        memory = ReservoirMemory(4, seed=19)
        with torch.no_grad():
            inputs = collate(source)["inputs"]
            for row, logits, key in zip(source, base(inputs), retrieval.encode(inputs)):
                memory.add(row, logits, key)
        initial_memory = memory.state_dict()
        traces = []
        final_models = []
        for method in ("er", "derpp", "smart_er"):
            model = deepcopy(base)
            memory = TracedReservoir(4, seed=999)
            memory.load_state_dict(initial_memory)
            config = base_config("speech")
            config["method"] = method
            config["seed"] = 42
            config["protocol"]["replay_comparison"] = "matched_presentations_v1"
            config["memory"].update(capacity=4, replay_batch_size=2 if method == "derpp" else 4,
                                     total_replay_presentations_per_update=4, smart_candidate_pool=4,
                                     replay_microbatch_size=2)
            config["training"].update(batch_size=2, lr=.01, checkpoint_every=50,
                                       source_epochs=5, target_epochs=5, weight_decay=0.)
            config["runtime"] = {"device": "cpu", "smoke": True}
            config["data"]["root"] = str(tmp_path / "unused-data")
            seed_everything(91)
            result = loop.train_stage(model, retrieval, collate, target, memory, config,
                                      tmp_path / method, stage="target", epochs=5, method=method,
                                      validate_fn=lambda *_: {"selection_score": .5})
            stats = result["training_stats"]
            assert stats["current_batches"] == 15
            assert stats["current_presentations"] == 30
            assert stats["new_examples"] == stats["retrieval_presentations"] == 6
            assert stats["replay_presentations"] == 60
            assert stats["label_replay_presentations"] == (30 if method == "derpp" else 60)
            assert stats["distill_presentations"] == (30 if method == "derpp" else 0)
            assert stats["optimizer"]["gradient_batches"] == 15
            assert stats["sparse_replay_updates"] == 0
            assert memory.seen == 10 and len(memory.entries) == 4

            # Each newly encountered example is considered once, in epoch 0;
            # selection still runs before every current update in all 5 epochs.
            first_order = loop._permutation(6, 42, "target", 0)
            assert [event[0] for event in memory.admissions] == [target[i]["example_id"] for i in first_order]
            draws_per_step = 2 if method == "derpp" else 1
            assert len(memory.draws) == 15 * draws_per_step
            batch_buffers = []
            for step in range(15):
                draws = memory.draws[step * draws_per_step:(step + 1) * draws_per_step]
                assert sum(len(event[2]) for event in draws) == 4
                assert all(event[0] == min(4 + step * 2, 10) for event in draws)
                assert all(event[1] == draws[0][1] for event in draws)
                batch_buffers.append(draws[0][1])
                if step < 3:
                    current_ids = {target[i]["example_id"] for i in first_order[step * 2:step * 2 + 2]}
                    assert all(not current_ids.intersection(event[1]) for event in draws)
            traces.append((memory.admissions, batch_buffers, memory.rng.getstate(),
                           [entry.record for entry in memory.entries]))
            final_models.append(deepcopy(model.state_dict()))
        # Replay selection consumes a separate RNG from reservoir admission.
        # Paired methods therefore see identical buffer contents over time even
        # though their losses/draws legitimately produce different model states.
        assert traces[0] == traces[1] == traces[2]
        assert any(not torch.equal(final_models[0][name], final_models[1][name])
                   for name in final_models[0])
    finally:
        torch.set_num_threads(original_threads)


@pytest.mark.parametrize("method", ["er", "smart_er"])
def test_replay_microbatching_preserves_mean_loss_and_single_optimizer_update(tmp_path, method):
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seed_everything(61)
        base = TinyClassifier()
        retrieval = deepcopy(base).eval().requires_grad_(False)
        source, target = examples("old", 4), examples("new", 2)
        memory = ReservoirMemory(4, seed=19)
        with torch.no_grad():
            inputs = collate(source)["inputs"]
            for row, logits, key in zip(source, base(inputs), retrieval.encode(inputs)):
                memory.add(row, logits, key)
        initial_memory = memory.state_dict()
        outputs = []
        for microbatch in (4, 2):
            model = deepcopy(base)
            model.forward_batch_sizes.clear()
            memory = ReservoirMemory(4)
            memory.load_state_dict(initial_memory)
            config = base_config("speech")
            config["method"] = method
            config["protocol"]["replay_comparison"] = "matched_presentations_v1"
            config["memory"].update(capacity=4, replay_batch_size=4, replay_microbatch_size=microbatch,
                                     total_replay_presentations_per_update=4, smart_candidate_pool=4)
            config["training"].update(batch_size=2, lr=.001, checkpoint_every=50, weight_decay=0.)
            config["runtime"] = {"device": "cpu", "smoke": True}
            config["data"]["root"] = str(tmp_path / "unused-data")
            result = loop.train_stage(model, retrieval, collate, target, memory, config,
                                      tmp_path / str(microbatch), stage="target", epochs=1, method=method,
                                      validate_fn=lambda *_: {"selection_score": .5})
            stats = result["training_stats"]
            assert stats["replay_presentations"] == stats["label_replay_presentations"] == 4
            assert stats["current_batches"] == stats["optimizer"]["gradient_batches"] == 1
            assert model.forward_batch_sizes == [2] + [microbatch] * (4 // microbatch)
            outputs.append((deepcopy(model.state_dict()), stats["objective_sum"]))
        assert outputs[0][1] == pytest.approx(outputs[1][1], abs=1e-7)
        for name in outputs[0][0]:
            torch.testing.assert_close(outputs[0][0][name], outputs[1][0][name], atol=1e-7, rtol=1e-7)
    finally:
        torch.set_num_threads(original_threads)


def test_smart_retrieval_needs_only_current_buffer_not_discarded_history(monkeypatch):
    memory = ReservoirMemory(4, seed=23)
    all_ids = set()
    for row in examples("history", 40):
        all_ids.add(row["example_id"])
        row["_audio_file"] = "/nonexistent/private/audio.wav"
        memory.add(row, torch.tensor([.2, -.2]), torch.tensor(row["features"]))
    # A portable buffer snapshot is sufficient even with history files absent.
    restored = ReservoirMemory(4, seed=999)
    restored.load_state_dict(memory.state_dict())
    legal = {entry.example_id for entry in restored.entries}
    discarded = all_ids - legal
    assert discarded
    membership = [entry.record.copy() for entry in restored.entries]
    admission_rng = restored.rng.getstate()

    def no_history_access(*args, **kwargs):
        pytest.fail("Smart retrieval tried to load external history instead of stored keys")

    with monkeypatch.context() as patch:
        patch.setattr("builtins.open", no_history_access)
        patch.setattr(Path, "open", no_history_access)
        patch.setattr(torch, "load", no_history_access)
        for _ in range(5):
            selected, stats = restored.smart_sample(3, candidate_pool_size=32)
            chosen = {entry.example_id for entry in selected}
            assert chosen <= legal and not chosen.intersection(discarded)
            assert stats["candidate_count"] == 4
            assert stats["selected_count"] == 3
    assert restored.seen == 40
    assert [entry.record for entry in restored.entries] == membership
    assert restored.rng.getstate() == admission_rng


@pytest.mark.parametrize("split", ["validation", "test"])
def test_smart_retrieval_rejects_nontraining_candidates(split):
    memory = ReservoirMemory(4)
    row = examples("stored", 1)[0]
    memory.add(row, key=torch.tensor(row["features"]))
    memory.entries[0].record["split"] = split
    with pytest.raises(ValueError, match="training records only"):
        memory.smart_sample(1)


def matched_config(method="er"):
    config = base_config("speech")
    config["method"] = method
    config["protocol"]["replay_comparison"] = "matched_presentations_v1"
    config["memory"].update(total_replay_presentations_per_update=4,
                             replay_batch_size=2 if method == "derpp" else 4,
                             replay_microbatch_size=2)
    return config


@pytest.mark.parametrize("method", ["er", "derpp", "smart_er"])
def test_valid_matched_replay_protocol_accepts_method_specific_draw_sizes(method):
    validate_config(matched_config(method))


@pytest.mark.parametrize("method,size", [("er", 2), ("smart_er", 2), ("derpp", 4)])
def test_matched_replay_rejects_unequal_method_exposure(method, size):
    config = matched_config(method)
    config["memory"]["replay_batch_size"] = size
    with pytest.raises(ValueError, match="presentation budget"):
        validate_config(config)


@pytest.mark.parametrize("budget", [None, True, 3, 8])
def test_matched_replay_rejects_changed_or_missing_declared_budget(budget):
    config = matched_config()
    config["memory"]["total_replay_presentations_per_update"] = budget
    with pytest.raises(ValueError, match="four replay presentations"):
        validate_config(config)


@pytest.mark.parametrize("microbatch", [True, 0, -1, 1.5])
def test_matched_replay_rejects_invalid_microbatch(microbatch):
    config = matched_config()
    config["memory"]["replay_microbatch_size"] = microbatch
    with pytest.raises(ValueError, match="replay_microbatch_size"):
        validate_config(config)
