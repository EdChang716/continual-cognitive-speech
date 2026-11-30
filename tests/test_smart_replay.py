"""Behavioral checks for balanced representative replay selection."""
from collections import Counter
from copy import deepcopy

import pytest
import torch

from ccspeech.methods.memory import ReservoirMemory


def add(memory, identifier, label, key, participant=None):
    record = {"example_id": str(identifier), "label": label, "split": "train"}
    if participant is not None:
        record["participant_id"] = participant
    memory.add(record, key=torch.tensor(key, dtype=torch.float32))


def test_balanced_replay_uses_minority_class_without_changing_reservoir():
    memory = ReservoirMemory(53, seed=11)
    for i in range(53):
        add(memory, i, int(i >= 50), [1., i / 50], participant=f"p{i}")
    before = deepcopy(memory.state_dict())
    selected, stats = memory.smart_sample(6, candidate_pool_size=12)
    assert Counter(entry.record["label"] for entry in selected) == {0: 3, 1: 3}
    assert len({entry.example_id for entry in selected}) == 6
    assert stats["candidate_count"] == 12
    assert stats["selected_count"] == 6
    assert stats["participant_repeats"] == 0
    assert stats["candidate_classes"] == stats["selected_classes"] == 2
    after = memory.state_dict()
    assert before["rng_state"] == after["rng_state"]  # Admission is independent.
    assert before["local_rng_state"] == after["local_rng_state"]
    assert memory.seen == 53
    assert [entry["record"] for entry in before["entries"]] == [entry["record"] for entry in after["entries"]]
    assert all(torch.equal(a["key"], b["key"]) for a, b in zip(before["entries"], after["entries"]))


def test_participant_preference_avoids_overlapping_windows_when_feasible():
    memory = ReservoirMemory(6, seed=7)
    for i, person in enumerate(["a", "a", "a", "b", "c", "c"]):
        add(memory, i, 0, [1., float(i)], participant=person)
    selected, stats = memory.smart_sample(3, candidate_pool_size=6)
    assert {entry.record["participant_id"] for entry in selected} == {"a", "b", "c"}
    assert stats["participant_repeats"] == 0
    selected, stats = memory.smart_sample(6, candidate_pool_size=6)
    assert len({entry.example_id for entry in selected}) == 6
    assert stats["participant_repeats"] == 3


def test_first_class_representative_then_farthest_fixed_key():
    memory = ReservoirMemory(3, seed=4)
    add(memory, "left", 0, [0., -1.])
    add(memory, "center", 0, [1., 0.])
    add(memory, "right", 0, [0., 1.])
    selected, stats = memory.smart_sample(3, candidate_pool_size=3)
    assert selected[0].example_id == "center"
    assert {entry.example_id for entry in selected[1:]} == {"left", "right"}
    assert stats["participant_repeats"] == 0  # Text/example IDs are separate units.


def test_evaluation_calls_do_not_change_smart_selection_or_reservoir_admission():
    first, second = ReservoirMemory(12, 3), ReservoirMemory(12, 3)
    for i in range(40):
        for memory in (first, second):
            add(memory, i, i % 2, [1., i / 40], participant=f"p{i // 2}")
        first.sample(4, purpose="local")
    global_state = torch.get_rng_state().clone()
    for _ in range(5):
        a, a_stats = first.smart_sample(4, candidate_pool_size=8)
        b, b_stats = second.smart_sample(4, candidate_pool_size=8)
        assert [entry.example_id for entry in a] == [entry.example_id for entry in b]
        assert a_stats == b_stats
        first.sample(10, purpose="local")
    assert torch.equal(torch.get_rng_state(), global_state)
    assert [entry.example_id for entry in first.entries] == [entry.example_id for entry in second.entries]


def test_checkpoint_restores_smart_selection_and_future_admission_exactly():
    original = ReservoirMemory(9, 23)
    for i in range(20):
        add(original, i, i % 2, [1., float(i)])
    original.smart_sample(3, candidate_pool_size=7)
    restored = ReservoirMemory(9, 999)
    restored.load_state_dict(original.state_dict())
    for i in range(20, 30):
        a, a_stats = original.smart_sample(3, candidate_pool_size=7)
        b, b_stats = restored.smart_sample(3, candidate_pool_size=7)
        assert [entry.example_id for entry in a] == [entry.example_id for entry in b]
        assert a_stats == b_stats
        for memory in (original, restored):
            add(memory, i, i % 2, [1., float(i)])
    assert [entry.example_id for entry in original.entries] == [entry.example_id for entry in restored.entries]


def test_zero_and_small_reservoirs_and_invalid_selection_inputs():
    memory = ReservoirMemory(2)
    assert memory.smart_sample(2)[0] == []
    add(memory, 0, 0, [0., 0.])
    selected, stats = memory.smart_sample(5, candidate_pool_size=5)
    assert len(selected) == 1 and stats["candidate_count"] == 1
    assert memory.smart_sample(0)[0] == []
    for count, pool in [(-1, 32), (True, 32), (2, 1), (1, 0), (1, True), (1, 1.5)]:
        with pytest.raises(ValueError):
            memory.smart_sample(count, candidate_pool_size=pool)
    memory.entries[0].record["split"] = "validation"
    with pytest.raises(ValueError, match="training"):
        memory.smart_sample(1)


def test_missing_or_incompatible_keys_fail_before_sampling():
    memory = ReservoirMemory(2)
    memory.add({"example_id": "a", "label": 0, "split": "train"})
    before = memory.replay_rng.getstate()
    with pytest.raises(ValueError, match="fixed key"):
        memory.smart_sample(1)
    assert memory.replay_rng.getstate() == before
    memory.entries.clear()
    add(memory, "a", 0, [1., 0.])
    add(memory, "b", 1, [1., 0., 0.])
    with pytest.raises(ValueError, match="dimensions"):
        memory.smart_sample(1)
