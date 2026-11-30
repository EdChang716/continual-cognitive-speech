"""Reservoir memory with immutable historical logits and fixed retrieval keys."""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json
import random
from numbers import Integral
from typing import Any

import torch


@dataclass
class MemoryEntry:
    record: dict[str, Any]
    logits: torch.Tensor | None = None
    key: torch.Tensor | None = None

    @property
    def example_id(self) -> str:
        value = self.record.get("example_id", self.record.get("segment_id"))
        if value is None:
            raise ValueError("Memory records require example_id or segment_id")
        return str(value)


class ReservoirMemory:
    """Uniform reservoir over the presented training stream.

    The engine must call ``add`` once per newly encountered training example,
    not again on replay or later optimization epochs. Records reference the
    immutable raw text/audio; only admitted records may be loaded for replay.
    """

    def __init__(self, capacity: int, seed: int = 42):
        if not isinstance(capacity, Integral) or isinstance(capacity, bool) or capacity < 0:
            raise ValueError("Memory capacity must be a nonnegative integer")
        self.capacity = int(capacity)
        self.seen = 0
        self.entries: list[MemoryEntry] = []
        self.rng = random.Random(seed)
        self.replay_rng = random.Random(seed + 1_000_003)
        self.local_rng = random.Random(seed + 2_000_003)

    def __len__(self) -> int:
        return len(self.entries)

    @staticmethod
    def _vector(value: torch.Tensor | None) -> torch.Tensor | None:
        if value is None:
            return None
        value = value.detach().to(device="cpu", dtype=torch.float32).flatten().clone()
        if not value.numel() or not torch.isfinite(value).all():
            raise ValueError("Memory vectors must be finite and nonempty")
        return value

    def add(self, record: dict, logits: torch.Tensor | None = None,
            key: torch.Tensor | None = None) -> bool:
        if record.get("split") != "train":
            raise ValueError("Only explicit training records may enter memory")
        if "label" not in record or record["label"] is None:
            raise ValueError("Memory records require training labels")
        entry = MemoryEntry(copy.deepcopy(record), self._vector(logits), self._vector(key))
        entry.example_id  # Validate the identifier before consuming the stream.
        self.seen += 1
        if not self.capacity:
            return False
        if len(self.entries) < self.capacity:
            self.entries.append(entry)
            return True
        candidate = self.rng.randrange(self.seen)
        if candidate < self.capacity:
            self.entries[candidate] = entry
            return True
        return False

    def sample(self, count: int, *, purpose: str = "replay") -> list[MemoryEntry]:
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 0:
            raise ValueError("Sample count must be a nonnegative integer")
        if purpose not in {"replay", "local"}:
            raise ValueError("Sampling purpose must be replay or local")
        # Evaluation frequency must not change reservoir admission or subsequent
        # global replay draws. Use the local stream for random-query controls.
        rng = self.replay_rng if purpose == "replay" else self.local_rng
        return rng.sample(self.entries, min(count, len(self.entries)))

    def nearest(self, query_key: torch.Tensor, count: int) -> list[MemoryEntry]:
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 0:
            raise ValueError("Neighbor count must be a nonnegative integer")
        if not count or not self.entries:
            return []
        if any(entry.key is None for entry in self.entries):
            raise ValueError("Nearest retrieval requires a key for every memory entry")
        query = self._vector(query_key)
        keys = torch.stack([entry.key for entry in self.entries])
        if query.shape != keys.shape[1:]:
            raise ValueError("Query and stored retrieval key dimensions differ")
        distances = (keys - query).square().sum(dim=1)
        # Stable sort provides deterministic tie breaking in reservoir slot order.
        indices = torch.argsort(distances, stable=True)[:min(count, len(self.entries))]
        return [self.entries[int(i)] for i in indices]

    def smart_sample(self, count: int, *, candidate_pool_size: int = 32) -> tuple[list[MemoryEntry], dict]:
        """Select replay from a class-stratified candidate pool of stored keys.

        This is an experimental balanced/diverse sampling heuristic, not MIR
        or another paper's algorithm. Reservoir admission is unchanged. All
        work uses CPU keys from the fixed pretrained encoder; no query, model
        predictions, gradients, or validation/test records enter selection.

        First sample a bounded, approximately class-balanced pool without
        replacement. Then select the least represented available class, using
        the replay RNG to break class ties. Within that class prefer a person
        not yet selected. Choose its centroid representative first and use
        farthest-first selection for subsequent items of the same class.
        Participant uniqueness is a preference within the selected class, not
        an absolute guarantee when it conflicts with class balance. Text
        examples without participant IDs are treated as distinct individuals.

        The existing replay RNG is checkpointed and isolated from admission
        and query-local evaluation. No additional resumable state is needed.
        """
        for name, value in (("count", count), ("candidate_pool_size", candidate_pool_size)):
            minimum = 0 if name == "count" else 1
            if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be {'nonnegative' if name == 'count' else 'positive'} integer")
        if candidate_pool_size < count:
            raise ValueError("Smart candidate pool must be at least the requested replay count")
        stats = {"candidate_count": 0, "selected_count": 0, "participant_repeats": 0,
                 "candidate_classes": 0, "selected_classes": 0}
        if not count or not self.entries:
            return [], stats
        if any(entry.record.get("split") != "train" for entry in self.entries):
            raise ValueError("Smart replay requires training records only")
        if any(entry.key is None for entry in self.entries):
            raise ValueError("Smart replay requires a fixed key for every memory entry")
        shapes = {tuple(entry.key.shape) for entry in self.entries}
        if len(shapes) != 1:
            raise ValueError("Smart replay key dimensions differ")
        labels = [entry.record["label"] for entry in self.entries]
        if any(not isinstance(label, Integral) or isinstance(label, bool) for label in labels):
            raise ValueError("Smart replay requires integer training labels")
        groups = {label: [i for i, value in enumerate(labels) if value == label]
                  for label in sorted(set(labels))}
        for indices in groups.values():
            self.replay_rng.shuffle(indices)
        pool, pool_counts = [], {label: 0 for label in groups}
        while len(pool) < min(candidate_pool_size, len(self.entries)):
            available = [label for label, indices in groups.items() if indices]
            smallest = min(pool_counts[label] for label in available)
            label = self.replay_rng.choice([label for label in available if pool_counts[label] == smallest])
            pool.append(groups[label].pop())
            pool_counts[label] += 1
        # Unit-normalized keys remove arbitrary encoder-vector magnitude from
        # this diversity heuristic; MbPA's separate Euclidean retrieval stays
        # unchanged. Zero vectors are valid and resolved by candidate order.
        keys = torch.nn.functional.normalize(torch.stack([self.entries[i].key for i in pool]), dim=1)
        pool_labels = [labels[i] for i in pool]
        centers = {label: keys[[i for i, value in enumerate(pool_labels) if value == label]].mean(dim=0)
                   for label in set(pool_labels)}
        selected, used_people = [], set()
        selected_counts = {label: 0 for label in centers}

        def person(position):
            entry = self.entries[pool[position]]
            value = entry.record.get("participant_id")
            # Distinct namespaces avoid collisions between a participant ID
            # and a text/example ID with the same spelling.
            return ("participant", str(value)) if value not in (None, "") else ("example", entry.example_id)

        while len(selected) < min(count, len(pool)):
            remaining = [i for i in range(len(pool)) if i not in selected]
            available = sorted({pool_labels[i] for i in remaining})
            smallest = min(selected_counts[label] for label in available)
            label = self.replay_rng.choice([label for label in available if selected_counts[label] == smallest])
            candidates = [i for i in remaining if pool_labels[i] == label]
            unused = [i for i in candidates if person(i) not in used_people]
            candidates = unused or candidates
            same_class = [i for i in selected if pool_labels[i] == label]
            if same_class:
                distances = (keys[candidates, None, :] - keys[same_class][None, :, :]).square().sum(dim=2)
                chosen = candidates[int(torch.argmax(distances.min(dim=1).values))]
            else:
                distances = (keys[candidates] - centers[label]).square().sum(dim=1)
                chosen = candidates[int(torch.argmin(distances))]
            selected.append(chosen)
            used_people.add(person(chosen))
            selected_counts[label] += 1
        stats.update(candidate_count=len(pool), selected_count=len(selected),
                     participant_repeats=len(selected) - len(used_people),
                     candidate_classes=len(centers),
                     selected_classes=sum(value > 0 for value in selected_counts.values()))
        return [self.entries[pool[i]] for i in selected], stats

    def statistics(self) -> dict:
        vector_bytes = sum(t.numel() * t.element_size() for e in self.entries
                           for t in (e.logits, e.key) if t is not None)
        record_bytes = sum(len(json.dumps(e.record, sort_keys=True, default=str).encode()) for e in self.entries)
        return {"capacity": self.capacity, "entries": len(self), "stream_examples_seen": self.seen,
                "vector_bytes": vector_bytes, "serialized_record_bytes": record_bytes,
                "stored_bytes": vector_bytes + record_bytes,
                "accounting": "Records plus logits/keys; referenced audio bytes are counted separately by the engine."}

    def state_dict(self) -> dict:
        return {"capacity": self.capacity, "seen": self.seen, "rng_state": self.rng.getstate(),
                "replay_rng_state": self.replay_rng.getstate(), "local_rng_state": self.local_rng.getstate(),
                "entries": [{"record": copy.deepcopy(e.record),
                             "logits": e.logits.clone() if e.logits is not None else None,
                             "key": e.key.clone() if e.key is not None else None} for e in self.entries]}

    def load_state_dict(self, state: dict) -> None:
        if state["capacity"] != self.capacity or len(state["entries"]) > self.capacity:
            raise ValueError("Checkpoint memory capacity differs")
        entries = []
        for value in state["entries"]:
            record = value["record"]
            if record.get("split") != "train" or record.get("label") is None:
                raise ValueError("Checkpoint contains a nontraining memory record")
            entry = MemoryEntry(copy.deepcopy(record), self._vector(value["logits"]), self._vector(value["key"]))
            entry.example_id
            entries.append(entry)
        if state["seen"] < len(entries):
            raise ValueError("Invalid reservoir stream count")
        self.entries = entries
        self.seen = int(state["seen"])
        self.rng.setstate(state["rng_state"])
        self.replay_rng.setstate(state["replay_rng_state"])
        self.local_rng.setstate(state["local_rng_state"])
