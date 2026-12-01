"""Resumable supervised stages with bounded replay and explicit update accounting.

This module performs global updates only. MbPA query-local adaptation belongs
to the validation/prediction callback and never changes the global optimizer.
The live objects remain at the last stage state; callers load ``best_checkpoint``
explicitly when selecting a model for the next stage.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from ccspeech.methods.optim import TimescaleOptimizer
from ccspeech.methods.smart_replay import AdaptiveSmartController, final_layer, flat_gradient
from ccspeech.models import parameter_groups
from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.supervised_loss import SupervisedLoss, resolve_loss_metadata
from ccspeech.training.state import (
    atomic_checkpoint, portable_memory_state, read_checkpoint, rebind_memory,
    restore_rng, rng_state,
)


def _example_id(record: dict) -> str:
    value = record.get("example_id", record.get("segment_id"))
    if value is None:
        raise ValueError("Training records require example_id or segment_id")
    return str(value)


def _permutation(length: int, seed: int, stage: str, epoch: int) -> list[int]:
    # A private RNG leaves dropout/RNG checkpoints independent of data ordering.
    salt = hashlib.sha256(f"{seed}:{stage}:{epoch}".encode()).digest()
    indices = list(range(length))
    random.Random(int.from_bytes(salt, "big")).shuffle(indices)
    return indices


def _training_fingerprint(config: dict, records: list[dict], stage: str,
                          epochs: int, method: str) -> str:
    # Includes ordered stream identity/labels, so resuming against a changed
    # split or reordered records cannot silently skip or repeat examples.
    return canonical_hash({"config": semantic_config(config), "stage": stage,
                           "epochs": epochs, "method": method,
                           "records": [(_example_id(r), int(r["label"])) for r in records]})


def _tensor_bytes(value) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(_tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes(item) for item in value)
    return 0


SPARSE_METHODS = {"sparse_replay", "mbpa", "mbpa_random", "mbpa_speech"}
STAGE_METHODS = {"sequential", "er", "smart_er", "derpp", "smart_replay_adaptive"} | SPARSE_METHODS


def scheduled_lr_factor(schedule: dict | None, epoch: int) -> float:
    """StepLR multiplier for a zero-based epoch; ``None`` means constant LR."""
    if schedule is None:
        return 1.0
    if (schedule.get("type") != "step" or type(schedule.get("step_size")) is not int
            or schedule["step_size"] < 1 or not 0 < schedule.get("gamma", 0) <= 1
            or set(schedule) - {"type", "step_size", "gamma"}):
        raise ValueError("lr_schedule must be {type: step, step_size >= 1, 0 < gamma <= 1}")
    return float(schedule["gamma"]) ** (epoch // schedule["step_size"])


def _early_stopping(settings: dict | None) -> dict | None:
    if settings is None:
        return None
    if (set(settings) != {"min_epochs", "patience"} or type(settings["min_epochs"]) is not int
            or type(settings["patience"]) is not int or settings["min_epochs"] < 1 or settings["patience"] < 1):
        raise ValueError("early_stopping requires positive integer min_epochs and patience")
    return settings


def train_stage(model, retrieval_model, collator, train_records, memory,
                config: dict, output_dir, *, stage: str, epochs: int,
                method: str, validate_fn, resume: bool = False,
                admission_memories: list | None = None, on_checkpoint=None) -> dict:
    """Train a complete stage, atomically checkpointing all resumable state.

    A checkpoint cursor refers to the NEXT current-data batch. Each batch and
    its sparse replay updates form one checkpoint transaction. New examples
    enter reservoir memory once, on epoch zero, with their pre-update logits.
    Sparse replay thresholds count these unique examples, not repeated epochs.

    ``admission_memories`` are additional reservoirs (for example the four
    source-memory budgets) that receive the same first-encounter entries as
    ``memory`` without being replayed. Each has its own private admission RNG,
    so they never consume model/dropout RNG. ``training.lr_schedule`` (StepLR
    per epoch), ``training.early_stopping`` (minimum epochs + patience on the
    validation selection score) and ``training.clip_scope`` are active fields.
    ``training.loss`` resolves supervised objectives from TRAIN records only;
    non-default objectives currently require ``method="sequential"``.
    ``training.checkpoint_tie_break="latest"`` saves tied best scores without
    resetting strict-improvement early-stopping patience (default: ``first``).
    ``on_checkpoint(event, info)`` runs after each quiescent epoch-boundary and
    completion save of ``last.pt`` (and the associated ``best.pt``).
    """
    if method not in STAGE_METHODS:
        raise ValueError(f"Unknown stage method: {method}")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    records = list(train_records)
    if not records:
        raise ValueError("A training stage requires records")
    identifiers = [_example_id(record) for record in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Training stage contains duplicate example identifiers")
    if any(record.get("split") != "train" or record.get("label") is None for record in records):
        raise ValueError("Only labeled training records may enter a training stage")
    training = config["training"]
    num_classes = getattr(model, "num_classes", None)
    if num_classes is None:
        num_classes = getattr(getattr(model, "classifier", None), "out_features", None)
    supervised = SupervisedLoss(resolve_loss_metadata(training.get("loss"), records,
                                                      num_classes=num_classes))
    if method != "sequential" and not supervised.is_legacy_cross_entropy:
        raise ValueError("Configured focal/weighted losses currently support sequential stages only")
    loss_metadata = supervised.metadata
    memory_config = config.get("memory", {})
    runtime = config.get("runtime", {})
    batch_size = training["batch_size"]
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    checkpoint_every = training.get("checkpoint_every", 500)
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer")
    max_steps = runtime.get("max_steps_per_stage")
    if max_steps is not None:
        if runtime.get("smoke") is not True:
            raise ValueError("max_steps_per_stage requires explicit runtime.smoke=true")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps_per_stage must be positive")
    replay_size = memory_config.get("replay_batch_size", batch_size)
    replay_microbatch = memory_config.get("replay_microbatch_size", replay_size)
    smart_pool_size = memory_config.get("smart_candidate_pool", 32)
    sparse_frequency = memory_config.get("sparse_frequency", 10000)
    sparse_size = memory_config.get("sparse_batch_size", 100)
    sparse_microbatch = memory_config.get("sparse_microbatch_size", batch_size)
    for name, value in (("replay_batch_size", replay_size), ("replay_microbatch_size", replay_microbatch), ("sparse_frequency", sparse_frequency),
                        ("sparse_batch_size", sparse_size), ("sparse_microbatch_size", sparse_microbatch)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if method == "smart_er" and (type(smart_pool_size) is not int or smart_pool_size < replay_size):
        raise ValueError("smart_candidate_pool must be an integer at least replay_batch_size")
    alpha, beta = memory_config.get("alpha", .5), memory_config.get("beta", .5)
    if alpha < 0 or beta < 0:
        raise ValueError("DER++ coefficients must be nonnegative")
    replay_weight = memory_config.get("replay_ce_weight", 1.0)
    if type(replay_weight) not in {int, float} or not replay_weight >= 0:
        raise ValueError("replay_ce_weight must be nonnegative")
    schedule = training.get("lr_schedule")
    scheduled_lr_factor(schedule, 0)
    stopping = _early_stopping(training.get("early_stopping"))
    tie_break = training.get("checkpoint_tie_break", "first")
    if tie_break not in {"first", "latest"}:
        raise ValueError("checkpoint_tie_break must be first or latest")
    extra_memories = list(admission_memories or [])
    if any(extra is memory for extra in extra_memories):
        raise ValueError("Admission memories must be distinct from the replay memory")
    controller = None
    if method == "smart_replay_adaptive":
        controller = AdaptiveSmartController(memory_config.get("smart", {}), epochs * len(records),
                                             seed=int(hashlib.sha256(f"{config['seed']}:{stage}:smart".encode())
                                                      .hexdigest()[:12], 16))
    if method != "sequential" and memory.capacity < 1:
        raise ValueError("Replay methods require nonzero memory capacity")
    if memory_config.get("capacity", memory.capacity) != memory.capacity:
        raise ValueError("Configured memory capacity differs from the memory object")
    device = torch.device(runtime.get("device", str(next(model.parameters()).device)))
    precision = training.get("precision", "float32")
    if precision not in {"float32", "bfloat16"}:
        raise ValueError("Only float32 and CUDA bfloat16 training are supported")
    use_bfloat16 = device.type == "cuda" and precision == "bfloat16"
    if use_bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("The selected CUDA device does not support bfloat16")
    model.to(device)
    supervised.to(device)
    if retrieval_model is model:
        raise ValueError("Retrieval must use a separate fixed encoder")
    if (memory.capacity or any(extra.capacity for extra in extra_memories)) and retrieval_model is None:
        raise ValueError("A fixed retrieval encoder is required for stored keys")
    if retrieval_model is not None:
        retrieval_model.to(device).eval().requires_grad_(False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    groups = parameter_groups(model)
    timescales = config.get("timescales", {})
    optimizer = TimescaleOptimizer(
        groups["head"], groups["encoder"], lr=training["lr"],
        slow_lr=training.get("encoder_lr"),
        slow_interval=timescales.get("encoder_interval", 1),
        head_interval=timescales.get("head_interval", 1),
        weight_decay=training.get("weight_decay", 0.),
        max_grad_norm=training.get("max_grad_norm", 1.),
        clip_scope=training.get("clip_scope", "group"),
    )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    best_path, last_path = directory / "best.pt", directory / "last.pt"
    config_hash = canonical_hash(semantic_config(config))
    fingerprint = _training_fingerprint(config, records, stage, epochs, method)
    batch_count = math.ceil(len(records) / batch_size)
    epoch = batch_cursor = stream_position = 0
    best_score = None
    best_epoch = None
    last_improvement_epoch = None
    early_stopped = False
    last_validation = None
    last_validation_signature = None
    admitted: set[str] = set()
    stats = {"current_batches": 0, "current_presentations": 0, "new_examples": 0,
             "replay_presentations": 0, "label_replay_presentations": 0,
             "distill_presentations": 0, "sparse_replay_presentations": 0,
             "sparse_replay_updates": 0, "retrieval_presentations": 0,
             "smart_selection_calls": 0, "smart_selection_candidates": 0,
             "smart_selection_selected": 0, "smart_selection_participant_repeats": 0,
             "smart_selection_seconds": 0.,
             "smart_updates": 0, "smart_current_presentations": 0, "smart_replay_presentations": 0,
             "smart_controller_seconds": 0.,
             "current_loss_sum": 0., "objective_sum": 0., "sparse_loss_sum": 0.,
             "elapsed_seconds": 0.}
    completed = stopped_early = False
    if resume:
        checkpoint = read_checkpoint(last_path)
        if (checkpoint.get("kind") != "training_stage" or checkpoint.get("config_hash") != config_hash
                or checkpoint.get("training_fingerprint") != fingerprint):
            raise ValueError("Checkpoint stage, data stream, or scientific configuration differs")
        saved_loss = checkpoint.get("supervised_loss")
        if ((saved_loss is not None and saved_loss != loss_metadata)
                or (saved_loss is None and not supervised.is_legacy_cross_entropy)):
            raise ValueError("Checkpoint resolved supervised loss differs")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        memory.load_state_dict(checkpoint["memory_state"])
        rebind_memory(memory, Path(config["data"]["root"]))
        restore_rng(checkpoint["rng_state"])
        epoch, batch_cursor = checkpoint["epoch"], checkpoint["batch_cursor"]
        if not (0 <= epoch <= epochs and 0 <= batch_cursor <= batch_count):
            raise ValueError("Invalid checkpoint training cursor")
        stats = checkpoint["training_stats"]
        admitted = set(checkpoint["admitted_ids"])
        best_score = checkpoint["best_score"]
        last_validation = checkpoint.get("last_validation")
        last_validation_signature = checkpoint.get("last_validation_signature")
        completed = checkpoint.get("completed", False)
        stopped_early = checkpoint.get("stopped_early", False)
        early_stopped = checkpoint.get("early_stopped", False)
        best_epoch = checkpoint.get("best_epoch")
        last_improvement_epoch = checkpoint.get("last_improvement_epoch", best_epoch)
        stream_position = checkpoint.get("stream_position", 0)
        saved_extra = checkpoint.get("admission_memory_states", [])
        if len(saved_extra) != len(extra_memories):
            raise ValueError("Checkpoint admission-memory count differs")
        for extra, state in zip(extra_memories, saved_extra):
            extra.load_state_dict(state)
            rebind_memory(extra, Path(config["data"]["root"]))
        if controller is not None:
            controller.load_state_dict(checkpoint["smart_controller"])
        elif checkpoint.get("smart_controller") is not None:
            raise ValueError("Checkpoint has Smart controller state for a different method")
        if best_score is not None and not best_path.is_file():
            raise ValueError("Resume requires the associated best.pt checkpoint")
    elif last_path.exists() or best_path.exists():
        raise FileExistsError("Stage checkpoints already exist; resume explicitly or choose another output directory")
    stats["supervised_loss"] = loss_metadata
    started = time.perf_counter()
    elapsed_before = stats["elapsed_seconds"]

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_bfloat16 else nullcontext()

    def batch(record_batch):
        value = collator(record_batch)
        if value["labels"] is None:
            raise ValueError("Training or replay batch has no labels")
        return ({key: tensor.to(device) for key, tensor in value["inputs"].items()},
                value["labels"].to(device))

    def backward(loss):
        if not torch.isfinite(loss.detach()).all():
            raise FloatingPointError(f"Nonfinite training loss in stage {stage}")
        loss.backward()
        return float(loss.detach())

    def signature():
        return [optimizer.fast_steps, optimizer.slow_steps, memory.seen]

    def resource_statistics():
        stats["model_parameter_bytes"] = sum(p.numel() * p.element_size() for p in model.parameters())
        stats["trainable_parameter_bytes"] = sum(p.numel() * p.element_size()
                                                   for p in model.parameters() if p.requires_grad)
        stats["fixed_retrieval_parameter_bytes"] = (
            sum(p.numel() * p.element_size() for p in retrieval_model.parameters())
            if retrieval_model is not None else 0)
        if device.type == "cuda":
            stats["cuda_peak_allocated_bytes"] = max(stats.get("cuda_peak_allocated_bytes") or 0,
                                                      torch.cuda.max_memory_allocated(device))
            stats["cuda_peak_reserved_bytes"] = max(stats.get("cuda_peak_reserved_bytes") or 0,
                                                     torch.cuda.max_memory_reserved(device))
        else:
            stats["cuda_peak_allocated_bytes"] = stats["cuda_peak_reserved_bytes"] = None
        # Tensor payload estimates exclude pickle/record/RNG overhead. No
        # optimizer tensors are copied merely to calculate this estimate.
        selection = _tensor_bytes(model.state_dict()) + sum(
            _tensor_bytes((entry.logits, entry.key)) for entry in memory.entries)
        optimizer_bytes = sum(_tensor_bytes(owner.state) for owner in (optimizer.fast, optimizer.slow)
                              if owner is not None)
        optimizer_bytes += _tensor_bytes((optimizer.pending, optimizer.pending_fast))
        stats["estimated_checkpoint_tensor_bytes"] = {"best": selection, "last": selection + optimizer_bytes}

    def snapshot(*, finished=False, resumable=True):
        stats["elapsed_seconds"] = elapsed_before + time.perf_counter() - started
        stats["optimizer"] = optimizer.statistics()
        resource_statistics()
        current_validation = last_validation if last_validation_signature == signature() else None
        result = {"schema_version": 1, "kind": "training_stage", "config": config,
                "checkpoint_role": "resume" if resumable else "selection",
                "config_hash": config_hash, "training_fingerprint": fingerprint,
                "stage": stage, "method": method, "epochs": epochs,
                "model_metadata": model.metadata(), "model_state": model.state_dict(),
                "memory_state": portable_memory_state(memory), "rng_state": rng_state(),
                "epoch": epoch, "batch_cursor": batch_cursor, "admitted_ids": sorted(admitted),
                "training_stats": stats, "best_score": best_score,
                "supervised_loss": loss_metadata,
                "selection_score": current_validation["selection_score"] if current_validation else None,
                "validation": current_validation, "last_validation": last_validation,
                "last_validation_signature": last_validation_signature,
                "completed": finished, "stopped_early": stopped_early,
                "early_stopped": early_stopped, "best_epoch": best_epoch,
                "last_improvement_epoch": last_improvement_epoch, "checkpoint_tie_break": tie_break,
                "stream_position": stream_position,
                "admission_memory_states": [portable_memory_state(extra) for extra in extra_memories],
                "smart_controller": controller.state_dict() if controller is not None else None}
        # Selection checkpoints are also used for inference and source warmup
        # branching; only last.pt needs full Adam moments and pending gradients.
        if resumable:
            result["optimizer_state"] = optimizer.state_dict()
        return result

    def validate():
        nonlocal best_score, best_epoch, last_improvement_epoch, last_validation, last_validation_signature
        current_signature = signature()
        if last_validation_signature == current_signature:
            return
        was_training = model.training
        try:
            result = validate_fn(model, memory)
        finally:
            model.train(was_training)
        score = float(result["selection_score"])
        if not math.isfinite(score):
            raise FloatingPointError("Validation selection_score must be finite")
        last_validation = dict(result, selection_score=score)
        last_validation_signature = current_signature
        improved = best_score is None or score > best_score
        if improved:
            best_score = score
            last_improvement_epoch = epoch + 1 if stats["current_batches"] else 0
        if improved or (tie_break == "latest" and score == best_score):
            best_epoch = epoch + 1 if stats["current_batches"] else 0
            atomic_checkpoint(best_path, snapshot(resumable=False))

    def hook(event):
        if on_checkpoint is not None:
            on_checkpoint(event, {"directory": directory, "epoch": epoch, "completed": completed,
                                  "best_score": best_score, "best_epoch": best_epoch})

    def admit(current_records, new_positions, historical_logits, inputs):
        keys = None
        targets = [memory] + extra_memories
        if new_positions and any(target.capacity for target in targets):
            # Frozen keys use the original pretrained encoder, never
            # the updated classifier or query labels.
            key_inputs = {key: value[new_positions] for key, value in inputs.items()}
            # Query keys in prediction use float32 too. Training
            # autocast must not change the fixed retrieval geometry.
            with torch.no_grad(), torch.autocast(device.type, enabled=False):
                keys = retrieval_model.encode(key_inputs).detach().float().cpu()
            stats["retrieval_presentations"] += len(new_positions)
        return keys

    def store(current_records, new_positions, historical_logits, keys):
        for offset, position in enumerate(new_positions):
            record = current_records[position]
            key = None if keys is None else keys[offset]
            memory.add(record, historical_logits[position], key)
            for extra in extra_memories:
                extra.add(record, historical_logits[position], key)
            admitted.add(_example_id(record))
        stats["new_examples"] += len(new_positions)

    def smart_update(order):
        """One adaptive Smart logical batch; returns current examples consumed."""
        nonlocal stream_position
        current_count, replay_count = controller.allocate(len(records) - stream_position, len(memory))
        selected = order[stream_position:stream_position + current_count]
        current_records = [records[index] for index in selected]
        new_positions = [i for i, record in enumerate(current_records)
                         if epoch == 0 and _example_id(record) not in admitted]
        total = current_count + replay_count
        layer = final_layer(model)
        model.train()
        optimizer.zero_grad()
        inputs, labels = batch(current_records)
        with autocast():
            logits = model(inputs)
            current_loss = F.cross_entropy(logits, labels)
        historical_logits = logits.detach().float().cpu()
        # One unweighted joint mean CE over all ``total`` windows of the update.
        current_value = backward(current_loss * (current_count / total))
        controller_started = time.perf_counter()
        after_current = flat_gradient(layer)
        g_current = None if after_current is None else after_current * (total / current_count)
        stats["smart_controller_seconds"] += time.perf_counter() - controller_started
        objective_value = current_value
        g_memory = None
        if replay_count:
            entries = memory.sample(replay_count)
            for start in range(0, len(entries), replay_microbatch):
                portion = entries[start:start + replay_microbatch]
                replay_inputs, replay_labels = batch([entry.record for entry in portion])
                with autocast():
                    loss = F.cross_entropy(model(replay_inputs), replay_labels) * (len(portion) / total)
                objective_value += backward(loss)
            controller_started = time.perf_counter()
            after_memory = flat_gradient(layer)
            if after_memory is not None:
                baseline = after_current if after_current is not None else torch.zeros_like(after_memory)
                g_memory = (after_memory - baseline) * (total / replay_count)
            stats["smart_controller_seconds"] += time.perf_counter() - controller_started
            stats["label_replay_presentations"] += len(entries)
            stats["replay_presentations"] += len(entries)
            stats["smart_replay_presentations"] += len(entries)
        controller.observe(g_current, g_memory)
        keys = admit(current_records, new_positions, historical_logits, inputs)
        optimizer.step()
        store(current_records, new_positions, historical_logits, keys)
        stream_position += current_count
        consumed = epoch * len(records) + stream_position
        controller_started = time.perf_counter()
        controller.after_update(current_count, replay_count, consumed,
                                optimizer.current_lr() / training["lr"])
        stats["smart_controller_seconds"] += time.perf_counter() - controller_started
        stats["smart_updates"] += 1
        stats["smart_current_presentations"] += current_count
        stats["current_batches"] += 1
        stats["current_presentations"] += current_count
        stats["current_loss_sum"] += current_value
        stats["objective_sum"] += objective_value

    def sparse_replay():
        entries = memory.sample(sparse_size)
        if not entries:
            return
        optimizer.zero_grad()
        total_loss = 0.
        # Weight each microbatch by its sample count: this is exactly the mean
        # loss of one sparse replay batch, with a single optimizer transaction.
        for start in range(0, len(entries), sparse_microbatch):
            portion = entries[start:start + sparse_microbatch]
            inputs, labels = batch([entry.record for entry in portion])
            with autocast():
                loss = F.cross_entropy(model(inputs), labels) * (len(portion) / len(entries))
            total_loss += backward(loss)
        optimizer.step()
        stats["sparse_loss_sum"] += total_loss
        stats["sparse_replay_updates"] += 1
        stats["sparse_replay_presentations"] += len(entries)
        stats["label_replay_presentations"] += len(entries)
        stats["replay_presentations"] += len(entries)

    if not completed:
        if training.get("validate_initial", False) and not stats["current_batches"]:
            validate()
        # A durable early-stop decision (saved in last.pt) ends training on
        # resume: no further updates, only the completion bookkeeping.
        while epoch < epochs and not early_stopped:
            optimizer.set_lr_factor(scheduled_lr_factor(schedule, epoch))
            order = _permutation(len(records), config["seed"], stage, epoch)
            while controller is not None and stream_position < len(records):
                if max_steps is not None and stats["current_batches"] >= max_steps:
                    stopped_early = True
                    break
                smart_update(order)
                if stats["current_batches"] % checkpoint_every == 0:
                    atomic_checkpoint(last_path, snapshot())
            while controller is None and batch_cursor < batch_count:
                if max_steps is not None and stats["current_batches"] >= max_steps:
                    stopped_early = True
                    break
                selected = order[batch_cursor * batch_size:(batch_cursor + 1) * batch_size]
                current_records = [records[index] for index in selected]
                new_positions = [i for i, record in enumerate(current_records)
                                 if epoch == 0 and _example_id(record) not in admitted]
                model.train()
                optimizer.zero_grad()
                inputs, labels = batch(current_records)
                with autocast():
                    logits = model(inputs)
                    current_loss = supervised(logits, labels)
                historical_logits = logits.detach().float().cpu()
                current_value = backward(current_loss)
                objective_value = current_value
                # Separate backwards preserve the sum objective while avoiding
                # three simultaneous full-encoder graphs on speech workloads.
                if method == "derpp":
                    # Distillation and label replay draw INDEPENDENT minibatches.
                    distill_entries = memory.sample(replay_size)
                    label_entries = memory.sample(replay_size)
                    if distill_entries:
                        if any(entry.logits is None for entry in distill_entries):
                            raise ValueError("DER++ memory lacks historical logits")
                        for start in range(0, len(distill_entries), replay_microbatch):
                            portion = distill_entries[start:start + replay_microbatch]
                            replay_inputs, _ = batch([entry.record for entry in portion])
                            stored = torch.stack([entry.logits for entry in portion]).to(device)
                            with autocast():
                                predictions = model(replay_inputs)
                                loss = alpha * F.mse_loss(predictions.float(), stored.float())
                                loss = loss * (len(portion) / len(distill_entries))
                            objective_value += backward(loss)
                        stats["distill_presentations"] += len(distill_entries)
                        stats["replay_presentations"] += len(distill_entries)
                else:
                    if method == "smart_er":
                        selection_started = time.perf_counter()
                        label_entries, selection_stats = memory.smart_sample(
                            replay_size, candidate_pool_size=smart_pool_size)
                        stats["smart_selection_seconds"] += time.perf_counter() - selection_started
                        stats["smart_selection_calls"] += 1
                        stats["smart_selection_candidates"] += selection_stats["candidate_count"]
                        stats["smart_selection_selected"] += selection_stats["selected_count"]
                        stats["smart_selection_participant_repeats"] += selection_stats["participant_repeats"]
                    else:
                        label_entries = memory.sample(replay_size) if method == "er" else []
                if label_entries:
                    # Preserve one replay mean and one optimizer update while
                    # bounding activation memory independently of replay size.
                    for start in range(0, len(label_entries), replay_microbatch):
                        portion = label_entries[start:start + replay_microbatch]
                        replay_inputs, replay_labels = batch([entry.record for entry in portion])
                        with autocast():
                            loss = F.cross_entropy(model(replay_inputs), replay_labels)
                            loss = loss * (beta if method == "derpp" else replay_weight)
                            loss = loss * (len(portion) / len(label_entries))
                        objective_value += backward(loss)
                    stats["label_replay_presentations"] += len(label_entries)
                    stats["replay_presentations"] += len(label_entries)
                keys = admit(current_records, new_positions, historical_logits, inputs)
                optimizer.step()
                previous_new = stats["new_examples"]
                store(current_records, new_positions, historical_logits, keys)
                if method in SPARSE_METHODS:
                    crossed = stats["new_examples"] // sparse_frequency - previous_new // sparse_frequency
                    for _ in range(crossed):
                        sparse_replay()
                stats["current_batches"] += 1
                stats["current_presentations"] += len(current_records)
                stats["current_loss_sum"] += current_value
                stats["objective_sum"] += objective_value
                batch_cursor += 1
                if stats["current_batches"] % checkpoint_every == 0:
                    atomic_checkpoint(last_path, snapshot())
            if stopped_early:
                break
            # Flush only at the final stage boundary. Slow updates may span
            # intermediate epoch boundaries, and their pending gradients are
            # saved with the checkpoint for exact continuation.
            if epoch + 1 == epochs:
                optimizer.flush()
            validate()
            epoch += 1
            batch_cursor = stream_position = 0
            if (stopping is not None and epoch >= stopping["min_epochs"]
                    and epoch - (last_improvement_epoch or 0) >= stopping["patience"]):
                early_stopped = True
            atomic_checkpoint(last_path, snapshot())
            hook("epoch_end")
            if early_stopped:
                break
        optimizer.flush()
        validate()
        completed = True
        atomic_checkpoint(last_path, snapshot(finished=True))
        hook("complete")
    if best_score is None:
        raise RuntimeError("Stage finished without a validation selection checkpoint")
    stats["optimizer"] = optimizer.statistics()
    resource_statistics()
    stats["checkpoint_disk_bytes"] = {"best": best_path.stat().st_size, "last": last_path.stat().st_size}
    return {"best_checkpoint": str(best_path), "last_checkpoint": str(last_path),
            "best_score": best_score, "training_stats": stats,
            "supervised_loss": loss_metadata,
            "stopped_early": stopped_early, "completed": completed,
            "early_stopped": early_stopped, "best_epoch": best_epoch, "epochs_completed": epoch,
            "last_improvement_epoch": last_improvement_epoch, "checkpoint_tie_break": tie_break,
            "smart_controller": controller.state_dict() if controller is not None else None,
            "live_state": "last", "validation": last_validation}
