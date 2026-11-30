"""Controlled MbPA-inspired inference on already selected global checkpoints.

Direct, nearest-neighbor and random-neighbor predictions share the exact same
source/final parameters and episodic memories. This command never trains a
global model or selects a different epoch for a local-inference variant.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from ccspeech.training.config import canonical_hash, semantic_config, validate_config


VARIANTS = {"direct": "er", "nearest_local": "mbpa", "random_local": "mbpa_random"}
NOTE = ("MbPA-inspired query-local adaptation on fixed global checkpoints, not original "
        "MbPA++ reproduction. Variants share global training, epoch selection, and memory; "
        "local updates add prediction cost and never use query diagnoses.")


def _inside(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Checkpoint references must be relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Checkpoint reference escapes its run root or is missing")
    return path


def _memory_digest(memory) -> str:
    from ccspeech.training.state import portable_records

    state = memory.state_dict()
    digest = hashlib.sha256(canonical_hash({key: value for key, value in state.items()
                                          if key != "entries"}).encode())
    for entry in memory.entries:
        digest.update(canonical_hash(portable_records([entry.record])[0]).encode())
        for value in (entry.logits, entry.key):
            digest.update(b"none" if value is None else value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _participant_subset(records: dict, count: int | None) -> dict:
    if count is None:
        return records
    if type(count) is not int or count < 1:
        raise ValueError("pilot_participants must be a positive integer")
    selected = {}
    for domain, rows in records.items():
        people = sorted({row["participant_id"] for row in rows})[:count]
        selected[domain] = [row for row in rows if row["participant_id"] in people]
    return selected


def evaluate_local_extension(run_directory: Path, *, output_root: Path,
                             split: str = "validation", neighbors: int | None = None,
                             steps: int | None = None, data_root: str | None = None,
                             device: str | None = None, pilot_participants: int | None = None,
                             allow_smoke: bool = False) -> Path:
    """Evaluate fixed checkpoints with separate immutable extension artifacts.

    Test evaluation requires the parent's completed final-test report and a
    prior full validation extension with the same settings/checkpoint hashes.
    A validation-only timing pilot keeps all windows of selected participants;
    it cannot authorize test access or masquerade as a full result.
    """
    from ccspeech.methods.memory import ReservoirMemory
    from ccspeech.models import configure_updates
    from ccspeech.training.engine import (
        _device, _environment, _hash_file, _initial_models, _restore, _save_predictions, _source_config,
        audit_split_separation, compact_report, data_fingerprint, load_split,
    )
    from ccspeech.training.prediction import evaluate_domains
    from ccspeech.training.state import atomic_json, exclusive_run, isolated_rng, seed_everything

    if split not in {"validation", "test"}:
        raise ValueError("split must be validation or test")
    if pilot_participants is not None and (split != "validation" or type(pilot_participants) is not int
                                           or pilot_participants < 1):
        raise ValueError("Timing pilots require validation and positive pilot_participants")
    parent = run_directory.resolve()
    if split == "validation" and (parent / "test.json").exists():
        raise ValueError("New validation/pilot extensions must be frozen before the parent final-test report exists")
    result_path = parent / "result.json"
    result = json.loads(result_path.read_text())
    parent_result_hash = _hash_file(result_path)
    config = deepcopy(result["config"])
    validate_config(config)
    identity = canonical_hash(semantic_config(config))
    if result.get("config_hash") != identity:
        raise ValueError("Parent result configuration hash differs")
    if result.get("smoke") and not allow_smoke:
        raise ValueError("Smoke runs cannot be used as full P4 extension results")
    if config["phase"] != "speech" or config["method"] not in {"er", "derpp", "smart_er"}:
        raise ValueError("P4 requires a completed speech ER/DER++/smart-ER global run")
    if config["memory"].get("capacity_fraction") != .1 or config["memory"]["capacity"] < 1:
        raise ValueError("Controlled P4 uses the selected 10% memory setting")
    if data_root is not None:
        config["data"]["root"] = data_root
    if device is not None:
        config["runtime"]["device"] = device
    if data_fingerprint(config) != result["data_fingerprint"]:
        raise ValueError("Training/validation data differs from the parent experiment")

    # The standard run layout is RUNS/phase/order/name. Resolve stored relative
    # references under its runs root; never trust a path escaping that root.
    source_reference = json.loads((parent / "source.json").read_text())["cache_path"]
    source_path = _inside(parent.parents[2], str(Path(source_reference) / "best.pt"))
    final_path = _inside(parent, result["checkpoint"])
    checkpoint_hashes = {"source": _hash_file(source_path), "final": _hash_file(final_path)}
    settings = deepcopy(config["local_adaptation"])
    if neighbors is not None:
        settings["neighbors"] = neighbors
    if steps is not None:
        settings["steps"] = steps
    for key in ("neighbors", "steps", "microbatch_size"):
        if type(settings.get(key)) is not int or settings[key] < 1:
            raise ValueError(f"local_adaptation.{key} must be a positive integer")
    if settings.get("lr", 0) <= 0 or settings.get("anchor_strength", -1) < 0:
        raise ValueError("Invalid local-adaptation learning rate or anchor penalty")
    config["local_adaptation"] = settings
    # Local adaptation is implemented in float32. Use the same precision for
    # its direct control, even if global training used bfloat16 autocast.
    config["training"]["precision"] = "float32"
    contract = {"parent_config_hash": identity, "checkpoints_sha256": checkpoint_hashes,
                "data_fingerprint": result["data_fingerprint"], "local_adaptation": settings,
                "pilot_participants": pilot_participants,
                "prediction_precision": "float32",
                "inference_protocol": "fixed_checkpoint_direct_nearest_random_v1"}
    extension_hash = canonical_hash(contract)
    destination = output_root.resolve() / f"{identity[:12]}-{extension_hash[:12]}" / split
    if destination.is_relative_to(parent) or destination.is_relative_to(source_path.parent):
        raise ValueError("Extension outputs must be outside parent/checkpoint directories")
    report_path = destination / "extension.json"
    parent_test_hash = None
    test_fingerprint = None
    if split == "test":
        test_path = parent / "test.json"
        if not test_path.is_file():
            raise ValueError("Parent final-test must be completed before the P4 test extension")
        parent_test = json.loads(test_path.read_text())
        if parent_test.get("config_hash") != identity or parent_test.get("smoke", False) != result.get("smoke", False):
            raise ValueError("Parent test report does not match the global run")
        frozen_validation = destination.parent / "validation" / "extension.json"
        if not frozen_validation.is_file():
            raise ValueError("A full validation extension must freeze these local settings before test")
        validation_report = json.loads(frozen_validation.read_text())
        if (validation_report.get("extension_hash") != extension_hash
                or validation_report.get("contract") != contract
                or validation_report.get("pilot") is not False
                or validation_report.get("completed") is not True):
            raise ValueError("Validation extension does not freeze this full inference protocol")
        test_fingerprint = data_fingerprint(config, splits=("test",))
        if parent_test.get("test_data_fingerprint") != test_fingerprint:
            raise ValueError("Test data differs from the parent's immutable test report")
        parent_test_hash = _hash_file(test_path)

    train = load_split(config, "train")
    validation = load_split(config, "validation")
    records = validation if split == "validation" else load_split(config, "test", allow_test_labels=True)
    audit_split_separation(train, records, True)
    if split == "test":
        audit_split_separation(validation, records, True)
    full_counts = {domain: len(rows) for domain, rows in records.items()}
    records = _participant_subset(records, pilot_participants)
    record_counts = {domain: {"windows": len(rows),
                             "participants": len({r["participant_id"] for r in rows})}
                     for domain, rows in records.items()}

    with exclusive_run(destination), isolated_rng():
        if report_path.exists():
            raise FileExistsError("P4 extension report already exists; retain this immutable record")
        # A failed prior attempt may have partial predictions. Refuse to replace
        # it implicitly; choose a different private output root after inspection.
        if any(path.name != ".run.lock" for path in destination.iterdir()):
            raise FileExistsError("P4 output directory contains an incomplete earlier attempt")
        atomic_json(destination / "started.json", {"contract": contract, "extension_hash": extension_hash,
                                                    "split": split, "completed": False})
        model, retrieval, collator = _initial_models(config, _device(config))
        memory = ReservoirMemory(config["memory"]["capacity"], config["seed"])
        source_checkpoint = _restore(model, memory, source_path, config["data"]["root"])
        if source_checkpoint.get("config_hash") != canonical_hash(semantic_config(_source_config(result["config"]))):
            raise ValueError("Source checkpoint does not match the parent's source-training protocol")
        del source_checkpoint
        seed_everything(config["seed"] + 1_000_000)
        update_stats = configure_updates(model, config["updates"])
        reports = {variant: {} for variant in VARIANTS}
        memory_hashes = {}
        for stage in ("source", "final"):
            if stage == "final":
                final_checkpoint = _restore(model, memory, final_path, config["data"]["root"])
                if final_checkpoint.get("config_hash") != identity:
                    raise ValueError("Final checkpoint does not match the parent global configuration")
                del final_checkpoint
            memory_hashes[stage] = _memory_digest(memory)
            for variant, method in VARIANTS.items():
                seed_everything(config["seed"] + 2_000_000)
                evaluated = evaluate_domains(model, retrieval, collator, records, memory, config,
                                             method=method, include_intervals=split == "test")
                if _memory_digest(memory) != memory_hashes[stage]:
                    raise RuntimeError("Inference changed fixed episodic memory or its RNG state")
                reports[variant][stage] = compact_report(evaluated)
                _save_predictions(destination / variant / stage, evaluated)
        if checkpoint_hashes != {"source": _hash_file(source_path), "final": _hash_file(final_path)}:
            raise RuntimeError("Global checkpoints changed during inference")
        if _hash_file(result_path) != parent_result_hash:
            raise RuntimeError("Parent result changed during inference")
        if parent_test_hash is not None and _hash_file(parent / "test.json") != parent_test_hash:
            raise RuntimeError("Parent test report changed during inference")
        source = config["domains"][0]
        retention = {}
        for variant in VARIANTS:
            old = reports[variant]["source"]["domains"][source]["metrics"]
            new = reports[variant]["final"]["domains"][source]["metrics"]
            retention[variant] = {metric: new[metric] - old[metric]
                                 if new.get(metric) is not None and old.get(metric) is not None else None
                                 for metric in ("accuracy", "macro_f1", "balanced_accuracy", "auroc")}
        document = {"schema_version": 1, "completed": True, "extension_hash": extension_hash,
                    "contract": contract, "split": split, "smoke": result.get("smoke", False),
                    "pilot": pilot_participants is not None, "parent_run": str(parent),
                    "parent_result_sha256": parent_result_hash, "parent_test_sha256": parent_test_hash,
                    "test_data_fingerprint": test_fingerprint, "environment": _environment(),
                    "updates": update_stats, "records": record_counts,
                    "full_split_window_counts": full_counts, "memory_sha256": memory_hashes,
                    "reports": reports, "global_source_change": retention["direct"],
                    "local_source_change": {k: v for k, v in retention.items() if k != "direct"},
                    "global_training_performed": False, "new_checkpoint_selection": False,
                    "note": NOTE}
        atomic_json(report_path, document)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--neighbors", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    parser.add_argument("--pilot-participants", type=int)
    args = parser.parse_args()
    print(evaluate_local_extension(args.run_dir, output_root=args.output_root, split=args.split,
                                   neighbors=args.neighbors, steps=args.steps, data_root=args.data_root,
                                   device=args.device, pilot_participants=args.pilot_participants))


if __name__ == "__main__":
    main()
