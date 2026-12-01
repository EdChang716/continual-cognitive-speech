"""Disposable, TRAIN-only GPU readiness checks for the three paper recipes.

This is not a campaign fit or a performance estimate. It reads no validation
or test inputs, writes no campaign state, and never contacts a backup remote.
Only an aggregate JSON report remains; temporary model checkpoints are removed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from ccspeech.methods.optim import TimescaleOptimizer  # noqa: E402
from ccspeech.models import build_model, configure_updates, parameter_groups  # noqa: E402
from ccspeech.training.config import canonical_hash, semantic_config  # noqa: E402
from ccspeech.training.data import load_records, make_collator  # noqa: E402
from ccspeech.training.paper_baselines import PROTOCOL_ID, engine_config  # noqa: E402
from ccspeech.training.state import atomic_checkpoint, atomic_json, seed_everything  # noqa: E402
from ccspeech.training.supervised_loss import SupervisedLoss, resolve_loss_metadata  # noqa: E402
from ccspeech.training.v2_protocol import joint_job, resolved_identity, source_job  # noqa: E402


class QualificationError(RuntimeError):
    """Messages contain only aggregate diagnostics, never participant inputs."""


def require(condition, message):
    if not condition:
        raise QualificationError(message)


def qualify(config: dict, directory: Path, progress: dict) -> dict:
    device = torch.device(config["runtime"]["device"])
    require(device.type == "cuda" and torch.cuda.is_available(), "A CUDA device is required")
    require(config["model"].get("pretrained", True), "A real pretrained backbone is required")
    require(config["training"]["precision"] == "float32", "Qualification expects the float32 recipe")
    require(config["training"]["batch_size"] == 2, "Qualification expects training batch size two")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    seed_everything(config["seed"])
    torch.set_num_threads(config["runtime"].get("num_threads", 4))
    started = time.perf_counter()
    progress["phase"] = "load_train"
    manifest = Path(config["data"]["root"]) / config["data"]["speech_dir"] / "train.csv"
    train_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    require(train_hash == config["data_manifest_sha256"]["train"], "TRAIN manifest differs from the frozen protocol")
    languages = [config["job"]["language"]] if config["job"]["kind"] == "source" else ["en", "zh"]
    records = [row for language in languages for row in load_records(config["data"], "train", language)]
    # Joint checks exercise both languages; every recipe includes both labels.
    pairs = []
    for label in (0, 1):
        language = languages[label] if len(languages) == 2 else languages[0]
        candidates = [row for row in records if row["label"] == label and row["domain"] == language]
        require(bool(candidates), "The requested TRAIN language/class cell is empty")
        pairs.append(candidates[0])
    metadata = resolve_loss_metadata(config["training"].get("loss"), records, num_classes=2)
    progress["phase"] = "build_pretrained_model"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(config["model"], 2).to(device)
    updates = configure_updates(model, config["updates"])
    expected = {f"encoder.{module}.{part}" for module in updates["adapter_modules"]
                for part in ("lora_A", "lora_B")}
    expected.update(f"classifier.{name}" for name, _ in model.classifier.named_parameters())
    actual = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    require(actual == expected and bool(updates["adapter_modules"]), "Unexpected trainable parameter scope")
    require(all(not parameter.requires_grad for name, parameter in model.encoder.named_parameters()
                if "lora_A" not in name and "lora_B" not in name), "Original Whisper parameters must be frozen")
    collator = make_collator(config["model"], config["training"]["max_length"])
    batch = collator(pairs)
    inputs = {key: value.to(device) for key, value in batch["inputs"].items()}
    labels = batch["labels"].to(device)
    criterion = SupervisedLoss(metadata).to(device)
    groups, training, timescales = parameter_groups(model), config["training"], config["timescales"]
    optimizer = TimescaleOptimizer(
        groups["head"], groups["encoder"], lr=training["lr"], slow_lr=training.get("encoder_lr"),
        slow_interval=timescales["encoder_interval"], head_interval=timescales["head_interval"],
        weight_decay=training["weight_decay"], max_grad_norm=training["max_grad_norm"],
        clip_scope=training["clip_scope"])
    torch.cuda.synchronize(device)
    build_seconds = time.perf_counter() - started
    progress["phase"] = "forward_backward_step"
    step_started = time.perf_counter()
    model.train()
    optimizer.zero_grad()
    logits = model(inputs)
    loss = criterion(logits, labels)
    require(bool(torch.isfinite(loss)), "Nonfinite supervised loss")
    loss.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    require(all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                for parameter in trainable), "Missing or nonfinite trainable gradients")
    optimizer.step()
    require(all(bool(torch.isfinite(parameter).all()) for parameter in trainable), "Nonfinite parameter after optimizer step")
    statistics = optimizer.statistics()
    require(statistics["fast_optimizer_steps"] == statistics["slow_optimizer_steps"] == 1,
            "Expected one head and encoder optimizer step")
    torch.cuda.synchronize(device)
    step_seconds = time.perf_counter() - step_started
    loss_value = float(loss.detach())
    del logits, loss
    optimizer.zero_grad()
    progress["phase"] = "repeat_eval"
    model.eval()
    with torch.no_grad():
        reference = model(inputs).detach().cpu()
        repeated = model(inputs).detach().cpu()
    require(bool(torch.isfinite(reference).all()) and torch.equal(reference, repeated),
            "Repeated evaluation is nonfinite or not exactly equal")
    progress["phase"] = "save_and_strict_reload"
    path = directory / "temporary_model.pt"
    save_started = time.perf_counter()
    atomic_checkpoint(path, {"schema_version": 1, "model_state": model.state_dict()})
    checkpoint_bytes = path.stat().st_size
    # A fresh instance proves strict restore without doubling GPU model memory.
    del model, optimizer, groups, trainable, criterion
    gc.collect()
    torch.cuda.empty_cache()
    restored = build_model(config["model"], 2)
    configure_updates(restored, config["updates"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored.load_state_dict(saved["model_state"], strict=True)
    del saved
    restored.to(device).eval()
    with torch.no_grad():
        reloaded = restored(inputs).detach().cpu()
    require(torch.equal(reference, reloaded), "Strict reload evaluation differs from the saved model")
    torch.cuda.synchronize(device)
    result = {
        "recipe": config["recipe"]["name"], "seed": config["seed"], "status": "passed",
        "config_hash": canonical_hash(semantic_config(config)), "supervised_loss": metadata,
        "train_manifest_sha256": train_hash, "gpu": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "train_windows": len(records), "check_examples": 2, "check_label_counts": [1, 1],
        "check_languages": languages, "loss": loss_value, "finite_gradients": True,
        "base_whisper_frozen": True, "expected_trainable_scope": True,
        "trainable_parameters": updates["trainable_parameters"],
        "adapter_modules": len(updates["adapter_modules"]),
        "strict_restore": True, "repeated_eval_exact": True, "restored_eval_exact": True,
        "optimizer": statistics, "temporary_checkpoint_bytes": checkpoint_bytes,
        "build_and_collate_seconds": build_seconds, "step_seconds": step_seconds,
        "save_reload_seconds": time.perf_counter() - save_started,
        "total_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    del restored, inputs, labels
    gc.collect()
    torch.cuda.empty_cache()
    path.unlink()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    require(output.is_relative_to((REPO / "runs").resolve()) and output.suffix == ".json",
            "Output must be an aggregate JSON under this repository's ignored runs directory")
    require(not output.exists(), "Refusing to overwrite an existing qualification report")
    protocol = json.loads(args.protocol.read_text())
    require(protocol.get("protocol_id") == PROTOCOL_ID and protocol.get("baseline_only")
            and not protocol.get("smoke") and not protocol.get("pilot")
            and protocol.get("protocol_hash") == canonical_hash(resolved_identity(protocol)),
            "Expected an unchanged resolved research paper-baseline protocol")
    seed = protocol["seeds"][0]
    report = {"schema_version": 1, "kind": "disposable_train_only_gpu_qualification",
              "protocol_hash": protocol["protocol_hash"], "status": "running", "recipes": [],
              "validation_or_test_read": False, "campaign_mutated": False,
              "limitations": "Two TRAIN examples per recipe; not a full-epoch timing, worst-case memory, accuracy, or cross-run reproducibility guarantee."}
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, report)
    for job in (source_job("en", seed), source_job("zh", seed), joint_job(seed)):
        config = engine_config(protocol, job)
        report["active_recipe"] = config["recipe"]["name"]
        report["phase"] = "starting"
        print(f"Qualifying {report['active_recipe']} on TRAIN only", flush=True)
        try:
            with tempfile.TemporaryDirectory(prefix="paper-lora-qualification-", dir=output.parent) as temporary:
                result = qualify(config, Path(temporary), report)
            report["recipes"].append(result)
            atomic_json(output, report)
        except Exception as error:
            # Upstream file errors can contain participant IDs; never serialize
            # arbitrary exception text or a traceback into this aggregate output.
            report.update(status="failed", error_type=type(error).__name__)
            if isinstance(error, QualificationError):
                report["error"] = str(error)
            atomic_json(output, report)
            raise SystemExit("GPU qualification failed; see the aggregate report") from None
    report.update(status="passed", phase="complete")
    report.pop("active_recipe", None)
    atomic_json(output, report)
    print(json.dumps({"status": "passed", "recipes": len(report["recipes"]), "output": str(output)}))


if __name__ == "__main__":
    main()
