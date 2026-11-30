"""Resolved speech_vast_v2 (r4) protocol, job identities, plans and preflight.

The committed planning contract (``configs/protocols/speech_vast_v2.json``)
is not an engine config. ``resolve_protocol`` turns it into an immutable
resolved protocol; ``core_plan`` expands S6 + J3 + A30 jobs in the required
priority order. Every job's scientific engine settings are derived from the
resolved protocol by ``engine_config`` so that no per-job JSON field can be
silently ignored. Smoke protocols (tiny random models, synthetic data) are
explicitly flagged and can never satisfy research selection.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .budgets import fraction_capacity
from .config import base_config, canonical_hash, semantic_config

PROTOCOL_ID = "speech_vast_v2_20261130_r4"
CAMPAIGN_ID = "speech_vast_v2_20261130"
# canonical_hash of the committed r4 planning contract. Research (non-smoke)
# resolution refuses any other contract content.
R4_CONTRACT_HASH = "3f89678d2cfdc16d4863f65e3ae7367d87d33699709ce43d783ab744e144eb52"
SEEDS = [31, 42, 200]
ORDERS = [["en", "zh"], ["zh", "en"]]
METHODS = ["sequential", "er", "derpp", "smart_replay_adaptive", "mbpa_speech"]
REPLAY_METHODS = ["er", "derpp", "smart_replay_adaptive", "mbpa_speech"]
SCOPES = ["added_only", "encoder_lora", "decoder_lora", "both_lora", "full"]
LOCAL_VIEWS = ["direct", "nearest_local", "random_local"]
MIN_TAIL_SAMPLES = 15 * 16000
# Loop method names used by the shared training engine.
LOOP_METHOD = {"sequential": "sequential", "er": "er", "derpp": "derpp",
               "smart_replay_adaptive": "smart_replay_adaptive", "mbpa_speech": "mbpa_speech"}


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fraction_label(fraction: float) -> str:
    return f"m{round(fraction * 100):02d}"


def order_label(order) -> str:
    return f"{order[0]}2{order[1]}"


AMENDABLE_DEFERRALS = {"mbpa_speech"}


def validate_amendment(amendment: dict, protocol_id: str) -> dict:
    """A versioned scope amendment may only DEFER whole methods (currently MbPA)."""
    required = {"schema_version", "document_type", "amendment_id", "applies_to_protocol", "recorded_at",
                "source", "decision", "deferred_methods", "deferral_status", "unchanged"}
    if set(amendment) != required or amendment["document_type"] != "protocol_scope_amendment":
        raise ValueError("Scope amendment has missing or unsupported fields")
    if amendment["applies_to_protocol"] != protocol_id:
        raise ValueError("Scope amendment applies to a different protocol")
    deferred = amendment["deferred_methods"]
    if not deferred or not set(deferred) <= AMENDABLE_DEFERRALS or len(set(deferred)) != len(deferred):
        raise ValueError("Only whole-method deferral of mbpa_speech is a supported amendment")
    return amendment


def active_methods(protocol: dict) -> list[str]:
    deferred = set((protocol.get("amendment") or {}).get("deferred_methods", []))
    return [method for method in METHODS if method not in deferred]


def replay_candidates(protocol: dict) -> list[str]:
    deferred = set((protocol.get("amendment") or {}).get("deferred_methods", []))
    return [method for method in REPLAY_METHODS if method not in deferred]


def resolve_protocol(contract: dict, *, data_root: str = "data", runtime: dict | None = None,
                     smoke: bool = False, pilot: bool = False, amendment: dict | None = None) -> dict:
    """Validate the planning contract and return the resolved protocol."""
    contract = deepcopy(contract)
    if pilot and not smoke:
        raise ValueError("Pilot protocols are truncated and must be flagged smoke")
    if contract.get("document_type") != "planning_contract_not_engine_config":
        raise ValueError("Expected the speech_vast_v2 planning contract")
    if not smoke:
        if contract.get("protocol_id") != PROTOCOL_ID:
            raise ValueError(f"Research runner requires protocol {PROTOCOL_ID}")
        if contract.get("seeds") != SEEDS:
            raise ValueError("Research seeds must be 31/42/200 (staged-v1 42/43/44 is a different protocol)")
        if contract["model"].get("enc_use_layers") != 6 or contract["model"].get("dec_use_layers") != 6:
            raise ValueError("Research model must use the common mixture-6 CAF (not mixture 10)")
        if contract["data"].get("speech_dir") != "processed/speech_v4":
            raise ValueError("Research configs must select processed/speech_v4")
        if canonical_hash(contract) != R4_CONTRACT_HASH:
            raise ValueError("Planning contract differs from the committed r4 contract")
    if contract.get("orders") != ORDERS:
        raise ValueError("Both orders en->zh and zh->en are mandatory")
    priors = contract["optimization_priors"]
    profiles = {}
    for name in ("en", "zh", "joint"):
        prior = priors[name]
        stopping = prior.get("early_stopping") if name == "joint" else prior.get("source_early_stopping")
        profiles[name] = {"lr": prior["lr"], "weight_decay": prior["weight_decay"], "epochs": prior["epochs"],
                          "lr_schedule": {"type": "step", "step_size": prior["step_size"], "gamma": prior["gamma"]},
                          "source_early_stopping": stopping}
        if prior.get("scheduler") != "step":
            raise ValueError("Only StepLR profiles are defined by the contract")
    if priors["joint"].get("lr_selection_policy") != "fixed_inherited_no_calibration":
        raise ValueError("Joint LR must be the fixed inherited value without calibration")
    training = contract["training_contract"]
    if (training["optimizer"] != "adamw" or training["supervised_loss"] != "unweighted_mean_cross_entropy"
            or training["current_batch_size"] != 2 or training["accumulation_steps"] != 1
            or not training["target_optimizer_reset"] or training["target_early_stopping"]):
        raise ValueError("Unsupported common training contract")
    model = deepcopy(contract["model"])
    model.pop("initialization", None)
    max_length = model.pop("max_length")
    model.update(modality="audio", pretrained=True, local_files_only=True)
    resolved = {
        "schema_version": 2, "document_type": "resolved_v2_protocol", "protocol_id": contract["protocol_id"],
        "campaign_id": CAMPAIGN_ID, "contract_hash": canonical_hash(contract), "smoke": bool(smoke),
        "pilot": bool(pilot),
        "seeds": list(contract["seeds"]), "orders": [list(order) for order in contract["orders"]],
        "data": {"modality": "audio", "root": data_root, "speech_dir": contract["data"]["speech_dir"],
                 "test_labels": "locked/taukadial/test_labels.csv",
                 "manifest_sha256": dict(contract["data"]["manifest_sha256"]),
                 "train_windows": dict(contract["data"]["train_windows"]),
                 "validation_windows": dict(contract["data"]["validation_windows"]),
                 "validation_participants": dict(contract["data"]["validation_participants"]),
                 "min_tail_samples": int(contract["data"]["min_tail_seconds"] * 16000)},
        "model": model, "max_length": max_length, "precision": training["precision"],
        "max_grad_norm": training["max_grad_norm"], "batch_size": training["current_batch_size"],
        "profiles": profiles,
        "memory": {"fractions": list(contract["memory"]["fractions"]),
                   "capacity": deepcopy(contract["memory"]["capacity"]),
                   "core_fraction": contract["memory"]["core_fraction"],
                   "replay_microbatch_size": contract["memory"]["replay_microbatch_size"]},
        "methods": deepcopy(contract["methods"]),
        "lora": deepcopy(contract["staging"]["lora"]),
        "staging": {key: deepcopy(contract["staging"][key]) for key in
                    ("method_tie_order", "scope_tie_order", "B_additional_scopes", "D_fraction_priority",
                     "D_reuses_fraction")},
        "evaluation": {"split": "validation", "batch_size": 4, "bootstrap_samples": 1000, "confidence": .95},
        "runtime": {"device": "cuda", "num_threads": 4, "checkpoint_every": 100000, **(runtime or {})},
    }
    for language in ("en", "zh"):
        expected = [fraction_capacity(f, resolved["data"]["train_windows"][language])
                    for f in resolved["memory"]["fractions"]]
        if expected != resolved["memory"]["capacity"][language]:
            raise ValueError(f"Contract capacities differ from ceil(fraction x TRAIN windows) for {language}")
    if resolved["staging"]["method_tie_order"] != REPLAY_METHODS:
        raise ValueError("Unexpected method tie order")
    if resolved["staging"]["scope_tie_order"] != SCOPES:
        raise ValueError("Unexpected scope tie order")
    if not smoke and any(resolved["runtime"].get(key) is not None
                         for key in ("max_steps_per_stage", "train_limit", "evaluation_limit")):
        raise ValueError("Truncated stages are allowed only in smoke protocols")
    if resolved["runtime"].get("pilot_local_query_limit") is not None and not pilot:
        raise ValueError("Local-query subsampling is allowed only in pilot protocols")
    if amendment is not None:
        resolved["amendment"] = deepcopy(validate_amendment(amendment, contract["protocol_id"]))
    resolved["protocol_hash"] = canonical_hash(resolved_identity(resolved))
    return resolved


def resolved_identity(protocol: dict) -> dict:
    value = deepcopy(protocol)
    value.pop("protocol_hash", None)
    value["data"].pop("root", None)
    for key in ("device", "num_threads"):
        value["runtime"].pop(key, None)
    return value


def capacity(protocol: dict, language: str, fraction: float) -> int:
    index = protocol["memory"]["fractions"].index(fraction)
    return protocol["memory"]["capacity"][language][index]


def reservoir_seed(seed: int, language: str, fraction: float) -> int:
    value = hashlib.sha256(f"v2-reservoir:{seed}:{language}:{fraction}".encode()).hexdigest()
    return int(value[:12], 16)


# ---------------------------------------------------------------- jobs/plans
def source_job(language: str, seed: int) -> dict:
    return {"kind": "source", "key": f"S-{language}-s{seed}", "group": "S", "language": language, "seed": seed}


def joint_job(seed: int) -> dict:
    return {"kind": "joint", "key": f"J-s{seed}", "group": "J", "seed": seed}


def target_job(order, method: str, scope: str, fraction: float, seed: int, group: str) -> dict:
    if method not in METHODS or scope not in SCOPES:
        raise ValueError("Unknown target method or scope")
    if method == "sequential" and scope != "full":
        raise ValueError("Sequential is evaluated only in A at full scope")
    return {"kind": "target", "key": f"T-{order_label(order)}-{method}-{scope}-{fraction_label(fraction)}-s{seed}",
            "group": group, "order": list(order), "method": method, "scope": scope, "fraction": fraction,
            "seed": seed}


def _interleaved(protocol, method, scope, fraction, group, orders=None):
    jobs = []
    for seed in protocol["seeds"]:
        for order in orders or protocol["orders"]:
            jobs.append(target_job(order, method, scope, fraction, seed, group))
    return jobs


def core_plan(protocol: dict) -> dict:
    """S6, J3 and A30 in the required execution priority."""
    jobs = [source_job(language, seed) for seed in protocol["seeds"] for language in ("en", "zh")]
    jobs += [joint_job(seed) for seed in protocol["seeds"]]
    for method in active_methods(protocol):
        jobs += _interleaved(protocol, method, "full", protocol["memory"]["core_fraction"], f"A:{method}")
    return make_plan(protocol, "core", jobs)


def make_plan(protocol: dict, stage: str, jobs: list[dict], evidence: dict | None = None) -> dict:
    groups: dict[str, list[str]] = {}
    for job in jobs:
        groups.setdefault(job["group"], []).append(job["key"])
    keys = [job["key"] for job in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate job keys in plan")
    plan = {"schema_version": 2, "document_type": "v2_plan", "protocol_id": protocol["protocol_id"],
            "protocol_hash": protocol["protocol_hash"], "stage": stage, "smoke": protocol["smoke"],
            "jobs": jobs, "groups": [{"name": name, "jobs": members} for name, members in groups.items()],
            "evidence": evidence or {}}
    plan["plan_hash"] = canonical_hash(plan)
    return plan


def validate_plan(protocol: dict, plan: dict) -> None:
    content = {key: value for key, value in plan.items() if key != "plan_hash"}
    if plan.get("schema_version") != 2 or plan.get("plan_hash") != canonical_hash(content):
        raise ValueError("Plan identity hash differs")
    if plan["protocol_hash"] != protocol["protocol_hash"] or plan["smoke"] != protocol["smoke"]:
        raise ValueError("Plan was generated for a different resolved protocol")
    for job in plan["jobs"]:
        rebuilt = (source_job(job["language"], job["seed"]) if job["kind"] == "source" else
                   joint_job(job["seed"]) if job["kind"] == "joint" else
                   target_job(job["order"], job["method"], job["scope"], job["fraction"], job["seed"], job["group"]))
        if rebuilt != job:
            raise ValueError(f"Plan job contains unsupported or edited fields: {job.get('key')}")
        if job["seed"] not in protocol["seeds"]:
            raise ValueError("Plan job seed is not in the protocol panel")
        if job["kind"] == "target" and job["method"] not in active_methods(protocol):
            raise ValueError(f"Plan job uses a method deferred by the protocol amendment: {job['key']}")


# ------------------------------------------------------------- engine config
def scope_updates(protocol: dict, scope: str) -> dict:
    lora = protocol["lora"]
    common = {"rank": lora["rank"], "alpha": lora["alpha"], "dropout": lora["dropout"],
              "placement": "late", "num_layers": lora["last_layers"], "targets": list(lora["targets"])}
    if scope == "full":
        return {"policy": "full"}
    if scope == "added_only":
        return {"policy": "classifier_only"}
    return {"policy": "lora_classifier", "scope": scope.split("_")[0], **common}


def engine_config(protocol: dict, job: dict) -> dict:
    """Engine-shaped settings for one job (consumed by loop/prediction)."""
    config = base_config("speech")
    # The scientific identity deliberately excludes the whole-protocol hash:
    # a source's identity must not change with target methods, scopes,
    # coefficients or capacities. Only fields that affect a job enter it.
    # Group/stage labels are bookkeeping, not science: the same cell reached
    # from A, B or a selector has one identity.
    config.update(schema_version=2, protocol_id=protocol["protocol_id"],
                  job={key: deepcopy(value) for key, value in job.items() if key != "group"}, seed=job["seed"])
    config["data_manifest_sha256"] = dict(protocol["data"]["manifest_sha256"])
    config["model"] = deepcopy(protocol["model"])
    config["data"] = {key: protocol["data"][key] for key in ("modality", "root", "speech_dir", "test_labels")}
    runtime = protocol["runtime"]
    config["runtime"] = {key: runtime[key] for key in ("device", "num_threads") if key in runtime}
    if protocol["smoke"]:
        config["runtime"]["smoke"] = True
        for key in ("max_steps_per_stage", "train_limit", "evaluation_limit", "pilot_local_query_limit"):
            if runtime.get(key) is not None:
                config["runtime"][key] = runtime[key]
    config["evaluation"] = deepcopy(protocol["evaluation"])
    config["timescales"] = {"head_interval": 1, "encoder_interval": 1}
    config.pop("protocol", None)
    config.pop("local_adaptation", None)
    if job["kind"] == "source":
        profile = protocol["profiles"][job["language"]]
        config["domains"] = [job["language"], "zh" if job["language"] == "en" else "en"]
        early = profile["source_early_stopping"]
        method, capacity_value = "sequential", 0
        config["source_memory"] = {"fractions": list(protocol["memory"]["fractions"]),
                                   "capacities": list(protocol["memory"]["capacity"][job["language"]]),
                                   "admission": "first_encounter_pre_update_logits_fixed_public_keys",
                                   "reservoir_seeds": [reservoir_seed(job["seed"], job["language"], f)
                                                       for f in protocol["memory"]["fractions"]]}
    elif job["kind"] == "joint":
        profile = protocol["profiles"]["joint"]
        config["domains"] = ["en", "zh"]
        early = profile["source_early_stopping"]
        method, capacity_value = "sequential", 0
    else:
        profile = protocol["profiles"][job["order"][1]]
        config["domains"] = list(job["order"])
        early = None  # Target early stopping is disabled: finish every pass.
        method = job["method"]
        capacity_value = 0 if method == "sequential" else capacity(protocol, job["order"][0], job["fraction"])
        config["source_identity"] = canonical_hash(semantic_config(
            engine_config(protocol, source_job(job["order"][0], job["seed"]))))
    config["method"] = method
    config["training"] = {"batch_size": protocol["batch_size"], "lr": profile["lr"],
                          "weight_decay": profile["weight_decay"], "epochs": profile["epochs"],
                          "max_grad_norm": protocol["max_grad_norm"], "max_length": protocol["max_length"],
                          "precision": protocol["precision"], "checkpoint_every": runtime["checkpoint_every"],
                          "lr_schedule": deepcopy(profile["lr_schedule"]), "early_stopping": deepcopy(early),
                          "clip_scope": "global", "selection_metric": "macro_f1"}
    memory = {"capacity": capacity_value, "replay_microbatch_size": protocol["memory"]["replay_microbatch_size"]}
    settings = protocol["methods"].get(method, {})
    if method == "er":
        memory.update(replay_batch_size=settings["replay_batch_size"], replay_ce_weight=settings["replay_ce_weight"])
    elif method == "derpp":
        if settings["label_replay_batch_size"] != settings["logit_replay_batch_size"] or not settings["draws_independent"]:
            raise ValueError("The shared loop draws equal, independent DER++ logit/label batches")
        memory.update(replay_batch_size=settings["label_replay_batch_size"], alpha=settings["alpha_mean_mse"],
                      beta=settings["beta_replay_ce"])
    elif method == "smart_replay_adaptive":
        memory["smart"] = {key: settings[key] for key in
                           ("gamma", "delta_rho", "controller_interval", "initial_replay_fraction", "step_anchor",
                            "logical_batch_size", "minimum_current_examples_per_update",
                            "maximum_replay_fraction")}
    elif method == "mbpa_speech":
        memory.update(sparse_frequency=settings["sparse_unique_new_window_interval"],
                      sparse_batch_size=settings["sparse_replay_batch_size"],
                      sparse_microbatch_size=settings["sparse_replay_microbatch_size"])
        config["local_adaptation"] = {"neighbors": settings["neighbors"], "steps": settings["local_steps"],
                                      "lr": settings["local_lr"], "anchor_strength": settings["anchor_strength"],
                                      "optimizer": settings["local_optimizer"],
                                      "microbatch_size": settings["local_microbatch_size"],
                                      "max_grad_norm": protocol["max_grad_norm"]}
    config["memory"] = memory
    config["updates"] = scope_updates(protocol, job.get("scope", "full"))
    return config


# ------------------------------------------------------------------ preflight
def _read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def tail_rule_violations(rows: list[dict], min_samples: int) -> list[str]:
    """Windows below the threshold must be the only window of their recording."""
    by_recording = defaultdict(list)
    for row in rows:
        by_recording[row["recording_id"]].append(row)
    bad = []
    for recording, windows in by_recording.items():
        if len(windows) > 1:
            bad += [w["segment_id"] for w in windows if int(w["num_samples"]) < min_samples]
    return bad


def preflight(protocol: dict, plan: dict | None = None) -> dict:
    """Data/protocol checks without reading locked test labels or loading models."""
    root = Path(protocol["data"]["root"]).resolve()
    speech = root / protocol["data"]["speech_dir"]
    result = {"protocol_id": protocol["protocol_id"], "protocol_hash": protocol["protocol_hash"],
              "smoke": protocol["smoke"], "test_labels_read": False, "checks": {}}
    counts = {}
    for split in ("train", "validation"):
        path = speech / f"{split}.csv"
        digest = _sha_file(path)
        if digest != protocol["data"]["manifest_sha256"][split]:
            raise ValueError(f"{split} manifest SHA256 differs from the pinned protocol")
        rows = _read_manifest(path)
        counts[split] = {language: sum(row["language"] == language for row in rows) for language in ("en", "zh")}
        expected = protocol["data"]["train_windows" if split == "train" else "validation_windows"]
        if counts[split] != expected:
            raise ValueError(f"{split} window counts {counts[split]} differ from the protocol {expected}")
        violations = tail_rule_violations(rows, protocol["data"]["min_tail_samples"])
        if violations:
            raise ValueError(f"{split} retains short terminal tails: {violations[:3]}")
        result["checks"][f"{split}_short_whole_recordings"] = sum(
            int(row["num_samples"]) < protocol["data"]["min_tail_samples"] for row in rows)
    test_path = speech / "test.csv"
    with test_path.open(encoding="utf-8", newline="") as source:
        header = next(csv.reader(source))
    if "label" in header:
        raise ValueError("Model-facing test manifest contains labels")
    participants = {}
    for split in ("train", "validation"):
        participants[split] = {row["participant_id"] for row in _read_manifest(speech / f"{split}.csv")}
    if participants["train"] & participants["validation"]:
        raise ValueError("Train/validation participant leakage")
    result["records"] = counts
    result["capacity"] = {language: dict(zip([fraction_label(f) for f in protocol["memory"]["fractions"]],
                                             protocol["memory"]["capacity"][language])) for language in ("en", "zh")}
    interval = protocol["methods"]["mbpa_speech"]["sparse_unique_new_window_interval"]
    result["sparse_triggers"] = {order_label(order): counts["train"][order[1]] // interval
                                 for order in protocol["orders"]}
    neighbors = protocol["methods"]["mbpa_speech"]["neighbors"]
    smallest = min(min(values) for values in protocol["memory"]["capacity"].values())
    if neighbors >= smallest:
        raise ValueError("MbPA K would select the whole smallest buffer")
    result["mbpa_neighbors_below_smallest_capacity"] = [neighbors, smallest]
    if plan is not None:
        validate_plan(protocol, plan)
        result["plan"] = {"stage": plan["stage"], "jobs": len(plan["jobs"]),
                          "groups": {g["name"]: len(g["jobs"]) for g in plan["groups"]}}
        result["job_identities"] = {job["key"]: canonical_hash(engine_config(protocol, job))[:16]
                                    for job in plan["jobs"]}
    return result


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())
