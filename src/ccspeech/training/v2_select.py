"""Per-order validation selection, B/D/C plans, report freeze and final test.

Every selection is per order and averages participant-validation macro-F1
over 3 seeds x 2 evaluation languages (six cells) per candidate. Evidence must
be complete, verified-backed-up, unedited (SHA256 equals the archived
completion manifest), non-pilot and from this resolved protocol. Selections
and plans are immutable; nothing is selected after final-test access.
"""
from __future__ import annotations

import math
from pathlib import Path

from ccspeech.backup import build_snapshot, sha256_file
from .config import canonical_hash, semantic_config
from .state import atomic_json
from .v2_protocol import (SCOPES, engine_config, make_plan, order_label, replay_candidates, target_job)
from .v2_runner import Campaign, DependencyError, _json


class SelectionError(RuntimeError):
    pass


def _guard_open(campaign: Campaign) -> None:
    if campaign.protocol.get("pilot"):
        raise SelectionError("Pilot campaigns cannot select, plan follow-ups or freeze reports")
    if campaign.ledger.read()["final_test_opened"]:
        raise SelectionError("Final-test access has started; no further selection or planning is allowed")
    if campaign.worker.error is not None:
        raise SelectionError("A backup failed; resolve it before selection")


def verified_result(campaign: Campaign, job: dict) -> dict:
    """Load a run's result only if it is complete, verified and unedited.

    Selection, report freezing and final tests never accept pilot evidence.
    """
    if campaign.protocol.get("pilot"):
        raise SelectionError("Pilot campaigns cannot select, freeze reports or open final tests")
    result = campaign.verified_result(job, error=SelectionError)
    if result.get("pilot"):
        raise SelectionError(f"Pilot evidence is not admissible: {job['key']}")
    return result


def candidate(campaign: Campaign, order, method: str, scope: str, fraction: float) -> dict:
    cells, keys = [], []
    for seed in campaign.protocol["seeds"]:
        job = target_job(order, method, scope, fraction, seed, "selection")
        result = verified_result(campaign, job)
        view = result["ranking_view"]
        if view != ("nearest_local" if method == "mbpa_speech" else "direct"):
            raise SelectionError("Unexpected ranking view")
        for language in ("en", "zh"):
            value = result["cells"][view][language]
            if type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1:
                raise SelectionError("Selection requires finite participant macro-F1 cells")
            cells.append({"seed": seed, "language": language, "macro_f1": value, "view": view})
        keys.append(job["key"])
    if len(cells) != 6:
        raise SelectionError("A candidate requires exactly six validation cells")
    return {"method": method, "scope": scope, "fraction": fraction, "runs": keys, "cells": cells,
            "score": sum(cell["macro_f1"] for cell in cells) / 6}


def _write_immutable(path: Path, content: dict) -> dict:
    content = dict(content)
    content["content_hash"] = canonical_hash(content)
    if path.exists():
        existing = _json(path)
        if existing != content:
            raise SelectionError(f"Immutable artifact {path.name} already exists with different content")
        return existing
    atomic_json(path, content)
    return content


def load_immutable(path: Path) -> dict:
    content = _json(path)
    body = {key: value for key, value in content.items() if key != "content_hash"}
    if content.get("content_hash") != canonical_hash(body):
        raise SelectionError(f"Immutable artifact was edited: {path.name}")
    return content


def _backup(campaign: Campaign, path: Path, kind: str, key: str) -> None:
    snapshot = build_snapshot(campaign.root, campaign.staging, campaign.ledger, kind=kind, job_key=key,
                              label="frozen", files=[str(path.relative_to(campaign.root))], metadata={"kind": kind})
    campaign._submit(snapshot, barrier=True)


CRITERION = {"split": "validation", "metric": "participant_macro_f1", "cells": "3 seeds x 2 languages",
             "per_order": True, "mbpa_view": "nearest_local"}


def select_method(campaign: Campaign, order) -> dict:
    _guard_open(campaign)
    fraction = campaign.protocol["memory"]["core_fraction"]
    methods = replay_candidates(campaign.protocol)
    candidates = [candidate(campaign, order, method, "full", fraction) for method in methods]
    winner = min(candidates, key=lambda c: (-c["score"], methods.index(c["method"])))
    content = {"schema_version": 1, "kind": "method_selection", "order": list(order),
               "protocol_hash": campaign.protocol["protocol_hash"], "criterion": CRITERION,
               "tie_order": methods, "candidates": candidates,
               "amendment": (campaign.protocol.get("amendment") or {}).get("amendment_id"),
               "winner": {"method": winner["method"], "score": winner["score"]}}
    path = campaign.root / "selections" / f"method_{order_label(order)}.json"
    result = _write_immutable(path, content)
    _backup(campaign, path, "selection", f"method_{order_label(order)}")
    return result


def method_selection(campaign: Campaign, order) -> dict:
    path = campaign.root / "selections" / f"method_{order_label(order)}.json"
    if not path.exists():
        raise DependencyError(f"Method selection for {order_label(order)} is missing")
    selection = load_immutable(path)
    if selection["protocol_hash"] != campaign.protocol["protocol_hash"]:
        raise SelectionError("Selection belongs to another protocol")
    return selection


def select_scope(campaign: Campaign, order) -> dict:
    _guard_open(campaign)
    method = method_selection(campaign, order)["winner"]["method"]
    fraction = campaign.protocol["memory"]["core_fraction"]
    candidates = [candidate(campaign, order, method, scope, fraction) for scope in SCOPES]
    winner = min(candidates, key=lambda c: (-c["score"], SCOPES.index(c["scope"])))
    content = {"schema_version": 1, "kind": "pair_selection", "order": list(order),
               "protocol_hash": campaign.protocol["protocol_hash"], "criterion": CRITERION,
               "method_selection_hash": method_selection(campaign, order)["content_hash"],
               "tie_order": SCOPES, "candidates": candidates,
               "winner": {"method": method, "scope": winner["scope"], "score": winner["score"]}}
    path = campaign.root / "selections" / f"pair_{order_label(order)}.json"
    result = _write_immutable(path, content)
    _backup(campaign, path, "selection", f"pair_{order_label(order)}")
    return result


def pair_selection(campaign: Campaign, order) -> dict:
    path = campaign.root / "selections" / f"pair_{order_label(order)}.json"
    if not path.exists():
        raise DependencyError(f"Method/scope pair for {order_label(order)} is missing")
    return load_immutable(path)


def plan_b(campaign: Campaign) -> dict:
    _guard_open(campaign)
    protocol = campaign.protocol
    winners = {order_label(o): method_selection(campaign, o) for o in protocol["orders"]}
    jobs = []
    for scope in protocol["staging"]["B_additional_scopes"]:
        for seed in protocol["seeds"]:
            for order in protocol["orders"]:
                method = winners[order_label(order)]["winner"]["method"]
                jobs.append(target_job(order, method, scope, protocol["memory"]["core_fraction"], seed, f"B:{scope}"))
    return make_plan(protocol, "B", jobs, {k: v["content_hash"] for k, v in winners.items()})


def plan_d(campaign: Campaign) -> dict:
    _guard_open(campaign)
    protocol = campaign.protocol
    pairs = {order_label(o): pair_selection(campaign, o) for o in protocol["orders"]}
    jobs = []
    for fraction in protocol["staging"]["D_fraction_priority"]:
        for seed in protocol["seeds"]:
            for order in protocol["orders"]:
                winner = pairs[order_label(order)]["winner"]
                jobs.append(target_job(order, winner["method"], winner["scope"], fraction, seed,
                                       f"D:{round(fraction * 100):02d}"))
    return make_plan(protocol, "D", jobs, {k: v["content_hash"] for k, v in pairs.items()})


def plan_c(campaign: Campaign, d_plan: dict) -> dict:
    """Optional bilateral confirmation, admitted only after every D group.

    One group per replay method spans BOTH directions x three seeds, each
    direction at its own frozen selected scope. Cells already completed in A
    or B (same scientific identity) are listed for completeness and reused by
    run_plan without retraining, so new fits stay within 0-18. The frozen D
    pair is never changed by C.
    """
    _guard_open(campaign)
    protocol = campaign.protocol
    for group in d_plan["groups"]:
        if campaign.ledger.read().get("groups", {}).get(group["name"], {}).get("state") != "verified":
            raise DependencyError("C is admitted only after every D group is verified")
    pairs = {order_label(o): pair_selection(campaign, o) for o in protocol["orders"]}
    jobs, reused = [], []
    for method in replay_candidates(protocol):
        for seed in protocol["seeds"]:
            for order in protocol["orders"]:
                scope = pairs[order_label(order)]["winner"]["scope"]
                job = target_job(order, method, scope, protocol["memory"]["core_fraction"], seed, f"C:{method}")
                jobs.append(job)
                if campaign.is_complete(job):
                    reused.append(job["key"])
    evidence = {k: v["content_hash"] for k, v in pairs.items()}
    evidence.update(reused_cells=sorted(reused), new_fits=len(jobs) - len(reused))
    if not 0 <= evidence["new_fits"] <= 18:
        raise SelectionError("C would require more than the protocol's 18 new fits")
    return make_plan(protocol, "C", jobs, evidence)


def freeze_report(campaign: Campaign) -> dict:
    """Freeze every completed comparison before any final-test access."""
    with campaign.training_lock(blocking=False):
        return _freeze_report(campaign)


def _freeze_report(campaign: Campaign) -> dict:
    _guard_open(campaign)
    data = campaign.ledger.read()
    runs = {}
    for key, record in sorted(data["jobs"].items()):
        if all(record["status"].get(k) for k in ("trained", "evaluated", "backed_up")):
            runs[key] = {"completion_snapshot": record["completion_snapshot"], "result_sha256": record["result_sha256"]}
    selections = {path.name: load_immutable(path)["content_hash"]
                  for path in sorted((campaign.root / "selections").glob("*.json"))}
    content = {"schema_version": 1, "kind": "reporting_manifest", "protocol_hash": campaign.protocol["protocol_hash"],
               "runs": runs, "selections": selections,
               "groups": {k: v for k, v in sorted(data.get("groups", {}).items())}}
    path = campaign.root / "reports" / "reporting_manifest.json"
    result = _write_immutable(path, content)
    _backup(campaign, path, "report", "reporting_manifest")
    return result


def final_test(campaign: Campaign, job: dict) -> dict:
    """Score one frozen run on the locked test split (TRAIN memory only)."""
    from ccspeech.methods.memory import ReservoirMemory
    from ccspeech.models import configure_updates
    from .engine import audit_split_separation, load_split
    from .state import read_checkpoint, rebind_memory, seed_everything
    with campaign.training_lock(blocking=False):
        return _final_test(campaign, job)


def _final_test(campaign: Campaign, job: dict) -> dict:
    from ccspeech.methods.memory import ReservoirMemory
    from ccspeech.models import configure_updates
    from .engine import audit_split_separation, load_split
    from .state import read_checkpoint, rebind_memory, seed_everything
    path = campaign.root / "reports" / "reporting_manifest.json"
    if not path.exists():
        raise SelectionError("Freeze the reporting manifest before final-test access")
    manifest = load_immutable(path)
    entry = manifest["runs"].get(job["key"])
    if entry is None:
        raise SelectionError("Run is not in the frozen reporting manifest")
    verified_result(campaign, job)
    record = campaign.ledger.job(job["key"])
    if (entry["result_sha256"] != record["result_sha256"]
            or entry["completion_snapshot"] != record["completion_snapshot"]):
        raise SelectionError("Run differs from its frozen reporting-manifest entry")
    for name, content_hash in manifest["selections"].items():
        if load_immutable(campaign.root / "selections" / name)["content_hash"] != content_hash:
            raise SelectionError(f"Selection {name} differs from the frozen reporting manifest")
    directory = campaign.root / record["directory"]
    # Verify every weight/buffer SHA BEFORE opening locked labels.
    best = campaign.verified_local(job["key"], f"{record['directory']}/stage/best.pt")
    source = campaign.source_artifacts(job) if job["kind"] == "target" else None
    campaign.lock_final_test()
    output = directory / "test"
    config = campaign.engine_config(job)
    test = load_split(config, "test", allow_test_labels=True)
    train, validation = load_split(config, "train"), load_split(config, "validation")
    audit_split_separation(train, test, True)
    audit_split_separation(validation, test, True)
    config = dict(config, evaluation=dict(config["evaluation"], split="test"))
    model, retrieval, collator = campaign._build(config)
    reports = {}
    if job["kind"] in {"source", "joint"}:
        configure_updates(model, config["updates"])
        model.load_state_dict(read_checkpoint(best)["model_state"], strict=True)
        reports["final_direct"] = campaign._evaluate(model, None, collator, test, ReservoirMemory(0, job["seed"]), config,
                                                     "direct", output / "final_direct.json", output / "final_direct",
                                                     include_intervals=True)
    else:
        model.load_state_dict(read_checkpoint(source["best"])["model_state"], strict=True)
        seed_everything(job["seed"] + 1_000_000)
        configure_updates(model, config["updates"])
        method = job["method"]
        memory = ReservoirMemory(0, job["seed"])
        if method != "sequential":
            state = read_checkpoint(source["memory"])
            memory = ReservoirMemory(state["capacity"], job["seed"])
            memory.load_state_dict(state["memory_state"])
            rebind_memory(memory, Path(config["data"]["root"]))
        views = ["direct", "nearest_local", "random_local"] if method == "mbpa_speech" else ["direct"]
        for view in views:
            reports[f"source_{view}"] = campaign._evaluate(model, retrieval, collator, test, memory, config, view,
                                                           output / f"source_{view}.json", output / f"source_{view}",
                                                           include_intervals=True)
        checkpoint = read_checkpoint(best)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        if method != "sequential":
            memory.load_state_dict(checkpoint["memory_state"])
            rebind_memory(memory, Path(config["data"]["root"]))
        for view in views:
            reports[f"final_{view}"] = campaign._evaluate(model, retrieval, collator, test, memory, config, view,
                                                          output / f"final_{view}.json", output / f"final_{view}",
                                                          include_intervals=True)
    files = [str(p.relative_to(campaign.root)) for p in sorted(output.rglob("*")) if p.is_file()]
    snapshot = build_snapshot(campaign.root, campaign.staging, campaign.ledger, kind="final_test",
                              job_key=job["key"], label="test", files=files,
                              metadata={"evidence": "final_test", "reporting_manifest_hash": manifest["content_hash"]},
                              dependencies=[record["completion_snapshot"]])
    campaign._submit(snapshot, barrier=True)
    return {"job_key": job["key"], "reports": {k: v["domains"] for k, v in reports.items()},
            "reporting_manifest_hash": manifest["content_hash"], "test_snapshot": snapshot.name}
