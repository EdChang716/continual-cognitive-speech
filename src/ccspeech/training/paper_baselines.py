"""Versioned paper-recipe LoRA baselines on the unchanged TAUKADIAL inputs.

Reuse the verified v2 archive/resume machinery, but never reopen or overwrite
the earlier full-FT campaign. Only S6/J3 are admitted by this runner. Scope
ablations must reuse a selected source's existing adapter layout; they are not
launched implicitly by a baseline command.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from ccspeech.backup import LocalDirRemote, RcloneRemote, build_snapshot
from ccspeech.evaluation.metrics import classification_metrics
from .config import canonical_hash
from .engine import compact_report
from .prediction import evaluate_domains
from .state import atomic_json
from .v2_protocol import (engine_config as original_engine_config, make_plan,
                          resolved_identity, source_job, joint_job)
from .v2_runner import Campaign, read_session

PROTOCOL_ID = "speech_paper_lora_baselines_20261201"
RESULT_FOLDER_ID = "1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf"


def assert_not_held(root: Path) -> None:
    """A user-requested audit hold blocks training and final-test admission."""
    hold = Path(root).resolve().parent / "AUDIT_HOLD.json"
    if hold.exists():
        raise RuntimeError(f"Campaign is held for input/model audit: {hold}")


def resolve(base: dict, recipes: dict) -> dict:
    if (recipes.get("document_type") != "paper_lora_baseline_recipes"
            or recipes.get("protocol_id") != PROTOCOL_ID
            or recipes.get("seeds") != [31, 42, 200]
            or set(recipes.get("recipes", {})) != {"en", "zh", "joint"}):
        raise ValueError("Expected the complete fixed three-seed baseline recipe contract")
    if base.get("smoke") or base.get("pilot"):
        raise ValueError("Research baseline resolution requires a complete research data protocol")
    if base["data"]["speech_dir"] != "processed/speech_v4":
        raise ValueError("This recipe transfer preserves the audited v4 inputs")
    p = deepcopy(base)
    p.update(protocol_id=PROTOCOL_ID, campaign_id=recipes["campaign_id"],
             document_type="resolved_paper_lora_baseline_protocol",
             parent_protocol_hash=base["protocol_hash"],
             contract_hash=canonical_hash(recipes), baseline_recipes=deepcopy(recipes),
             baseline_only=True)
    p.pop("amendment", None)
    p["evaluation"]["batch_size"] = recipes["shared"]["evaluation_batch_size"]
    p["protocol_hash"] = canonical_hash(resolved_identity(p))
    return p


def baseline_plan(protocol: dict) -> dict:
    jobs = [source_job(language, seed) for seed in protocol["seeds"] for language in ("en", "zh")]
    jobs += [joint_job(seed) for seed in protocol["seeds"]]
    return make_plan(protocol, "paper_lora_baselines", jobs,
                     {"prior_test_access": protocol["baseline_recipes"]["prior_test_access"]})


def recipe_name(job: dict) -> str:
    if job["kind"] == "source":
        return job["language"]
    if job["kind"] == "joint":
        return "joint"
    raise ValueError("This runner admits only the nine paper-recipe baselines")


def engine_config(protocol: dict, job: dict) -> dict:
    name = recipe_name(job)
    c = original_engine_config(protocol, job)
    contract = protocol["baseline_recipes"]
    shared, recipe = contract["shared"], contract["recipes"][name]
    c["model"].update(enc_use_layers=recipe["mixture_layers"], dec_use_layers=recipe["mixture_layers"],
                      padding_policy=shared["padding_policy"])
    c["model"].update({key: shared[key] for key in
                       ("hidden_size", "dropout", "fusion_num_heads", "num_classes",
                        "prompt_text", "prompt_prefix_style")})
    if not protocol.get("smoke"):
        c["model"].update(name=shared["backbone"], revision=shared["revision"])
    lora = recipe["lora"]
    c["updates"] = {"policy": "lora_classifier", "scope": "both", "placement": "late",
                    "num_layers": lora["last_layers"], "rank": lora["rank"],
                    "alpha": lora["alpha"], "dropout": lora["dropout"],
                    "targets": list(shared["targets"])}
    c["training"].update(lr=recipe["lr"], weight_decay=recipe["weight_decay"], epochs=recipe["epochs"],
                         batch_size=shared["batch_size"], max_grad_norm=recipe["max_grad_norm"],
                         max_length=shared["max_length"], precision=shared["precision"],
                         early_stopping=deepcopy(recipe["early_stopping"]),
                         lr_schedule={"type": "step", "step_size": recipe["step_size"], "gamma": recipe["gamma"]},
                         loss=deepcopy(recipe["loss"]),
                         checkpoint_tie_break=recipe["checkpoint_tie_break"])
    c["evaluation"]["batch_size"] = shared["evaluation_batch_size"]
    c["selection_protocol"] = recipe["checkpoint_selection"]
    c["recipe"] = {"name": name, "source": recipe["source"], "contract_hash": protocol["contract_hash"]}
    return c


def selection_report(raw: dict, selection: str) -> dict:
    """Historical selection units; no test predictions enter this function."""
    if selection == "segment_macro_f1":
        labels, probs = [], []
        for item in raw["domains"].values():
            labels.extend(int(row["label"]) for row in item["records"])
            probs.extend(item["probabilities"])
    elif selection == "pooled_participant_mean_macro_f1":
        grouped, truths = defaultdict(list), {}
        for item in raw["domains"].values():
            for row, probability in zip(item["records"], item["probabilities"]):
                identity = str(row["participant_id"])
                label = int(row["label"])
                if identity in truths and truths[identity] != label:
                    raise ValueError("Conflicting participant labels")
                truths[identity] = label
                grouped[identity].append(probability)
        labels = [truths[key] for key in sorted(grouped)]
        probs = [np.mean(grouped[key], axis=0) for key in sorted(grouped)]
    else:
        raise ValueError("Unknown paper-recipe checkpoint selection")
    metrics = classification_metrics(labels, np.asarray(probs))
    result = compact_report(raw)
    result.update(selection_score=metrics["macro_f1"], selection_metric=selection,
                  selection_population_metrics=metrics)
    return result


class PaperBaselineCampaign(Campaign):
    def __init__(self, protocol, root, **kwargs):
        if (protocol.get("protocol_id") != PROTOCOL_ID or not protocol.get("baseline_only")
                or protocol.get("protocol_hash") != canonical_hash(resolved_identity(protocol))):
            raise ValueError("Invalid or edited paper-baseline protocol")
        super().__init__(protocol, root, **kwargs)

    def engine_config(self, job):
        return engine_config(self.protocol, job)

    def assert_training_allowed(self):
        assert_not_held(self.root)
        return super().assert_training_allowed()

    def admit_group(self, name, jobs):
        if (self.root.parent / "SOURCE_ONLY.json").exists() and any(j["kind"] != "source" for j in jobs):
            raise RuntimeError("Only source fits are authorized while the parity audit proceeds")
        return super().admit_group(name, jobs)

    def validation_report(self, model, collator, records, memory, config):
        if any(row["split"] != "validation" for rows in records.values() for row in rows):
            raise ValueError("Checkpoint selection only accepts validation records")
        raw = evaluate_domains(model, None, collator, records, memory, config,
                               method="sequential", selection_metric="macro_f1")
        return selection_report(raw, config["selection_protocol"])

    def _run_source(self, job, config, directory):
        result = super()._run_source(job, config, directory)
        result.update(selection=config["selection_protocol"], recipe=config["recipe"],
                      updates=config["updates"], recipe_model=config["model"])
        return result

    def _run_joint(self, job, config, directory):
        if (self.root.parent / "SOURCE_ONLY.json").exists():
            raise RuntimeError("Joint is deferred while the parity audit proceeds")
        result = super()._run_joint(job, config, directory)
        result.update(selection=config["selection_protocol"], recipe=config["recipe"],
                      updates=config["updates"], recipe_model=config["model"])
        return result

    def _run_target(self, *args, **kwargs):
        raise ValueError("CL branches require a separately declared fixed-layout scope plan")


def _load(path):
    return json.loads(Path(path).read_text())


def _immutable(path, value):
    path = Path(path)
    if path.exists() and _load(path) != value:
        raise ValueError(f"Refusing to replace a frozen artifact: {path}")
    atomic_json(path, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    resolve_parser = sub.add_parser("resolve")
    resolve_parser.add_argument("--base-protocol", type=Path, required=True)
    resolve_parser.add_argument("--recipes", type=Path, default=Path("configs/protocols/speech_paper_lora_baselines.json"))
    resolve_parser.add_argument("--output", type=Path, required=True)
    resolve_parser.add_argument("--plan-output", type=Path, required=True)
    for name in ("run", "status", "freeze-report", "final-test", "report"):
        p = sub.add_parser(name)
        p.add_argument("--protocol", type=Path, required=True)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--session", type=Path, required=True)
        p.add_argument("--operational", type=Path, required=True)
        p.add_argument("--rclone-remote", default="cl_results:")
        p.add_argument("--local-remote", type=Path)
        if name in ("run", "final-test"):
            p.add_argument("--plan", type=Path, required=True)
        if name == "run":
            p.add_argument("--max-jobs", type=int)
        if name == "final-test":
            p.add_argument("--job", required=True)
        if name == "report":
            p.add_argument("--split", choices=("validation", "test"), default="test")
            p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "resolve":
        protocol = resolve(_load(args.base_protocol), _load(args.recipes))
        _immutable(args.output, protocol)
        plan = baseline_plan(protocol)
        _immutable(args.plan_output, plan)
        print(json.dumps({"protocol_hash": protocol["protocol_hash"], "jobs": len(plan["jobs"])}))
        return
    protocol = _load(args.protocol)
    remote = (LocalDirRemote(args.local_remote) if args.local_remote else
              RcloneRemote(args.rclone_remote, "continual-cognitive-speech/" + protocol["campaign_id"],
                           RESULT_FOLDER_ID))
    campaign = PaperBaselineCampaign(protocol, args.root, remote=remote,
                                      session=read_session(args.session), operational=_load(args.operational))
    if args.command in {"run", "freeze-report", "final-test"}:
        assert_not_held(campaign.root)
    from . import v2_select
    # An interrupted freeze/report can leave its JSON present but its archive
    # unverified. Recover these even after the test gate prevents run_plan.
    if args.command in {"freeze-report", "final-test", "report"}:
        campaign.ensure_recovered()
    if args.command == "status":
        result = campaign.status()
    elif args.command == "run":
        plan = _load(args.plan)
        if plan != baseline_plan(protocol):
            raise ValueError("Expected the unchanged S6/J3 baseline plan")
        result = campaign.run_plan(plan, max_jobs=args.max_jobs)
    elif args.command == "freeze-report":
        result = v2_select.freeze_report(campaign)
    elif args.command == "report":
        from ccspeech.evaluation.paper_baselines import summarize
        destination = args.output.resolve()
        if not destination.is_relative_to(campaign.root / "reports"):
            raise ValueError("Aggregate reports must stay in the private campaign reports directory")
        report = summarize(campaign.root, protocol, split=args.split)
        _immutable(destination, report)
        snapshot = build_snapshot(campaign.root, campaign.staging, campaign.ledger,
                                  kind="report", job_key="paper_baseline_class_f1", label=args.split,
                                  files=[str(destination.relative_to(campaign.root))],
                                  metadata={"kind": "baseline_class_f1", "split": args.split,
                                            "protocol_hash": protocol["protocol_hash"]})
        campaign._submit(snapshot, barrier=True)
        result = {"report": str(destination), "verified_snapshot": snapshot.name}
    else:
        jobs = {job["key"]: job for job in _load(args.plan)["jobs"]}
        result = v2_select.final_test(campaign, jobs[args.job])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
