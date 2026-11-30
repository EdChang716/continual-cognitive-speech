"""``python -m ccspeech v2 ...``: speech_vast_v2 (r4) protocol, queue and backups.

Nothing here provisions resources. ``run`` trains only the jobs of an explicit
plan, subject to the persisted session deadline, free-space reserve and
verified-backup barriers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RESULT_FOLDER_ID = "1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf"


def _load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _write(path: Path, value: dict) -> None:
    from .training.state import atomic_json
    if path.exists() and _load(path) != value:
        raise FileExistsError(f"{path} exists with different content; generated artifacts are immutable")
    atomic_json(path, value)


def _protocol(args) -> dict:
    protocol = _load(args.protocol)
    if getattr(args, "data_root", None):
        protocol["data"]["root"] = str(args.data_root)
    if getattr(args, "device", None):
        protocol["runtime"]["device"] = args.device
    return protocol


def _campaign(args):
    from .backup import LocalDirRemote, RcloneRemote
    from .training.v2_runner import Campaign, read_session
    protocol = _protocol(args)
    remote = _remote(args, protocol)
    operational = _load(args.operational) if args.operational else {}
    if args.command == "bootstrap":
        return Campaign.bootstrap(protocol, args.root, remote=remote, operational=operational or None)
    session = read_session(args.session) if args.session else None
    return Campaign(protocol, args.root, remote=remote, operational=operational, session=session)


def _remote(args, protocol):
    from .backup import LocalDirRemote, RcloneRemote
    campaign_id = protocol["campaign_id"] + ("_pilot" if protocol.get("pilot") else
                                             "_smoke" if protocol["smoke"] else "")
    if args.remote == "rclone":
        remote = RcloneRemote(args.rclone_remote, f"continual-cognitive-speech/{campaign_id}", RESULT_FOLDER_ID)
    else:
        if not args.local_remote:
            raise SystemExit("--local-remote is required with --remote local")
        remote = LocalDirRemote(args.local_remote)
    return remote


def _common(parser, *, campaign=True):
    parser.add_argument("--protocol", type=Path, required=True, help="Resolved protocol JSON")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device")
    if campaign:
        parser.add_argument("--root", type=Path, required=True, help="Campaign output root (ignored by Git)")
        parser.add_argument("--remote", choices=["rclone", "local"], default="rclone")
        parser.add_argument("--rclone-remote", default="cl_results:")
        parser.add_argument("--local-remote", type=Path, help="Filesystem remote for qualification tests")
        parser.add_argument("--session", type=Path, help="Persisted session.json (read only)")
        parser.add_argument("--operational", type=Path, help="Measured operational manifest JSON")


def _order(value: str) -> list[str]:
    mapping = {"en2zh": ["en", "zh"], "zh2en": ["zh", "en"]}
    if value not in mapping:
        raise argparse.ArgumentTypeError("order must be en2zh or zh2en")
    return mapping[value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ccspeech v2",
                                     description="speech_vast_v2_20261130_r4 runner (validation-only selection)")
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help="Resolve the planning contract into an immutable protocol")
    resolve.add_argument("--contract", type=Path, default=Path("configs/protocols/speech_vast_v2.json"))
    resolve.add_argument("--output", type=Path, required=True)
    resolve.add_argument("--data-root", default="data")
    resolve.add_argument("--checkpoint-every", type=int, default=100000,
                         help="Local mid-epoch resume-save interval in optimizer updates (epoch ends always save)")
    resolve.add_argument("--amendment", type=Path,
                         help="Versioned scope amendment (e.g. configs/protocols/speech_vast_v2_r4_amendment1.json)")
    resolve.add_argument("--pilot", action="store_true",
                         help="Timing pilot: truncated, flagged smoke+pilot, separate campaign ID, never selectable")
    resolve.add_argument("--max-steps-per-stage", type=int, help="Pilot only: current updates per stage")
    resolve.add_argument("--evaluation-limit", type=int, help="Pilot only: validation participants per language")
    resolve.add_argument("--train-limit", type=int, help="Pilot only: TRAIN participants per language")
    core = commands.add_parser("plan-core", help="Write the S6 + J3 + A30 plan in priority order")
    _common(core, campaign=False)
    core.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("preflight", help="Verify data, counts, capacities and a plan; no test labels")
    _common(check, campaign=False)
    check.add_argument("--plan", type=Path)
    check.add_argument("--load-model", action="store_true", help="Also load the pinned model and audit scopes")
    run = commands.add_parser("run", help="Run admitted groups of a plan with verified backups")
    _common(run)
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--groups", nargs="*")
    run.add_argument("--max-jobs", type=int)
    for name, text in (("select-method", "Per-order replay-method selection (six validation cells)"),
                       ("select-scope", "Per-order scope selection for the selected method")):
        command = commands.add_parser(name, help=text)
        _common(command)
        command.add_argument("--order", type=_order, required=True)
    for name in ("plan-b", "plan-d", "plan-c"):
        command = commands.add_parser(name, help=f"Write the {name[-1].upper()} plan from frozen selections")
        _common(command)
        command.add_argument("--output", type=Path, required=True)
        if name == "plan-c":
            command.add_argument("--d-plan", type=Path, required=True)
    freeze = commands.add_parser("freeze-report", help="Freeze the reporting manifest before final tests")
    _common(freeze)
    test = commands.add_parser("final-test", help="Score one frozen run on the locked test split")
    _common(test)
    test.add_argument("--plan", type=Path, required=True)
    test.add_argument("--job", required=True)
    status = commands.add_parser("status", help="Aggregate ledger status (no clinical content)")
    _common(status)
    boot = commands.add_parser("bootstrap", help="Rebuild an EMPTY campaign root from the newest verified "
                                                  "remote control state (after total local loss)")
    _common(boot)
    recover = commands.add_parser("recover", help="Reconcile interrupted evictions")
    _common(recover)
    restore = commands.add_parser("restore", help="Hash-verified restore of archived files")
    _common(restore)
    restore.add_argument("--job", required=True)
    restore.add_argument("--path", action="append", required=True)
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    from .training import v2_protocol as protocol_module
    if args.command == "resolve":
        contract = _load(args.contract)
        runtime = {"checkpoint_every": args.checkpoint_every}
        for key in ("max_steps_per_stage", "evaluation_limit", "train_limit"):
            if getattr(args, key) is not None:
                if not args.pilot:
                    raise SystemExit(f"--{key.replace('_', '-')} requires --pilot")
                runtime[key] = getattr(args, key)
        resolved = protocol_module.resolve_protocol(contract, data_root=args.data_root, runtime=runtime,
                                                    smoke=args.pilot, pilot=args.pilot,
                                                    amendment=_load(args.amendment) if args.amendment else None)
        _write(args.output, resolved)
        print(json.dumps({"protocol": str(args.output), "protocol_hash": resolved["protocol_hash"]}, indent=2))
    elif args.command == "plan-core":
        plan = protocol_module.core_plan(_protocol(args))
        _write(args.output, plan)
        print(json.dumps({"plan": str(args.output), "jobs": len(plan["jobs"]),
                          "groups": [g["name"] for g in plan["groups"]]}, indent=2))
    elif args.command == "preflight":
        protocol = _protocol(args)
        plan = _load(args.plan) if args.plan else None
        result = protocol_module.preflight(protocol, plan)
        if args.load_model:
            from copy import deepcopy
            from .models import configure_updates
            from .training.v2_runner import Campaign
            config = protocol_module.engine_config(protocol, protocol_module.source_job("en", protocol["seeds"][0]))
            model, _, _ = Campaign._build(config)
            result["model"] = model.metadata()
            result["scopes"] = {}
            for scope in protocol_module.SCOPES:
                stats = configure_updates(deepcopy(model), protocol_module.scope_updates(protocol, scope))
                result["scopes"][scope] = {key: stats[key] for key in
                                           ("policy", "scope", "selected_layers_by_scope", "trainable_parameters",
                                            "total_parameters", "encoder_trainable_parameters",
                                            "head_trainable_parameters")}
                result["scopes"][scope]["adapter_modules"] = len(stats["adapter_modules"])
        print(json.dumps(result, indent=2))
    else:
        campaign = _campaign(args)
        from .training import v2_select
        if args.command == "run":
            print(json.dumps(campaign.run_plan(_load(args.plan), groups=args.groups, max_jobs=args.max_jobs), indent=2))
        elif args.command == "select-method":
            print(json.dumps(v2_select.select_method(campaign, args.order)["winner"], indent=2))
        elif args.command == "select-scope":
            print(json.dumps(v2_select.select_scope(campaign, args.order)["winner"], indent=2))
        elif args.command in {"plan-b", "plan-d", "plan-c"}:
            if args.command == "plan-b":
                plan = v2_select.plan_b(campaign)
            elif args.command == "plan-d":
                plan = v2_select.plan_d(campaign)
            else:
                plan = v2_select.plan_c(campaign, _load(args.d_plan))
            _write(args.output, plan)
            print(json.dumps({"plan": str(args.output), "jobs": len(plan["jobs"])}, indent=2))
        elif args.command == "freeze-report":
            print(json.dumps({"content_hash": v2_select.freeze_report(campaign)["content_hash"]}, indent=2))
        elif args.command == "final-test":
            jobs = {job["key"]: job for job in _load(args.plan)["jobs"]}
            print(json.dumps(v2_select.final_test(campaign, jobs[args.job])["job_key"]))
        elif args.command == "bootstrap":
            print(json.dumps(campaign.bootstrap_report, indent=2, default=str))
        elif args.command == "status":
            print(json.dumps(campaign.status(), indent=2))
        elif args.command == "recover":
            from .backup import recover_evictions
            print(json.dumps(recover_evictions(campaign.root, campaign.ledger, campaign.remote), indent=2))
        elif args.command == "restore":
            print(json.dumps(campaign.restore(args.job, args.path), indent=2))


if __name__ == "__main__":
    main()
