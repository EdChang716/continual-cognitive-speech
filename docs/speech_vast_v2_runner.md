# Speech Vast v2 (r4) runner

Implementation of the `speech_vast_v2_20261130_r4` planning contract ([plan](speech_vast_experiment_plan.md), [contract](../configs/protocols/speech_vast_v2.json), [backup protocol](vast_backup_protocol.md)). This document records what is implemented and tested. It is **not** evidence of GPU qualification, pilot timings or research results.

## Code map

| Module | Responsibility |
|---|---|
| `training/loop.py` (shared, extended) | StepLR per epoch, minimum-epoch/patience early stopping (durable across resume), global gradient clipping, ER `replay_ce_weight`, DER++ alpha/beta, auxiliary first-encounter reservoirs (`admission_memories`), adaptive Smart (`smart_replay_adaptive`), sparse global replay (`mbpa_speech`), quiescent `on_checkpoint` hook |
| `methods/smart_replay.py` | Adaptive Smart Replay controller port with the declared full-pass/time-progress/3-of-4 cap adaptations; resumable state; separate from legacy `smart_er` |
| `methods/optim.py` (extended) | `clip_scope="global"`, schedule LR factor |
| `training/prediction.py` (extended) | Equal-language selection on participant `macro_f1` |
| `training/v2_protocol.py` | Contract → resolved protocol (research resolution pins the r4 contract hash, seeds 31/42/200, mixture 6, speech_v4); job identities; S6+J3+A30 core plan; engine configs; scope mapping; data preflight (hashes, counts, tail rule, label-free test, capacities, sparse triggers) |
| `training/v2_runner.py` | `Campaign`: source/joint/target jobs on the shared engine; ledger states; completion snapshots and barriers; remote-resume cadence with backpressure; restore-from-archive; eviction sweep; group admission against the persisted deadline; training lock and final-test gate |
| `training/v2_select.py` | Per-order method and scope selection (six validation cells), B/D/C plans, immutable selections, reporting-manifest freeze, final test |
| `backup/` | Snapshot freezing (hard links at quiescent boundaries, SHA256+MD5 manifest, dedup references), publication (copy → check → manifest-hash check → `VERIFIED.json` last), archive ledger, single-slot upload worker, verified eviction/recovery, SHA-verified restore, free-space reserve, rclone copy/check-only adapter |
| `v2_cli.py` | `python -m ccspeech v2 ...` |

## Jobs and identities

- `S-<lang>-s<seed>`: own-language TRAIN, own-language participant macro-F1 selection, four reservoirs (5/10/15/20%) fed from epoch-1 pre-update logits and frozen public-backbone keys with private RNGs. `best.pt` and `memory/m05|m10|m15|m20.pt` are pinned; its validation evaluation on both languages is the single-language baseline row.
- `J-s<seed>`: TRAIN union, equal-language macro-F1 selection, fixed inherited English-base recipe (no LR candidates).
- `T-<order>-<method>-<scope>-m<pct>-s<seed>`: restores the verified source weights and the branch's memory by SHA256 and exact source identity, seeds RNG/adapters/optimizer identically for every method, completes every target pass (no early stop), selects on direct equal-language macro-F1. MbPA evaluates direct/nearest/random on the same selected checkpoint and memory; its source-local view uses the branch's own scope and capacity.
- Scientific identity = canonical hash of the job's engine config without paths/devices or group labels. Source identity excludes target methods, scopes, coefficients and capacities.

## Commands

```bash
python -m ccspeech v2 --help
python -m ccspeech v2 resolve --output runs/vast_v2/campaign/protocol.json --data-root data
python -m ccspeech v2 plan-core --protocol runs/vast_v2/campaign/protocol.json --output runs/vast_v2/campaign/plan_core.json
python -m ccspeech v2 preflight --protocol runs/vast_v2/campaign/protocol.json --plan runs/vast_v2/campaign/plan_core.json [--load-model]
# Timing pilot (separate *_pilot campaign; never selectable):
python -m ccspeech v2 resolve --pilot --max-steps-per-stage 20 --evaluation-limit 2 --output runs/vast_v2/pilot/protocol.json
python -m ccspeech v2 run --protocol ... --plan ... --root runs/vast_v2/campaign \
  --session runs/vast_v2/session.json --operational runs/vast_v2/operational.json [--groups S J] [--max-jobs N]
python -m ccspeech v2 select-method --order en2zh ...;  python -m ccspeech v2 plan-b --output ... ...
python -m ccspeech v2 select-scope  --order en2zh ...;  python -m ccspeech v2 plan-d --output ... ...
python -m ccspeech v2 plan-c --d-plan ... --output ...   # only after every D group is verified
python -m ccspeech v2 freeze-report ...;  python -m ccspeech v2 final-test --plan ... --job ...
python -m ccspeech v2 status|recover|restore ...
# After total loss of the local filesystem (EMPTY root only):
python -m ccspeech v2 bootstrap --protocol ... --root runs/vast_v2/campaign --operational ...
# Runtime qualification (pilot campaigns only):
python scripts/v2_qualify.py timing --output runs/vast_v2/qualification/timing
python scripts/v2_qualify.py drive --output runs/vast_v2/qualification/drive
```

## Durable control state and restart safety

Every verified archive barrier also publishes a content-addressed control state (`control/states/<id>/` with `VERIFIED.json`) and then an append-only pointer (`control/pointers/<ns>-<sha>.json`). It contains the ledger, the ORIGINAL session deadline, the resolved protocol, plans, selections, group summaries, reports, the operational manifest and the code identity (commit, dirty flag, package hash); never credentials or raw inputs. It is not itself a ledger snapshot, so identities are not recursive. `bootstrap` refuses a root that already has a ledger, restores the newest verifiable state, restores small evidence files of archived jobs by SHA, and leaves checkpoints remote until a dependency needs them. Completed jobs are skipped, never retrained.

A campaign root is bound to one resolved protocol and one original session (`control/`); a different protocol or deadline is refused. Both `run_plan` and a direct `run_job` first retry persisted unverified snapshots; `admit_group` refuses while any persisted backup is unresolved (other than this process's in-flight upload).

Pilot campaigns (`resolve --pilot`) use a separate `*_pilot` campaign identity. Their sources may cover only part of TRAIN (recorded as `source_coverage`) but must hold more buffer entries than the MbPA K; pilot sources fan out only to pilot targets in the same campaign. Selection, report freezing and final tests reject pilot evidence. Research sources must observe every TRAIN window.

Optional C (after every D group is verified) groups each replay method over both directions x three seeds at each direction's frozen scope; already completed A/B cells are reused, so new fits stay within 0–18.

`run` uses `--remote rclone` (remote `cl_results:`, base `continual-cognitive-speech/<campaign_id>`, result folder root) by default; `--remote local --local-remote DIR` is for qualification in a separate directory. The operational manifest supplies measured `estimates_seconds`, `remote_resume_interval_seconds`, `final_reserve_seconds`, `reserve_bytes` (never below 40 GiB in research), `projected_job_bytes` and `retention_enabled`.

## Acceptance criteria covered by tests

| Requirement | Tests |
|---|---|
| v4 counts/hashes/tail rule/label-free test; stale v3 hash rejected; research resolution rejects 42/43/44, mixture 10, speech_v3, edited contract | `test_v2_protocol.py` |
| Six distinct sources; byte-identical source weights/memory across methods; baseline predictions identical (max diff 0.0) | `test_v2_runner.py::test_targets_reuse_*` |
| Four capacities from one stream; equal initial memories across methods; once-only admission; reservoirs do not perturb RNG | `test_source_fit_builds_*`, `test_same_budget_*`, `test_v2_loop.py::test_auxiliary_reservoirs_*` |
| StepLR, minimum-epoch/patience incl. durable early-stop resume; macro-F1 selection | `test_v2_loop.py` |
| ER weight and DER alpha/beta numeric loss terms; DER algebra | `test_v2_loop.py` |
| Adaptive Smart: allocation from gradients, min current, full-pass budget, exact interrupted resume | `test_v2_loop.py::test_smart_*`, runner checks |
| Sparse triggers 3 (en→zh) / 2 (zh→en), no retrigger; K < smallest capacity | loop + preflight tests |
| MbPA views on one checkpoint; evaluation-pending resume with zero further updates; B/D local baseline at matching capacity/scope | `test_training_complete_evaluation_pending_*` |
| Per-order selection, six cells, missing/unverified/edited/smoke evidence rejected; B 24 / D 18 plans; D without C; C after D; immutable selections | `test_per_order_selection_*`, `test_selection_rejects_*` |
| Snapshots: interrupted upload, receipt last, conflicts, same-size corruption, orphan reconciliation, missing/cyclic/dangling references, bad download hash, crash before/after unlink, protection-aware recovery, refusals, single pending upload, 40 GiB reserve, rclone verb allowlist | `test_v2_backup.py` |
| Evicted completed run restores identical weights/memory; corrupted local copy quarantined; missing archive blocks recovery without retraining; restart retries persisted failed backups; resume from a verified remote resume snapshot matches uninterrupted training | `test_v2_runner.py` |
| Final test requires a frozen manifest bound to the exact run entry, verifies SHA before opening labels, archives test outputs, then blocks all training/selection | `test_final_test_*` |
| Deadline/reserve admission, conservative piloted vs end-to-end measured costs, exact source identity before fan-out | `test_admission_*`, `test_source_fan_out_*` |

## Not yet implemented or qualified

- GPU qualification with the pinned Whisper-medium: full-FT/LoRA scope timings, Smart overhead, MbPA local-inference cost, checkpoint sizes, atomic-save/snapshot/restore peaks, Drive upload/verify throughput, measured remote-resume cadence and recovery gap. The operational manifest values must come from these measurements.
- Aggregate reporting (three-seed mean ± SD tables, transfer diagnostics, cross-run bootstrap summaries). Per-run final-test reports include participant bootstrap intervals.
- Caching of static log-Mel/tokenized inputs (an efficiency optimization only).
