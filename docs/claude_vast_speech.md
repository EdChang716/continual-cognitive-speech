# Claude on Vast.ai: implement and execute speech protocol v2

You are working on the GPU instance Edward has opened. Prepare and run the course project in `git@github.com:EdChang716/continual-cognitive-speech.git`. **Do not provision another instance, restart an unrelated job, or change another project's queue.** This handoff includes required engineering work before the new research schedule is launchable. Do not execute the old RunPod/staged-v1 queue and call it v2.

**Operational revision 3 uses one GPU and approximately 200 GB of local working storage.** Archive complete results to the designated private Drive and evict eligible local checkpoint copies only after integrity verification, as specified below. This does not change the research parameters, three seeds, both orders, stage priorities or existing 48-hour deadline. Do not launch a second GPU worker or assume two GPUs were rented. The archive-aware queue and retention manager still need implementation and testing.

The active planning identity is `speech_vast_v2_20261130_r4`, with **data release 4 / speech_v4**. Remove only terminal windows shorter than 15 seconds after an earlier window from the same recording; preserve whole recordings under 15 seconds. This changes window counts and replay capacities, not source ASR, participant splits or quarantine decisions. Keep operational revision 3's storage policy and the persisted session deadline.

Read these files after cloning:

1. `AGENTS.md`.
2. `docs/speech_vast_experiment_plan.md` — experimental design and execution priority.
3. `configs/protocols/speech_vast_v2.json` — machine-readable planning contract, **not an existing engine config**.
4. `docs/speech_parameter_provenance.md` — verified prior settings, source versions and limits.
5. `docs/vast_backup_protocol.md` — authentication, immutable uploads and recovery.
6. `docs/mcivoice_architecture.md`, `docs/speech_preprocessing_v4.md`, `docs/verification.md` — architecture, current data contract and versioned verification evidence. Where old staged-v1 defaults conflict, the active Vast contract governs the new campaign; preserve old results as their original protocol.

Dataset input Drive: **https://drive.google.com/drive/folders/1F8PnLDto77jWNNTvXChJH-DefKO3Z6Gp**

Result/checkpoint Drive: **https://drive.google.com/drive/folders/1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf?usp=sharing**

Results must go inside `continual-cognitive-speech/<persisted-campaign-id>/` under that exact result folder. Keep the data folder read-only. Upload each source checkpoint and each individual completed run, then a method-group summary after both orders/all seeds. Also preserve consistent resume snapshots on a measured remote-backup cadence, separately from frequent atomic local saves. Do not wait until all source fits or the entire campaign ends to back up; do not upload a new full checkpoint pair at every epoch by default.

## 1. Connect, authenticate, clone and record the environment

Use the actual instance's Vast Connect command, SSH host/port and persistent mount. If you are already inside the instance, do not request a second connection. Inspect GPU, storage, existing jobs and checkout before changing anything. Reuse working credentials; never display private keys, OAuth tokens or a complete environment dump.

If GitHub access is missing, create a dedicated instance→GitHub SSH key, print **only its public key**, and ask Edward to register it at:

https://github.com/EdChang716/continual-cognitive-speech/settings/keys

Use a narrowly scoped repository deploy key. Read permission suffices to clone; this task includes authorized code fixes/commit/push, so write permission is needed if this instance will push those fixes. User sign-in/key registration and Google OAuth are real authentication steps that may require Edward; do not invent credentials. Concrete key/headless rclone instructions are in `docs/vast_backup_protocol.md`. Verify GitHub host fingerprints instead of disabling SSH host checks.

From the actual persistent workspace:

```bash
git clone git@github.com:EdChang716/continual-cognitive-speech.git
cd continual-cognitive-speech
git status --short
git rev-parse HEAD
nvidia-smi
df -h .
```

If this checkout already exists, reuse it after inspecting its changes. Do not overwrite existing work or reuse another campaign's output paths. Create a `codex/` branch for implementation changes. Record the implementation commit that actually runs, not just the starting commit. The tested training interpreter is Python3.12; install/use it explicitly, or verify that every pinned package has a compatible wheel before substituting another version.

Configure `cl_data` for authorized read access and `cl_results` for authorized upload access. On a headless host use `rclone config`, answer no to browser authentication, and have Edward run the exact `rclone authorize ...` command on his browser-equipped machine. Paste the authorization response directly into the terminal, never into chat, Git or a log. Verify actual folder sharing before clinical uploads and perform a small nonclinical upload/download/hash test. The new result folder must support restricted clinical artifact storage before research training starts.

## 2. Install and restore pinned inputs

Start one persisted 48-hour session clock at setup, including implementation and pilots. The existing standard-library command can record the deadline without launching jobs:

```bash
PYTHONPATH=src python3 -m ccspeech.training.staged start-session \
  --hours 48 --output runs/vast_v2/session.json

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[train,audit,dev]'
export HF_HOME="$PWD/artifacts/huggingface"
export TOKENIZERS_PARALLELISM=false
python -m pytest -q

bash scripts/download_from_drive.sh cl_data 4 speech_v4
python scripts/restore_data.py --release 4 --dataset speech_v4
python -m ccspeech preflight --config configs/experiments/speech_v4_preflight.json
```

Do not restart the deadline on resume or at each phase. The latest local implementation test baseline is 433 passing tests after the v4 update, but run the suite on the actual updated environment; a historical count is not a fresh result. CUDA must work with the pinned packages and actual GPU. Do not silently use CPU or randomly initialized Whisper for research.

Restore verifies `speech_data_v4.zip` against the authoritative SHA256 in `configs/data/release_v4.json` and checks its members. Confirm that this exact release has been published; the handoff does not itself verify an upload. Do not fetch Amazon/Yelp, redo ASR or substitute Chou/Delaware audio/transcripts. All actual audio remains TAUKADIAL-derived. Training is **575 windows / 102 people** (266 English, 309 Mandarin), validation **170 / 26** (71 English, 99 Mandarin), and test **263 / 39** (142 English, 121 Mandarin). Validation-only initialization must not open locked test diagnoses.

The standalone v4 preflight checks inputs; it is not the executable research plan. After implementing the runner, preflight an actual generated research config too. Every new config must explicitly set `data.speech_dir` to `processed/speech_v4` and pin the new train/validation hashes and counts. Historical campaign/pilot code pins v3, and generic fallbacks may select v2; do not reuse those identities or cached weights as v4. V3 source ASR and quality reports remain historical: their WER/CER values do not evaluate v4's retained-window union. The empty-text 6.132-second validation tail is removed by the new rule.

## 3. Implement the missing v2 pieces before research runs

Keep data, models, methods, training, evaluation and backup/orchestration separate. Reuse existing components instead of copying a second training pipeline. Keep legacy specs readable; add explicit versioning, migration rejection and tests where behavior changes. Do not silently accept new JSON fields that the trainer ignores.

| Required change | Existing code to extend / acceptance condition |
|---|---|
| Explicit v4 data contract | New runner configs select `processed/speech_v4`; preflight rejects old/mismatched manifest hashes and counts, validates the tail-only rule, and preserves short whole recordings; historical v3 specs/results remain separate |
| Explicit source phase | `training/engine.py`: train six independent source trajectories once; source cache excludes target method/scope/LR and memory capacity |
| Baseline reuse | Single-language result rows evaluate those same source checkpoint hashes; no separate `reference-en/zh` training |
| Four initial memory states | Source epoch-1 logits/keys feed 5/10/15/20% reservoirs without changing training RNG; persist outside the shared weight identity |
| Domain-specific training priors | Explicit source/target/joint profiles; StepLR, max epochs, specified early-stop/minimum-epoch behavior, common CE and participant macro-F1 selection |
| Target state reset | Every branch restores immutable source weights and the chosen source buffer, then initializes its own optimizer/scheduler/RNG; source files never mutate |
| ER coefficient | Wire `replay_ce_weight`; the old loop currently uses unit replay weight |
| DER coefficient semantics | Binary mean-MSE alpha `.6727537999848822`, replay CE beta `.762724222601884`; verify algebra against class-sum squared error |
| Actual adaptive Smart | Port the controller from `references/smart_replay/historical_controller.py`; implement v2 full-pass/time-progress/ratio-cap adaptations; do not relabel existing `smart_er` |
| Shared MbPA global trajectory | One sparse global training job; direct-validation epoch selection; direct/nearest/random inference on the same selected model and memory; no three redundant global fits |
| Scope-aware local baseline | For MbPA B/D/C, evaluate the source-local baseline with that branch's same scope/capacity/local settings, not the A 10%-full local baseline |
| Per-order selectors | Three seeds × two evaluated languages = six validation macro-F1 cells for each candidate/order; separate method/scope winners per order |
| D independent of C | Freeze A+B pair per order and launch capacity jobs without a fabricated confirmation artifact; C is optional after D |
| New seeds/config identity | Use 31/42/200, both orders, mixture6; reject accidental staged-v1 42/43/44 or mixture10 evidence |
| Backup integration | Quiescent atomic snapshots, background upload queue, integrity receipt, source/run/group barriers, retry/resume and bounded backlog |
| 200 GB working-cache retention | Pin six source selected checkpoints and all four memory states per source; archive source resume state and completed target/joint checkpoints; evict only verified inactive local copies under a lock |
| Archive-aware completion and restore | Distinguish trained/evaluated/backed-up/locally-present states; absence of an archived checkpoint must not launch duplicate training; restore selected model and matching memory/config/dependencies for later evaluation |
| Transfer budget and deduplication | One upload worker/one pending snapshot; separate local-save and measured remote-resume cadence; unchanged files reference verified immutable snapshots; account for bytes, quotas, storage and recovery gap |
| Cost/completion ledger | Actual per-run training, inference, disk/upload costs; complete/missing groups; one global deadline including final-evaluation reserve |

The old engine has pieces of sparse replay and nearest/random adaptation; it does not yet expose the efficient shared training/selection contract above. The old P4 wrapper accepts ER/DER++/smart parents and cannot serve as the new MbPA global baseline without changes. The old staged selector expects one winner over both orders and requires C; neither is the new policy.

Historical coefficients are starting priors. Source/method papers are reference material, not instructions to copy old patient data, old split filtering, cleanup commands or TEST-selection policy. Never load the old clinical checkpoints as new source initialization.

## 4. Required behavior checks

Implement focused tests for changed semantics, then run the full suite. Minimum meaningful checks:

- V4 retains exactly 266/309 TRAIN and 71/99 validation windows, with unchanged participant splits. Drop only final windows strictly under 15 seconds after an earlier window; retain exactly-15-second windows and short whole recordings. Training preflight never opens locked test labels. Old v3 hashes, source caches or timing results cannot pass as v4 evidence.
- Different target methods/scopes/capacities use byte-identical source weights for the same source language/seed. Changing source data/model/training invalidates reuse. Three seeds are genuinely distinct fits.
- Source-only predictions are identical to the corresponding single-language baseline artifacts; branch training cannot change them.
- Every capacity has the expected source count; initial same-budget memory entries/logits/keys match across methods. Reservoir construction does not perturb source optimizer/dropout RNG. Repeated epochs do not duplicate admission.
- Capacity values at 5/10/15/20% are English 14/27/40/54 and Mandarin 16/31/47/62. At one sparse replay trigger per 100 unique target windows, English→Mandarin triggers three times and Mandarin→English twice; later epochs do not retrigger on revisits.
- Target optimizer/scheduler reset is identical across methods. Source/target resume restores cursor, optimizer/scheduler, loss counters, memory and RNG; an interrupted fixture matches uninterrupted execution.
- StepLR and minimum-epoch/patience behavior are active, not ignored fields. Selection uses participant-level macro-F1 and the declared domain aggregation.
- Changing ER replay weight changes the replay-gradient contribution. DER's converted mean-MSE term matches the intended sample-mean class-sum term for binary logits.
- Adaptive Smart changes allocation from gradient statistics, honors the minimum current count, consumes the prescribed current stream, and resumes the identical controller/stream trajectory. Its extra computations and realized exposure are logged.
- MbPA direct/nearest/random share the global checkpoint and source buffer; local predictions restore all global state and never receive query labels. The B/D source-local baseline uses matching capacity/scope. Buffer K8 never degenerates to selecting the whole 5% source buffer by construction.
- Both orders/all three seeds are required before selecting a method/scope or completing a group. A missing seed, edited artifact, wrong hash, pilot result or prematurely opened test report fails selection.
- Capacity planning works with a valid A+B selection and no C; 10% is reused; C does not overwrite D's frozen choice.
- Snapshot/backup tests cover interrupted uploads, conflicting immutable paths, last-marker publication, missing parent source, bad download hash and crash/resume. Never mark a method backed up merely because a directory exists in Drive.
- Retention refuses active checkpoints, pinned source weights/memories, symlinks/out-of-root paths, failed or incomplete verification and remote deletion. Inject a crash before/after local unlink and confirm the ledger recovers without duplicate training or loss of the archive locator.
- A completed run whose weights were evicted restores the same selected model and matching memory/config for inference; source hashes and predictions match before eviction. A training-complete/evaluation-pending MbPA run resumes evaluation without another global fit. A missing or corrupted archive blocks recovery rather than triggering retraining.
- The upload queue admits at most one pending/in-flight immutable snapshot. Projected checkpoint/`.part`/restore peaks respect the measured reserve, with a minimum of 40 GiB; backlog or integrity failure stops new work. Reference-based deduplication rejects missing/cyclic dependencies, and restoration verifies all referenced SHA256 values.

Keep participant metadata, predictions, model weights, logs with clinical text and authentication material out of Git. Commit/push only implementation, tests and sanitized protocol/docs. No force pushes. Preserve local user changes.

## 5. Freeze the actual protocol and qualify the hardware

Before producing research rows, save an immutable resolved protocol manifest, source/target configs, versioned data/model hashes, seeds, order pairs, selected trainable modules, loss conventions, checkpoint metric and dependency graph. Include the user decision: A full fine-tuning; B LoRA. Preserve the planning JSON separately from executable resolved configs.

Use the pinned full Whisper-medium weights for GPU pilots, with limited current steps and clearly flagged sampled validation. Pilot at least full FT, each new update scope, the adaptive Smart controller and the MbPA inference loop. Pilots establish finite losses, memory, throughput and restore behavior; their scores cannot select winners or count as a completed seed.

Measure separate training, direct validation, local inference, checkpoint-save and upload costs. Estimate the six-run A method groups and final-test reserve using full dataset counts. One GPU runs one training process; a CPU/upload worker may overlap safely. Cache static log-Mel/tokenization and frozen retrieval keys, never feature activations from a backbone being fine-tuned. If hardware requires a precision/effective-batch revision, version the common protocol and repeat affected pilots before research starts.

Measure the actual persistent disk allocation and peak staging/checkpoint bytes, not the host card's maximum available capacity. Budget at least 40 GiB free, increasing it if measurements require. Before research, demonstrate one representative checkpoint upload, dependency verification, eligible local eviction and exact restoration in a separate test directory. Pin all six source `best.pt` files (approximately 19 GB total weights) and all four initial memory states per source; keep active resume state plus small result/config/receipt files. The estimated total working set including reserve is 100–155 GB, not a capacity guarantee. Avoid a second copied/compressed archive beside the one pending snapshot.

Record the measured remote-resume interval, maximum recovery gap, expected uploaded bytes and actual account storage/transfer limits in the operational manifest. Maintain frequent local atomic resume saves, immediate completed-source/run backups and a bounded background upload. If a required backup is overdue or fails, wait at a safe boundary and stop new admissions rather than deleting unverified files. Unchanged selected weights can reference an earlier verified immutable snapshot; verify the entire dependency chain. Do not automatically delete remote checkpoint history or assume replacing files avoids transfer quotas.

**The user explicitly removed joint LR calibration in revision2.** Run joint directly with the inherited canonical English-base settings: AdamW LR1e-4, weight decay.01, batch2/no accumulation, StepLR2/.1, maximum10epochs, minimum5/patience3, seeds31/42/200. Keep this campaign's full-FT, binary model and common unweighted CE; the old English base used LoRA/weighted CE, so this is hyperparameter transfer. Validation chooses the checkpoint and early-stop epoch only. Do not create LR candidates, a calibration seed, extra joint fits or an implicit fallback search. Hardware timing pilots remain separate from parameter selection.

## 6. Execute in priority order with immediate backup

Use the plan's exact recipes and counts. Implement a thin versioned CLI/dispatcher around the shared engine; document and verify its actual commands with `--help` before use. This handoff intentionally does not present a nonexistent v2 training command as already executable.

1. **S: 6 source fits**, English and Mandarin ×31/42/200. Save common selected weights plus every source memory budget. Upload/verify each source before allowing dependent branches. These are the single-language baselines.
2. **J: 3 joint fits**, seeds31/42/200, using the fixed inherited English-base recipe. No LR calibration or extra joint candidates.
3. **A: 30 target fits**, five methods ×both orders ×three seeds. Method order: sequential, ER, DER++, adaptive Smart, MbPA++. Within each method alternate directions for seed31, then42, then200. Upload each run immediately; the method summary requires all six verified receipts.
4. **B: 24 fits**, four extra scopes for each direction's validation-selected replay method. A full-scope cells are reused. Include matching local-inference controls if MbPA wins.
5. **D: 18 fits**, capacities5%,20%,15% in that order, six runs per group, on each direction's frozen A+B pair. Reuse10% and all source weights.
6. **C: 0–18 optional fits**, other replay methods at the selected scopes. Skip cells already run in A. Do not change the frozen D pair after seeing C.
7. **Final evaluation/reporting** on every completed preregistered comparison, after freezing the reporting manifest.

Main-through-B has63 training trajectories; throughD has81; optionalC brings it to81–99. MbPA controls share training but add inference cost. No two-day completion claim is valid until pilots and checkpoint/upload costs are measured.

Read the same `runs/vast_v2/session.json` deadline throughout. Reserve at least4hours, or the larger measured final-evaluation/upload requirement. Before admitting a group, include all required seeds/orders, outstanding upload work and the reserve. If A cannot finish, do not spend its remaining budget on B/C/D. Save complete groups and explicitly report unrun cells. A 2/3-seed group is not a complete three-seed result.

Use the immutable backup procedure in `docs/vast_backup_protocol.md`; do not `rclone sync`, `move` or `purge` the live `runs/` tree. Every completed source/run requires `copy`→hash/dependency check→`VERIFIED.json` last. Source dependencies are stored once and referenced by hashes. Keep both selected and resumable states in verified Drive archives; after required immediate evaluation finishes, the retention manager may evict only the eligible local copies. Keep active resume state and pinned source selected weights/memories locally. Persist archive locations and verified completion evidence before eviction. Later evaluation downloads only the needed selected model, matching TRAIN memory, config and dependencies; it does not retrain the global model. Repeated backup failures block admitting new work.

## 7. Evaluate, report and hand back

Selection sees validation only. Per-order method/scope selection averages both languages over all three seeds. The four replay candidates are ER/DER++/adaptive Smart/MbPA++; sequential/joint are reference rows. Use deterministic tie ordering from the manifest. Preserve all compared configurations and their provenance; do not cherry-pick a favorable direction, seed or capacity.

Before opening final labels, freeze a report manifest listing complete A/B/D/C rows and MbPA inference variants, source dependencies, exact configs and selected checkpoints. Then use the existing final-test machinery extended for v2; every local view uses only stored TRAIN labels. No new tuning or selection follows final-test access.

Deliver:

- Baseline matrix: English-only, Mandarin-only, joint, evaluated on English and Mandarin.
- A matrix: five methods, both orders, all three seeds, both languages after source and target stages.
- B scope results, per-order selection artifacts and actual trainable parameter counts.
- D capacity curve with all actual sizes/coverage, frozen pair and missing-capacity flags.
- MbPA sparse-direct/nearest/random controls on common checkpoints; source-local and final-local retention compared at matching scope/capacity.
- Participant accuracy, macro-F1, balanced accuracy, AUROC; seed mean±SD; participant bootstrap intervals and transfer diagnostics. Do not label target-minus-target-only gain as standard FWT without defining its reference.
- Runtime, replay/current counts, local steps, peak GPU memory, storage and upload receipts; completed/failed/unrun counts and remaining work.
- Archive/residency ledger, remote-resume cadence and measured recovery gap, transfer bytes/costs, local eviction receipts and representative restore verification. Distinguish archived-complete results from missing/incomplete experiments.
- Final code commit, complete resolved configs, data/model hashes, reproducible commands and the exact Drive paths. Raw participant outputs stay restricted; public Git contains sanitized code/docs only.

The final handoff must distinguish implemented/tested behavior, completed GPU research runs, timing pilots, inherited historical evidence and pending work. Do not claim the final-paper recipe is fully verified or the result folder is backed up unless its evidence exists.
