# Paper-recipe LoRA baseline comparison

**Current status (2026-12-01):** the user chose to finish the six single-language fits and tests while the input/model audit ran. All six fits and tests completed with verified backups; Joint is deferred. `SOURCE_ONLY.json` blocks the original full queue. The [completed input/model audit](input_model_audit_20261201.md) documents verified equivalence, remaining differences and reference-execution controls. The run commands below describe the original full plan and must not be used to bypass that campaign state.

This separate campaign reruns English-only, Mandarin-only and joint training with seeds **31, 42, 200**. It transfers the audited MCIVoice/Whisper-DRF recipes while preserving the existing TAUKADIAL v4 audio, ASR text, participant splits, tail rule and official diagnoses. It does not overwrite the earlier full-Whisper r4 campaign or restore old clinical weights.

The input audit found substantive differences from the old project: source-assisted reference text versus current ASR, different participant splits and some differing diagnoses. Source audio correspondence does not make the experiments identical. Current inputs and all differences remain versioned; no diagnosis is changed to match the old project. The user requested the previous campaign's test results before this rerun, so these experiments are declared diagnostic follow-ups, not a newly untouched test evaluation.

## Frozen recipes

The executable authority is [speech_paper_lora_baselines.json](../configs/protocols/speech_paper_lora_baselines.json). The single-language recipes match the model/optimization fields of WhisperCARE v4 Supplement Table S7; joint uses the canonical CL `CAF_joint_top2` English-base recipe with a binary head and the bilingual training union.

| Setting | English / Delaware | Mandarin / Chou | Joint / English-base reference |
|---|---|---|---|
| Backbone | Whisper-medium | Whisper-medium | Whisper-medium |
| Encoder / decoder layer mixture | 6 / 6 | 10 / 10 | 6 / 6 |
| LoRA last encoder / decoder blocks | 10 / 10 | 6 / 6 | 10 / 10 |
| LoRA rank / alpha / dropout | 4 / 8 / .10 | 32 / 64 / .05 | 16 / 32 / .05 |
| LR / weight decay | 5e-6 / .001 | 5e-5 / .001 | 1e-4 / .01 |
| Objective | TRAIN-frequency weighted CE | Focal gamma 2, unweighted | TRAIN-frequency weighted CE |
| Epoch cap | 10 | 7 | 10 |
| StepLR interval / gamma | 2 / .1 | 3 / .1 | 2 / .1 |
| Early stopping | Minimum 5, patience 3 | Disabled | Minimum 5, patience 3 |
| Checkpoint selection | Validation segment macro-F1 | Validation segment macro-F1 | Pooled validation participant macro-F1, one-stage probability mean |
| Checkpoint ties | Latest tied epoch | Latest tied epoch | Latest tied epoch |

All use batch size 2, evaluation batch size 2, float32, hidden size 128, fusion dropout .1, `CI classification ` with the legacy EOS prefix, and a maximum of 448 decoder tokens. Source-paper direct FT and LoRA did not use the previous r4's gradient clipping; this rerun sets `max_grad_norm: null`. Weighted CE derives `N/(C*count)` only from that fit's TRAIN windows and uses the original target-weight-sum mean reduction. Focal loss follows the reference's unweighted per-example CE formula. These objectives currently support supervised baseline training; replay objective extensions are not silently inferred.

`padding_policy: legacy_unmasked` explicitly restores old CAF padding behavior and attention calls. The original masked mode remains the default for r4 and existing users. The old and new collators were checked with the pinned tokenizer on all 1,008 current windows. Different data, minibatch order, seeds and framework kernels still preclude a bitwise reproduction claim.

## Run and resume

Use the existing authorized Vast environment, cached public Whisper model and private `cl_results:` rclone remote. No credentials belong in Git. The original persisted rental deadline is reused.

```bash
python -m ccspeech.training.paper_baselines resolve \
  --base-protocol runs/vast_v2/research/protocol.json \
  --output runs/paper_lora_20261201/protocol.json \
  --plan-output runs/paper_lora_20261201/plan.json

python -m ccspeech.training.paper_baselines run \
  --protocol runs/paper_lora_20261201/protocol.json \
  --plan runs/paper_lora_20261201/plan.json \
  --root runs/paper_lora_20261201/campaign \
  --session runs/vast_v2/session.json \
  --operational runs/vast_v2/research/operational.json
```

The plan is S6 followed by J3. Verified source checkpoints are retained; completion snapshots, mid-run recovery and restored checkpoint hashes use the existing archive machinery. Reissuing the same run command resumes incomplete work and skips verified completed fits. Data, predictions, labels, checkpoints and aggregate reports remain private under ignored directories and the existing restricted Results Drive folder. The dedicated campaign path prevents collision with r4 archives.

Before launch, run the disposable GPU check with `.venv/bin/python scripts/qualify_paper_lora.py --protocol runs/paper_lora_20261201/protocol.json --output runs/paper_lora_20261201/qualification.json`. It checks one TRAIN-only forward/backward update and exact checkpoint reload for each recipe; it does not tune settings or estimate accuracy. Then `bash scripts/paper_lora_queue.sh` starts the complete sequence in tmux, including fixed-checkpoint test evaluation and verified report backup. The queue reuses the original persisted rental deadline.

Local verification: the complete suite passed **613 tests with one skip**, followed by **two additional launch/recovery regression tests**. These include loss formulas, legacy padding, fixed adapter scopes, real tiny-Whisper training and restore, all nine baseline identities, and integrity checks for class-F1 reports.

After all nine fits finish, `freeze-report` and `final-test --plan ... --job ...` use the same common CLI arguments. No test result selects a checkpoint, threshold or seed. Keep legacy one-stage vote/mean metrics and current two-stage probability-mean metrics as separately named views.

## Fixed-layout scope ablations

Base training updates both existing LoRA streams plus the added CAF layers. After a source fit, use `select_fixed_lora_scope(model, scope)` from `ccspeech.models.updates`, then construct a fresh optimizer. Every scope starts from the identical saved source weights; adapter rank, layers and targets stay fixed.

| Scope | Trainable parameters |
|---|---|
| `encoder` | Existing encoder LoRA A/B only |
| `decoder` | Existing decoder LoRA A/B only |
| `both` | Both existing LoRA streams only |
| `fusion_classifier` | Both cross-attention projection modules and the final MLP only |

All other tensors, including original Whisper weights, layer mixtures and attentive pooling, are frozen during these ablations. The API records the exact trainable names and unchanged adapter-layout hash, and clears stale gradients. These are trainability switches, not reinjection of new adapters. Both domain orders and all three seeds remain required for a future CL comparison; this baseline-only runner does not automatically launch those branches or combine incompatible source layouts.

## Reference-execution controls

An input/model parity audit provides two opt-ins: `model.head_numerics: legacy` and `updates.forward_order: base_first`. They preserve the reference's stacked layer reduction, attentive mean/std graph and sliced layout, and base-before-adapter computation order. Legacy head numerics require `padding_policy: legacy_unmasked`. Existing defaults remain `current` and `adapter_first`, and the committed baseline recipes have not been switched.

These options preserve state-dictionary keys/shapes. Controlled tests execute the actual pinned reference model with identical input tensors and mapped weights; this is distinct from reproducing its initialization or fitted results. Whole-training equivalence also requires matching the reference's initialization sequence, Torch DataLoader batch order, dropout RNG state, input text/audio, population, and runtime. An audio filename or common source dataset does not establish those conditions.

`AUDIT_HOLD.json` beside a campaign blocks new training and final-test admission. The later user choice permits source-only experiments during the audit: `SOURCE_ONLY.json` blocks Joint and the full queue while the six single-language fits/tests finish. Neither marker changes a scientific configuration or deletes a checkpoint.
