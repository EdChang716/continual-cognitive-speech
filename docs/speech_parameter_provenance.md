# Speech parameter provenance and transfer decisions

Audited 2026-11-30 from local source/configuration archives. This document records evidence and proposed transfer rules; it does not certify new GPU runs, a live remote queue, or that an archived recipe is the author's final manuscript choice. No prior clinical weights, participant identifiers, transcripts, or predictions are included.

## Dataset identity

The project's audio-verified source crosswalk maps **TAUKADIAL English to Delaware and Mandarin to Chou**, not ADReSSo. Experimental audio remains reconstructed from TAUKADIAL recordings; the source corpora are reference/provenance material. See [TAUKADIAL preparation](taukadial.md), [audio identity](audio_identity.md), and [transcript comparison](transcript_comparison.md). A filename or the use of English does not establish an ADReSSo match.

## Latest locally located MCIVoice single-cohort results

Archive: `/Users/edward/Downloads/MCIVoice_five_seeds.zip`, internal completion/config timestamps 2026-10-23. SHA-256: `734ac6725f21088a01ba202e38b4fb20978579d5d5ffdbb02c30e561a4f23b25`.

These artifacts disable LoRA (`lora_enable: false`), but that does **not** mean all Whisper parameters were trained. The pinned reference freezes Whisper and directly updates only the last N encoder/decoder blocks: N=6 for Chou and N=10 for Delaware. The `lora_top_n_*` fields also control this direct-FT branch and remain active. The manuscript likewise describes top-layer direct fine-tuning. The archive's exact execution commit is not established. These recipes differ from r4's all-parameter `updates.policy=full`.

| Field | Chou | Delaware |
|---|---|---|
| Backbone / fusion | Whisper-medium / cross-attention CAF | Same |
| Hidden size / dropout / classes | 128 / 0.1 / 2 | Same |
| Prompt | `CI classification `; `legacy_eos` | Same |
| Encoder / decoder mixture layers | 10 / 10 | 6 / 6 |
| Learning rate | `5e-5` | `5e-6` |
| Weight decay | `0.001` | `0.001` |
| Train / evaluation batch | 2 / 2 | 2 / 2 |
| Epoch cap / early stopping | 7 / disabled | 10 / minimum 5, patience 3 |
| StepLR step / gamma | 3 / 0.1 | 2 / 0.1 |
| Loss fields | Focal, gamma 2, no focal class weighting | CE; default inverse-frequency training class weights in pinned trainer |
| Trial-selection rule in archive | Validation `one_stage_subject_vote_macro_f1` | Same |
| Search seed / completed candidates / selected trial | 7 / 5 / 0 | 1 / 5 / 0 |
| Recorded five-seed panel | 7, 13, 42, 314, 9999 | 1, 21, 42, 248, 314 |

The archive's `selection.json` and `provenance.json` document five fixed candidates and validation-based **trial** selection. Within-run **checkpoint** selection is a different operation: the pinned MCIVoice `trainer.py` computes segment validation macro-F1 and saves its best epoch, even when early stopping is disabled. The training metadata supports best-validation-epoch selection. Do not describe the two selection levels as one interchangeable metric. These records do not establish how the historical five-seed panels were originally chosen.

Exact archive members and SHA-256 values:

| Member | SHA-256 |
|---|---|
| `Chou/best_config.yaml` | `6cc286b402af2966628d02f7fe0c15c9d30e9bdc03f0517a8cf3da4bfb440233` |
| `Chou/run_config.yaml` | `2093d54f65230cda0459e1122fd8fa6a67d289bf408fcd7dc55ceaa69bf0e64e` |
| `Chou/selection.json` | `66a1e9fba30666e0f52578d89ee2f05513b6f5c1c899bab708faddcfb949352c` |
| `Chou/provenance.json` | `22096c11254d03a44211d82b6655b91d9a8c59c82b18ed16760ed104edd155c6` |
| `Delaware/best_config.yaml` | `cdd7e46ea03cc70a1229338a815219b64cffb7341d2c3ce8e9b9fb38b247367f` |
| `Delaware/run_config.yaml` | `dc523d58e296eff5193ea2e34488ec04733b7fa4b6a345f9ca96226073e8c560` |
| `Delaware/selection.json` | `0bf663877fca4b1b96bd44730b518659542970173707f450ef4c2688960b1869` |
| `Delaware/provenance.json` | `801da5426efba9f7331a0b4d20b3511e362c56663a8252873d1c6d4794de68b2` |

The Delaware artifact includes legacy `balance_apply_splits: [train, valid, test]`. **Do not transfer that filtering to this project's frozen validation/test populations.** Paths, old split membership, prior weights, destructive checkpoint cleanup, and old upload destinations are also not transferable configuration values.

## Earlier LoRA recipes are separate versions

MCIVoice source is pinned to commit `80c2bfaec794f93918620dd0966b99c369359846` in [the reference repository](https://github.com/EdChang716/MCIVoice_multilingual/tree/80c2bfaec794f93918620dd0966b99c369359846).

- **Delaware June CAF final:** archive `/Users/edward/Downloads/CAF-20260625T145506Z-3-001.zip`, SHA-256 `2e11ae9080f4bc411fd4dbc1f39872cf2f85fc8d2b71cf8add5b2671361745e9`; member `CAF/Delaware/config.yaml`, SHA-256 `6d12291b8a29751c10115c529085247180e1b3d150edbc1ee274b3ffb80ad2a7`. Recipe `CAF_Delaware/top1_t025`: LR `5e-6`, wd `.001`, mixture 6, LoRA rank 4 / alpha 8 / dropout .1, last 10 encoder/decoder adapter layers, max 10 epochs and early stopping.
- **Chou later focal LoRA recipe:** [v5 configuration](https://github.com/EdChang716/MCIVoice_multilingual/blob/80c2bfaec794f93918620dd0966b99c369359846/paper_pipeline/configs/chou_reruns/Chou_MCIVoice_focal_v5_theirsplit_theirtranscript_raw/config.yaml), SHA-256 `a30cb16a2f7fc5f60c56d30a5cc34a5d5830b00aa26573b2f7ba6fbc08e1c420`: LR `5e-5`, wd `.001`, focal gamma 2, 7 epochs, mixture 10, rank 32 / alpha 64 / dropout .05, last 6 encoder/decoder adapter layers.

The Chou `run_20seeds_mcivoice_chou_v5final.py` docstring identifies the v5 configuration, but its actual `SRC_CFG` points to `Chou_MCIVoice_focal/config.yaml`. The model/optimization fields agree; data paths differ. Resolved run artifacts take precedence over a script headline. The older June Chou recipe is also different from the later focal recipe.

## Joint architecture / canonical source-model lineage

Local evidence root: `/Users/edward/Documents/ChatGPT/continual learning/`.

| Evidence | SHA-256 / identity |
|---|---|
| `outputs/stage0_hyperparameters_20261114/audit_sources/62fa211/configs/cl/caf_deterministic.yaml` | `babcc56bad0de33ac51935541907e0ec395ef072cdfd3e3316d137cfbecfca94` |
| `outputs/handoff_review_2026-09-17/speechcare_cl_handoff/02_runs/cl_first_round/S0-All-shared-stage0/seed88/config.yaml` | `fdc1a808b48c9bd0dde33e0a843f536a8dfed177e654b40c841d138656892010` |
| `outputs/stage0_hyperparameters_20261114/search_audit_from_project_chat.md` | `5825dc7c5dc7bee514531d6e4eb82bf14220a8b8fdd16aa2dd4dc767aebbf7af` |
| Archived code basis | `62fa211cb8961cdf83495f58c9f00aaf893b8b3b` |

| Canonical setting | Verified historical value |
|---|---|
| Architecture lineage | `CAF_joint_top2`, Whisper-medium, cross-attention CAF |
| Mixture / classifier | Final 6 encoder and decoder layers; hidden 128; dropout .1; **3 output classes** |
| Ordinary LoRA | Rank 16, alpha 32, dropout .05; last 10 encoder and decoder layers |
| Optimizer / schedule | AdamW; LR `1e-4`, wd `.01`; StepLR step 2, gamma .1 |
| Batch / duration | Batch 2; max 10 epochs, minimum 5, patience 3 |
| Loss / sampling | Inverse-frequency weighted CE; shuffled segments; no legacy balance filter |
| Source training cohorts | Delaware Cookie Theft + ADReSSo |
| Subsequent stages | Stage 1 Ivanova; Stage 2 Chou |
| Source checkpoint selection | Pooled English participant validation macro-F1 |

The initial joint three-class CAF architecture and final CL source recipe are not identical development decisions: source diagnostics changed loss, sampling, task filtering and checkpoint criterion. The archived audit verifies limited recipe comparisons, not a new exhaustive architecture search, and does not establish that all recipe-level choices were test-blind. `CAF_joint_top2` is a lineage name, not evidence of joint TAUKADIAL English/Mandarin training. The completed cross-chat clarification below resolves the concrete architecture lineage while documenting that “Stage 1 joint best” was not a verified artifact name.

**Historical `All` means LoRA + layer mixture/pooling/fusion + classifier, with the original Whisper weights frozen.** It does not mean this repository's current `updates.policy=full`, which trains the original Whisper weights too. Reusing the old LR under full Whisper updating is therefore a different adaptation. The choice between a common LoRA main comparison and full updating must be explicit in the new protocol.

**Proposed common architecture for this project:** public Whisper-medium initialization, CAF, final **6/6 mixture layers**, hidden **128**, dropout **.1**, **2-class NC/MCI head**, one prompt convention and one masking/aggregation contract. Keep architecture fixed across English-only, Mandarin-only, joint and both sequential orders. Transfer the Chou/Delaware optimization settings as named priors; replacing Chou's mixture 10 with the common mixture 6 is an explicit adaptation, not exact paper reproduction. Do not import old clinical checkpoints because the cohorts overlap TAUKADIAL. Model/scoping changes require a new protocol identity rather than silently changing existing plans.

## Previously selected ER, DER++ and Smart Replay parameters

Verified archived snapshot (not a live status check): `outputs/vast_e2_recovery_new_method_20261129/package/evidence/jobs_snapshot.json` under the local evidence root. Snapshot `updated` = `2026-11-23T08:44:41Z`; SHA-256 `b436c0e9f16dd9cb003f3eb46eaabd9adadb91dcff546f2ea7d680194dc9d541`. Values below come from exact `studies` winners and matching `jobs[*].study`, `trial`, and `params` fields.

| Archived study / selected trial | Exact parameters | Seed-31 selected-job source commit |
|---|---|---|
| `er_all` / 7 | LR `1.5741609181448735e-5`; replay CE `0.7525521892463037` | `7a086c932bcb44f0696c6642d851b3047689f98e` |
| `boundary_der_all` / 5 | LR `2.952616558586143e-5`; replay CE `0.762724222601884`; logit squared-L2 `0.3363768999924411` | `011463df4f6fffc2ab4a37897e0af327762d5683` |
| `smart_all` / 7 | LR `2.6863647449202128e-5`; gamma `0.9467685862873171`; delta-rho `1.1179984898909545` | `24310cc23dfa7fe79a615212a7a4bb91544b65af` |

These historical winners used **seed-31 validation shortlisting followed by mean Stage-2 TEST selection across seeds 31/42/200**. ER's validation-rule winner was trial 4, Smart's was trial 6; DER's validation-rule and chosen winner both happened to be trial 5. Coincidence does not make the selection procedure test-blind. They may be explicitly disclosed inherited starting values, not evidence of optimal TAUKADIAL hyperparameters or independent untouched-test selection. New task selection must use this project's validation data.

There are substantive transfer differences:

- Historical ER/DER used stage-boundary cumulative **participant** memory, 3:1 current/replay allocation, and selected-checkpoint targets. This project currently uses window reservoirs, trajectory logits and a different exposure rule. Historical effective coefficients are not automatically equivalent.
- Historical DER's logit squared error sums over classes then averages samples. This repository's `training/loop.py` uses `alpha * F.mse_loss(...)`, averaged over samples **and classes**. To preserve the coefficient of the same logit-error term with `C` outputs, use `alpha = C * old_logit_l2_weight`. For this new binary head, that is `alpha = 2 * 0.3363768999924411 = 0.6727537999848822`; `beta = 0.762724222601884` would carry the old replay-CE coefficient only after verifying CE weighting/reduction. This is an algebraic conversion, not proof that the old three-class experiment and new binary experiment are equivalent. The current ER loop also uses a unit replay-CE weight; inheriting ER's `0.7525521892463037` requires explicit implementation, not an unused configuration field.
- Historical **Smart Replay is an adaptive current/replay allocation controller**. The existing `smart_er` in this repository is a balanced, representative/diverse **within-buffer retrieval heuristic** (`methods/memory.py::smart_sample`). Its fixed candidate-pool rule has no gamma/delta-rho controller. Do not copy the historical Smart parameters into it, label it as the published method, or use its old score as this heuristic's result. Choose and document the intended mechanism before a production run.
- No verified historical MbPA++ selected configuration was located in the inspected records; do not invent one.

### Smart Replay source and controller contract

The archived port cites **Chen, Yu, and King, “Smart Replay: Adaptive Scheduling of Memory Rehearsal for Computational Resource-Aware Incremental Learning,” CVPR 2026**, [primary paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Smart_Replay_Adaptive_Scheduling_of_Memory_Rehearsal_for_Computational_Resource-Aware_CVPR_2026_paper.pdf), especially Algorithm 1 and Eqs. 17–20. Its source header says no official code was located in the October audit; the local implementation is a declared paper-based adaptation, not author code.

Local port reference: `outputs/p3_implementation_handoff_20261115/package/source_reference/ad543bbeca42/continual/smart_replay_source.py` under the evidence root, with `smart_replay_trainer.py`, `smart_replay_main.py`, and both Smart tests. Later selected-job commit `24310cc23dfa7fe79a615212a7a4bb91544b65af` is recorded above; these older local source bytes are a mechanism reference, not a fresh audit of that later deployed commit.

Source SHA-256: `6223d86bb6d1e319c97f69fc1f8fd68bcf5a705cac0d5a3dbede45783a67091e`; trainer SHA-256: `910a52b4da8a4a006b19fb2a8be4185a49d175117d94e50548b2719bf3aa67cd`; entry SHA-256: `e8a75e4dc37bcff427df4307940b71c40f24099136ca7a3b72c57cff024616b8`.

| Controller quantity | Historical contract |
|---|---|
| Searched fields / selected values | Initial LR `2.6863647449202128e-5`, gamma `0.9467685862873171`, delta-rho `1.1179984898909545` |
| Fixed interval / initial replay fraction | `z=50` updates / `tau=0.2` |
| Fixed logical batch / source step anchor | `b=4` total current+memory segments / `eta_src=0.01` |
| Controller step | `kappa = 0.01 * gamma * (current_lr / initial_lr)`; declared AdamW conversion |
| Time weighting | `exp(delta_rho * (r-R) / R)`; delta-rho controls scheduling, not memory capacity |
| Signals | Separate current/memory mean-CE gradient norms and cosine on the final classification layer |
| Allocation | Clipped replay fraction in [0,1]; seeded stochastic rounding of fraction × 4; remainder current |
| Training loss | One **unweighted joint mean CE**; no extra replay-CE coefficient and no DER term |
| Exposure | Historical updates/epoch derive from a reference current loader of batch 3; each update processes 4 total segments |

The sampler retains its shuffled current stream, prevents duplicate current indices within an update, and logs controller skips/realized sample counts. Scheduler interval statistics, stream state, optimizer and RNG must survive resume. Copying only gamma and delta-rho would not reproduce this mechanism. An adapted main baseline should port this controller with an explicit memory/exposure contract; it must replace or be clearly separated from the current retrieval heuristic. This does not require preserving the old participant roster or old test-selection policy.

## Seeds and status

The requested cross-chat check completed on 2026-11-30. `整理项目文献综述` confirmed that **31 / 42 / 200** was its predesignated HPO confirmation panel, not a new ranking of the best seeds. The new Vast v2 plan deliberately reuses that complete panel across every method, direction and scope. Staged-v1 used 42/43/44 and remains a separate protocol. Do not retain only favorable seeds, swap low-performing ones, or describe historically used seeds as unseen.

The historical canonical nine-seed set is 31, 1, 42, 248, 200, 123, 7, 314, 999. The older joint script's three-seed starting panel was 42/88/248. These facts do not establish that the presentation's selected five-seed panels were prespecified; the other chat explicitly identified prior best-five presentation panels as result-selected.

## Completed cross-chat clarification and new user decision

The other chat confirmed the tables above from code and records. Its source is Stage 0 English, Stage 1 Ivanova, Stage 2 Chou; there is no verified artifact literally named a bilingual TAUKADIAL “Stage 1 joint best.” We use the explicitly identified **CAF_joint_top2 architecture lineage**, not an old joint checkpoint. The original joint script uses unweighted focal loss, whereas canonical CL Stage 0 uses weighted CE; do not conflate them. The original script's last file-changing commit is `ca1d8a0eb4940423352c054c3ad767e68b1aa4df`, not proof of every old run's execution commit.

The current WhisperCARE v4 supplementary manuscript's **Table S7** specifies Whisper-DRF with LoRA, including the Chou r32/alpha64/top6 focal recipe. Table S6 concerns a different architecture. Matching recipe fields do not establish the complete final manuscript→predictions→resolved-config→execution-commit chain. The October direct top-layer FT artifacts remain useful documented priors, not evidence of all-Whisper fine-tuning.

After this distinction was presented, the user explicitly selected **“A 維持完整 fine-tuning，舊參數只作參考，B 再比較 LoRA.”** The v2 plan therefore freezes full-FT in A and places LoRA in B. It uses one common binary mixture-6 CAF architecture and CE objective; inherited cohort LR/WD/schedules and method coefficients are references, not claims to reproduce the exact source-paper optima. The user subsequently removed the proposed joint LR calibration and requested direct reuse of the English-base parameters. Revision2 fixes joint LR1e-4, AdamW WD.01, batch2, StepLR2/.1, max10/min5/patience3 for all three seeds. The historical base used LoRA and weighted CE; the new full-FT/common-CE setting is explicitly a transfer, not exact reproduction. No new test results or seed rankings inform this choice.

The completed check found no verified MbPA++ winner in the other campaign. The new MbPA++ baseline must use a declared paper-based speech adaptation. None of this documentation certifies completed new experiments.

## December 1 diagnostic baseline rerun

The user subsequently requested the paper's single-cohort LoRA recipes and the canonical English-base LoRA recipe for joint training. These are a separate [paper-recipe baseline campaign](speech_paper_lora_baselines.md), with unchanged TAUKADIAL v4 inputs and official labels. The earlier r4 campaign's tests were explicitly opened at the user's request; its ledger and test-access gate stay intact. The new campaign records prior test exposure and does not claim an untouched replication test. Scope switching now means selecting existing adapters to train, with all other parameters frozen; it does not mean inserting new adapters at a different location.
