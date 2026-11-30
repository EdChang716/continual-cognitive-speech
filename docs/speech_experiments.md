# Speech experiment plan

This is the current execution plan for the course project. Complete the speech comparisons before starting Amazon/Yelp. The configuration is `configs/campaigns/speech_mcivoice_priority.json`; the planner produces immutable, explicit JSON files. No training begins during planning.

## Scientific question and controls

Can a classifier trained on one cognitive-speech cohort adapt to the other cohort while retaining its earlier performance? Compare English → Mandarin and Mandarin → English, with independent English-only, Mandarin-only and joint-training references. All full configurations use seeds **42, 43, 44**. Each independent-language model is evaluated on both languages; its checkpoint is selected using only its own-language validation data. Report this matrix as well as the sequential before/after matrix.

The three mandatory baseline models are:

| Baseline | Training data | Primary evaluation |
|---|---|---|
| Joint learning | English + Mandarin training splits, mixed from the start | English and Mandarin scores reported separately |
| English-only | English training split only | English held-out participants |
| Mandarin-only | Mandarin training split only | Mandarin held-out participants |

Joint learning combines training data only; validation and test participants never enter training. Each single-language model starts independently from the same pretrained initialization, selects its checkpoint on its own-language validation split, and receives its own final test scores. Cross-language evaluation of these models is an additional transfer analysis. All three baselines use the same participant splits, backbone and metrics as the continual-learning comparisons, with three seeds each: **9 baseline model fits**, scheduled as 6 jobs because each `separate` job trains both single-language models. Report all three baselines as distinct rows, even though the two single-language fits share a job.

The main architecture is **MCIVoice CAF: Whisper-medium encoder + transcript-conditioned decoder + learned pooling/fusion + a two-class head**, predicting normal cognition versus MCI. Every baseline and CL method receives the same audio windows and matched ASR transcripts. The initial source stage updates the full backbone and added modules. Module ablations branch from the same compatible trained source checkpoint and change the parameters updated during adaptation. See [architecture, provenance and masking corrections](mcivoice_architecture.md). The earlier audio-only campaign remains available as `configs/campaigns/speech_priority.json`, with separate run identities and timings.

The frozen v3 data has 692 training windows (English 321, Mandarin 371), 196 validation windows and 303 test windows. Splits remain participant-disjoint. All audio comes from TAUKADIAL; participant extraction is automatic and carries quality flags. Default model inputs contain 482 recordings/167 people; 25 unresolved English recordings remain quarantined. Use 30 second maximum windows, 27 second stride (10% overlap), and retain short tails at actual length. One validation tail has empty ASR text; no human text is substituted. See [data protocol](speech_preprocessing_v3.md).

## Priority and exact experiment count

| Priority | Comparison | Orders and seeds | Full run configurations | Cumulative |
|---|---|---|---:|---:|
| P0 | English-only and Mandarin-only (`separate`), joint training | 3 seeds; references run once per seed | 6 | 6 |
| P1 | Sequential fine-tuning, ER, DER++ at 10% memory | 2 orders × 3 seeds × 3 methods | 18 | 24 |
| P2 | DER++ encoder/decoder/fusion and LoRA placement ablations at 10% | 2 orders × 3 seeds × 8 variants | 48 | 72 |
| P3 | Balanced representative replay (`smart_er`) at 10% | 2 orders × 3 seeds | 6 | 78 |
| P4 | Sparse replay only, nearest MbPA++, random-neighbor MbPA++ | 2 orders × 3 seeds × 3 methods | 18 | 96 |
| P5 | Additional 5%,15%,20% memory for ER, DER++, smart ER | 2 orders × 3 seeds × 3 methods × 3 budgets | 54 | 150 |
| P6 | Optional different-frequency updates with DER++ | 2 orders × 3 seeds × 2 additional schedules | 12 | 162 |

`separate` is one job that trains two independent models, so P0 contains 9 model-training stages across 6 jobs. Each sequential experiment can additionally require a source warmup. Cached sources are shared across compatible methods/module variants at the same budget; changing the capacity currently creates another source cache. **162 is the prepared multimodal menu, not a promise or an instruction to launch all 162 within 48 hours.** P0/P1 remains 24 configurations; P2 now has additional encoder-versus-decoder insertion sites.

P0–P1 is the first delivery target. Finish P2 to address the instructor's requested parameter-placement analysis. Finish every three-seed comparison in both orders before moving to the next lower-priority comparison. P4 requires its own measured local-adaptation pilot. The queue cannot skip an unaffordable P4 group to silently run P5; a revised order would require an explicitly recorded new plan.

## Methods and ablations

| Method | Definition in this repository |
|---|---|
| Sequential | Adapt on the current cohort without replay; discard adaptation memory. |
| ER | Current-data cross entropy plus cross entropy on uniformly sampled reservoir entries. |
| DER++ | Current-data loss plus historical-logit consistency and a separately sampled labeled replay loss [1]. |
| Smart ER | Same ER loss, capacity and replay presentations; replace random selection with the balanced representative rule below. |
| Sparse replay | Periodic labeled replay, without query-local updates. |
| MbPA++ adaptation | Sparse replay plus nearest-memory retrieval and temporary per-query updates; restore the global model after every query [2]. |
| Random-neighbor control | Same sparse training and local-update settings as MbPA++, but random rather than nearest neighbors. |

P2 uses DER++ as the representative CL method. Full updating is already in P1. The eight additional conditions are: added fusion/pooling/head only; encoder LoRA only with added modules frozen; encoder LoRA + added modules; decoder LoRA + added modules; both-branch LoRA + added modules; decoder audio-cross-attention LoRA + added modules; both-branch LoRA in the first 6 layers + added modules; and both-branch LoRA in the last 6 layers + added modules. The other LoRA conditions use all layers. Hold rank 8, alpha 16 and dropout .05 fixed, and report actual trainable parameter counts. These are shared adapter insertion/update ablations, not separate language-specific adapters or a language router. The additional decoder cross-attention condition concerns Whisper's internal token-to-audio attention, not the pooled CAF fusion attention.

P6 compares head/backbone step intervals 1/4 and 4/4 against the existing 1/1 both-branch LoRA + added-module condition. In configuration and optimizer fields, `encoder_interval` now controls the entire Whisper backbone, including its decoder; `head_interval` controls all added mixing/pooling/fusion/classification parameters. This is an update-frequency mechanism study, not a reproduction of Titans, HOPE or the full Nested Learning framework.

Smart ER first builds a class-stratified random candidate pool of at most 32 stored entries. It prioritizes the least represented class in the replay batch and prefers a participant not already selected within that class. The first example is nearest to its class centroid in normalized fixed-encoder key space; additional same-class examples use farthest-first selection. With replay batch 2 and two classes, it normally selects one representative per class, so the farthest-first step often does not activate. Small buffers can repeatedly favor prototypes. It uses no additional model forward/backward pass. This is a project heuristic inspired by the broader replay-selection question; it is **not MIR [5] or gradient-based GSS [6]**, and no superiority is assumed.

## What the replay percentages mean

The literature distinguishes **memory capacity**, **replay batch size**, and **replay frequency**. DER uses a bounded reservoir across the observed stream [1]. CLEAR varies replay proportions separately from buffer capacity [3]. ICLR 2025's *Spurious Forgetting* explicitly studies retaining 20% or 50% of old data while using an equal new/old minibatch split (Appendix H) [4]. MbPA++ describes a sparse 1% replay rate using 100 retrieved examples per 10,000 incoming examples, which is a different quantity from storage [2].

We use a **memory-capacity sweep**, with the exact budget:

`B = ceil(fraction × number_of_first_language_training_windows)`

| Capacity fraction | English → Mandarin (source 321) | Mandarin → English (source 371) |
|---|---:|---:|
| 5% | 17 | 19 |
| 10% | 33 | 38 |
| 15% | 49 | 56 |
| 20% | 65 | 75 |

The 5/10/15/20% grid and first-cohort normalization are this project's adaptation, not values claimed to be copied from DER or the ICLR paper. Report **both percentage and actual integer capacity**. Relative budgets match across orders; absolute capacities differ because cohort sizes differ. A stored unit is one audio window, not one person, and memory participant coverage is reported separately.

After source learning, capacity remains fixed while reservoir sampling continues admitting new-domain training windows once per unique example. Therefore the buffer can contain both domains; the percentage is not a guarantee that B old-domain windows remain throughout adaptation. This follows bounded stream memory [1], rather than a frozen old-only subset as in [4]. Keep this distinction explicit in reports.

For ER/smart ER, each current batch has 2 windows and the replay batch has up to 2. DER++ has two separate replay draws, up to 2 for logits and up to 2 for labels, with coefficients alpha=beta=0.5. These are not equal replay-compute budgets across algorithms. The ratio sweep holds each method's replay batch and epochs fixed and changes storage only. Results include actual replay/current presentations, final memory domain composition and participant coverage. With such small current batches, a 5% minibatch share would require a different probabilistic/frequency schedule; that is not the experiment implemented here.

## Common settings and reporting

Use 5 source epochs and 5 target epochs, AdamW lr 3 e-5, current batch 2, validation batch 4 and float32 unless an explicitly versioned campaign is created after GPU calibration. All comparisons in a campaign retain the same precision and input exposure. Core methods use full updating; LoRA is the deliberate P2 factor. Checkpoints are saved every 50 training batches. This is multi-epoch two-stage DIL, not a single-pass reproduction of the original papers.

Sparse replay occurs every 100 unique new windows, drawing up to 100 entries but capped by actual capacity; each sparse batch is processed in microbatches of 2. MbPA uses up to 32 neighbors, 30 local Adam steps and microbatch 2. These settings are expensive and are preserved in its timing pilot rather than silently replaced with cheap settings. For 196 validation windows alone, 32 × 30 would involve 188,160 neighbor presentations per validation pass, before repeated validation and source/final evaluations. Actual neighbor counts depend on the buffer.

Report participant-level accuracy, macro-F1, balanced accuracy and AUROC; average windows within recordings and then recordings within participants. Show each seed and mean±SD, plus participant bootstrap intervals for final tests. Do not treat overlapping windows as independent people.

Retention is the earlier cohort's score after adaptation minus its score before adaptation; forgetting has the opposite sign in this two-stage setting. `evaluation.transfer` additionally reports target score minus a matched target-only model, and the target score before adaptation. The gain is named **target_transfer_gain**, not standardized FWT: independent models select on their own validation domain, whereas CL targets select on mean validation accuracy across domains. This difference is disclosed. Missing baselines and incomplete three-seed groups remain explicitly marked.

Use validation to fix settings and the list of complete comparisons to report. Only then invoke `final-test` explicitly on the frozen list, including matched reference models. Quarantined recordings never enter replay or evaluation by default. Test diagnoses do not enter model adaptation, retrieval, memory-budget resolution or hyperparameter selection.

## Execution and the 48 hour budget

Follow [the Claude/RunPod handoff](claude_runpod_speech.md). First calibrate the intended GPU, then admit groups with measured estimates and a safety margin. The queue's deadline persists across restart, includes a reserved final-evaluation/reporting period, and stops between jobs; it does not interrupt a running job and cannot guarantee an estimate will hold. Unmeasured or failed groups stop progression. Do not invent timing values to bypass this gate.

Small data does not imply cheap local adaptation or small checkpoint storage. Full encoder/decoder checkpoints, Adam states and source caches can dominate disk. The 20 GiB free-space guard is only a minimum admission check, not a storage estimate. Inspect measured checkpoint sizes, leave room for atomic saves and persistent backups, and reduce the number of scheduled groups if necessary. Preserve source and target `best.pt`, predictions, logs and configs; do not silently delete checkpoints to keep launching jobs.

## References

[1] P. Buzzega, M. Boschini, A. Porrello, D. Abati, and S. Calderara. “Dark Experience for General Continual Learning: a Strong, Simple Baseline.” *NeurIPS*, 2020. [Paper](https://papers.nips.cc/paper_files/paper/2020/file/b704ea2c39778f07c617f6b7ce480e9e-Paper.pdf).

[2] C. de Masson d'Autume, S. Ruder, L. Kong, and D. Yogatama. “Episodic Memory in Lifelong Language Learning.” *NeurIPS*, 2019. [Paper](https://proceedings.neurips.cc/paper_files/paper/2019/file/f8d2e80c1458ea2501f98a2cafadb397-Paper.pdf).

[3] D. Rolnick, A. Ahuja, J. Schwarz, T. Lillicrap, and G. Wayne. “Experience Replay for Continual Learning.” *NeurIPS*, 2019. [Paper](https://proceedings.neurips.cc/paper_files/paper/2019/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf).

[4] J. Zheng, X. Cai, S. Qiu, and Q. Ma. “Spurious Forgetting in Continual Learning of Language Models.” *ICLR*, 2025, Appendix H. [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/a774503daed55eb53c634847ae071ec7-Paper-Conference.pdf).

[5] R. Aljundi et al. “Online Continual Learning with Maximally Interfered Retrieval.” *NeurIPS*, 2019. [Paper](https://proceedings.neurips.cc/paper/2019/file/15825aee15eb335cc13f9b559f166ee8-Paper.pdf).

[6] R. Aljundi, M. Lin, B. Goujaud, and Y. Bengio. “Gradient based sample selection for online continual learning.” *NeurIPS*, 2019. [Paper](https://proceedings.neurips.cc/paper/2019/file/e562cd9c0768d5464b64cf61da7fc6bb-Paper.pdf).
