# Controlled replay and staged speech experiments

> **Staged-v1 implementation reference.** For the next Vast.ai campaign, use [the v2 plan](speech_vast_experiment_plan.md) and [Claude handoff](claude_vast_speech.md). V2 requires the listed engineering changes before execution; the old commands and seed panel below are not its schedule.

The current plan is `configs/campaigns/speech_staged.json`, generated through `python -m ccspeech.training.staged`. It replaces the default 162-configuration menu with validation-driven stages. Old plans remain immutable and available as legacy experiments; do not mix their unmatched replay exposure with the new comparison.

## Question, data and common model

Can MCIVoice adapt from one cognitive-speech cohort to another while retaining its earlier performance, and how do replay selection, historical-logit constraints and updated modules affect that trade-off?

Use the same **MCIVoice CAF audio + matched-transcript model**, public pretrained Whisper-medium initialization, participant-disjoint speech_v3 splits, epochs, learning rate, and three seeds (42/43/44) throughout. Every sequential comparison includes English → Mandarin and Mandarin → English. Do not initialize from a clinical Chou/Delaware checkpoint. See [MCIVoice architecture](mcivoice_architecture.md).

| Mandatory baseline | Training | Primary evaluation |
|---|---|---|
| Joint | English + Mandarin training splits mixed from the start | Separate scores for both languages |
| English-only | English training split | English held-out participants |
| Mandarin-only | Mandarin training split | Mandarin held-out participants |

Each single-language model is initialized independently and selects its checkpoint using its own-language validation split. Additional cross-language evaluations are reported separately. All three baselines have three seeds: nine trained models, scheduled in six jobs because a `separate` job trains both independent models. Joint training never includes validation or test participants.

Data remains 692 training windows (English 321, Mandarin 371), 196 validation windows and 303 test windows. The eligible subset has 482 recordings from 167 participants; unresolved recordings remain quarantined. Windows are at most 30 seconds with 27-second stride. The automatically extracted participant candidates, matched ASR text, empty-text flag and official test holdout are unchanged. See [data protocol](speech_preprocessing_v3.md).

## Fixed buffer and replay contract

**Capacity is fixed; membership evolves.** At the default 10% setting, `B = ceil(.10 × first-language training windows)`: 33 entries for English → Mandarin and 38 for Mandarin → English. An entry is one audio window with its matched transcript, label, historical logits and fixed retrieval key. It is not a participant and does not mean 10% of every minibatch.

| Factor | Common rule for ER, DER++, smart ER |
|---|---|
| Current-data exposure | Same participant split, window order, batch size 2, five source and five target epochs |
| Memory capacity | Same B within each direction/seed; fixed through adaptation |
| Admission | Uniform reservoir; admit each unique training window once, on its first-epoch encounter |
| Admission timing | Replay from the pre-existing buffer; optimize; then admit current examples |
| Buffer RNG | Independent of replay/query-local RNG, paired across methods |
| Replay timing | Every current target minibatch, across all five epochs |
| Replay exposure | Four stored-example presentations per current update |
| Allowed selection data | Current training minibatch and entries/labels/keys already in the legal buffer |
| Validation/test | Never admitted to memory; query diagnosis never enters prediction or local adaptation |

Source and target windows both participate in the reservoir. New target windows can replace old-source windows, so capacity 33 does not guarantee 33 English windows survive. Paired seed/order/capacity produces the same buffer membership trajectory across methods even though their predictions and gradients differ. Dataset files remain private for reproducibility; B constrains logical episodic memory and historical training access, not total process RAM or disk storage.

Current language data can be revisited for five epochs; reservoir admission counts each distinct example only once. This is two-stage, multi-epoch DIL, not a single-pass reproduction. DER++ stores the logits observed before each example's first update, including during source epoch one. They are trajectory logits, not refreshed predictions from the finally selected source checkpoint.

### Matched main comparison

| Method | Replay per current update | What changes |
|---|---|---|
| Sequential fine-tuning | None | No-replay control |
| ER | 4 randomly selected buffer entries, label CE | Random retrieval baseline |
| DER++ | Independent draw of 2 for logit MSE + independent draw of 2 for label CE | Historical-prediction loss, alpha=beta=.5 |
| Smart ER | 4 entries selected within the same buffer, label CE | Retrieval selection rule only |

ER/smart use microbatches of two with sample-count-weighted loss, accumulated into one optimizer update. DER++ retains its two independently sampled loss terms. Four presentations do not imply four distinct examples for DER++ because the two draws can overlap. Report actual presentations, participant coverage, memory domain composition, trainable parameters, time and GPU memory. Matching presentations is **not a claim of identical FLOPs, unique examples, supervision or wall time**.

The previous settings used ER replay 2 versus DER++ 2+2, and sparse replay only at first-epoch unique-admission thresholds. Those settings cannot isolate replay mechanism under matched exposure. They remain documented legacy behavior and are not used by this staged main comparison.

## What smart replay may inspect

The implementation is a **project-specific balanced representative retrieval heuristic**, not MIR or GSS reproduction. It leaves reservoir admission unchanged. From at most 32 existing buffer candidates, it balances available classes, prefers different participants, chooses a class representative near the normalized-key centroid, then uses farthest-first selection for additional same-class slots. With four replay entries, more than one example per class can be chosen. No extra model forward/backward pass or discarded-history scan is used.

For example, with 321 first-language training windows and B=33, smart selection sees a candidate subset of those currently retained entries and selects four for the next update. It may use their stored training labels and keys. It may not reopen all 321 historical examples after the domain transition to choose a new best 33, or keep a hidden index of discarded history. A future smart-admission study could change incoming-example replacement under the same capacity, but that would be a separate factor and must not be described as retrieval-only.

The original algorithms answer different questions:

- **DER/DER++ [1]:** reservoir admission with random retrieval; DER++ uses independent label and logit replay draws.
- **MIR [2]:** reservoir admission; sample candidates from existing memory, score loss increase after a virtual current-batch update, then replay the most interfered candidates. It does not scan all discarded history. Our heuristic has the same bounded-buffer location but a different scoring rule.
- **GSS [3]:** gradient-based selection changes buffer population/replacement. It is not simply another nearest-neighbor retrieval rule.
- **MbPA++ [4]:** main experiments store all training examples; its reduced-memory experiment uses random write probability .1 or .5. That expected fraction grows with the stream and differs from our fixed source-normalized reservoir. Original sparse training and query-local adaptation are separate mechanisms.

## Efficient staged search

All decisions below use validation only. Do not open test reports until the method/scope pair, capacity comparisons and local-adaptation settings are frozen.

| Stage | Work | New configurations |
|---|---|---:|
| A: core | Baselines; sequential/ER/DER++/smart ER, full updating, 10% buffer | 30 |
| B: scopes | Best replay method from A × added-modules-only, encoder LoRA + added modules, decoder LoRA + added modules, both-branch LoRA + added modules | 24 |
| C: confirmation | Other two replay methods at B's selected scope; reuse A if full updating wins | 0–12 |
| D: capacities | Best observed method–scope pair × 5%, 15%, 20%; reuse its 10% results | 18 |
| P4: local extension | Direct / nearest-local / random-local inference on the same selected 10% checkpoints and buffers | No new global training |

Primary target: finish A, including complete three-seed/both-order method groups. B then addresses parameter insertion sites requested by the instructor. C checks a method/scope interaction before fixing the pair. The main global-training menu is **72–84 configurations**, compared with the former 162. It is still subject to measured GPU cost; no two-day completion is promised.

P4 is an independent, cost-gated branch after pair selection, not a prerequisite that blocks D. Prioritize completing A–C and coherent three-seed comparisons. Pilot P4 before admitting full local inference; skip its full evaluation if the remaining budget is insufficient and report it as unrun. Keep final evaluation/reporting time reserved across all stage queues.

Early/late insertion, encoder-LoRA-only with frozen added modules, decoder-cross-attention-only LoRA, and update-frequency extensions remain available in the earlier exhaustive campaign. They are optional follow-up analyses after the current staged deliverable, not prerequisites for selecting a capacity sweep.

### How selection is fixed

The preregistered score is **mean participant validation accuracy over 2 orders × 3 seeds × 2 evaluated languages**, twelve equally weighted cells. Retention, target performance, macro-F1, balanced accuracy and AUROC remain reported outcomes; do not switch the ranking metric after viewing results.

A's winner is selected only among ER, DER++ and smart ER; the no-replay and joint baselines are controls, not candidates for a replay-capacity sweep. B compares that replay method's four new scopes with its existing full-update result. C evaluates competing replay methods at the chosen scope. The final selection ranks the actually tested method–scope combinations together. Claim **best observed validation combination under staged search**, not a global optimum over untested combinations.

The selector requires all expected completed, non-smoke runs, exact scientific configuration/data identities, complete seeds/orders and finite participant metrics. It records each validation cell, result/config hashes, input plan hashes, the fixed tie rule and the selected full update configuration in an immutable selection artifact. It refuses incomplete groups, altered evidence, and input runs that already have test reports. One pair is fixed across directions and seeds. Do not hand-edit a winner or use test accuracy to choose it.

Capacity changes preserve the selected method, scope, epochs, replay timing and four-presentation budget. The source-normalized capacities are:

| Fraction | English first: 321 | Mandarin first: 371 |
|---|---:|---:|
| 5% | 17 | 19 |
| 10% | 33 | 38 |
| 15% | 49 | 56 |
| 20% | 65 | 75 |

These percentage values are our project design, not original DER/MIR hyperparameters. Both percentage and integer B must be reported. Source training is shared across compatible method/scope runs; different capacities currently keep separate trajectory-logit caches for correctness. Do not substitute final-source logits to save computation.

## P4: controlled query-local extension

Use the selected pair's existing 10% source and target checkpoints. Evaluate each checkpoint with exactly the same training memory under three conditions: direct inference, nearest-neighbor local updates, and random-neighbor local updates. No new global training or variant-specific checkpoint selection occurs. Restore global parameters after every query; query diagnoses are reserved exclusively for scoring.

This is **MbPA-inspired query-local adaptation on a common replay-trained model**, not original MbPA++ reproduction. It isolates the additional prediction-stage mechanism and avoids the previous confound of different global replay schedules/checkpoint selection. Default local settings remain up to 32 neighbors, 30 Adam steps and microbatch two. Local inference is evaluated separately from global-model forgetting.

`ccspeech.evaluation.local_extension` writes separate immutable outputs with checkpoint/config/data hashes and direct/nearest/random costs. A validation-only participant-limited pilot cannot become a research result or authorize test evaluation. Test extension evaluation requires the matching full validation extension settings and a completed, matching parent final-test report. Run P4 on all three seeds and both directions if it is included in the research comparison.

## Evaluation and execution

Use five source and five target epochs, AdamW lr 3e-5, current batch two, validation batch four, up to 448 decoder tokens and float32 until a separately versioned GPU-calibrated plan declares otherwise. LoRA comparisons use rank 8 / alpha 16 / dropout .05. All added pooling/fusion/head modules count as `classifier_only`; `encoder_interval` refers to the whole Whisper backbone, including its decoder.

Average windows within recordings, then recordings equally within participants. Report per-seed scores and mean±SD, participant bootstrap intervals on final tests, old-domain before/after change, target gain against its matched single-language model, and actual costs. Do not call target-minus-single-language gain standardized FWT or claim long multi-stage deployment evidence from two cohort transitions.

Follow [the Claude RunPod handoff](claude_runpod_speech.md). Plans, measurements and selection evidence are separate, immutable artifacts. Use measured pilots and whole-group admission, preserve the original overall deadline across stage queues, and stop between runs when estimates no longer fit. Full Whisper checkpoint/optimizer storage can dominate disk; data size does not predict training cost. No clinical data, predictions, checkpoints or selection artifacts belong in Git.

## References

[1] P. Buzzega, M. Boschini, A. Porrello, D. Abati, and S. Calderara. “Dark Experience for General Continual Learning: a Strong, Simple Baseline.” *NeurIPS*, 2020, Algorithm 2. [Paper](https://papers.nips.cc/paper_files/paper/2020/file/b704ea2c39778f07c617f6b7ce480e9e-Paper.pdf).

[2] R. Aljundi, L. Caccia, E. Belilovsky, M. Caccia, M. Lin, L. Charlin, and T. Tuytelaars. “Online Continual Learning with Maximally Interfered Retrieval.” *NeurIPS*, 2019, Section 3.1 and Algorithm 1. [Paper](https://proceedings.neurips.cc/paper/2019/file/15825aee15eb335cc13f9b559f166ee8-Paper.pdf).

[3] R. Aljundi, M. Lin, B. Goujaud, and Y. Bengio. “Gradient based sample selection for online continual learning.” *NeurIPS*, 2019, Section 3.4. [Paper](https://proceedings.neurips.cc/paper/2019/file/e562cd9c0768d5464b64cf61da7fc6bb-Paper.pdf).

[4] C. de Masson d'Autume, S. Ruder, L. Kong, and D. Yogatama. “Episodic Memory in Lifelong Language Learning.” *NeurIPS*, 2019, Sections 2.3, 3, 4.3, 4.5. [Paper](https://proceedings.neurips.cc/paper_files/paper/2019/file/f8d2e80c1458ea2501f98a2cafadb397-Paper.pdf).
