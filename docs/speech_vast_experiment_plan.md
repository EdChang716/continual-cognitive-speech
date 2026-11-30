# Speech experiment plan for Vast.ai, v2

Prepared 2026-11-30; revision 4 (`speech_vast_v2_20261130_r4`) selects speech_v4 and recalculates counts/capacities after removing short terminal tails. Operational revision 3's one GPU and 200GB local working cache with verified Drive archives remain unchanged. Revision 2 removed joint LR calibration; the research recipes, seeds and trajectory counts remain unchanged. **This is the new planning contract, not an already implemented queue.** It supersedes the RunPod staged-v1 handoff for the next campaign. The existing engine is useful implementation infrastructure, but its source cache, selectors, Smart method and backup hooks must be updated before launching this plan. See [Claude implementation/execution handoff](claude_vast_speech.md), [parameter evidence](speech_parameter_provenance.md) and [backup protocol](vast_backup_protocol.md).

## Fixed decisions

- Speech only: TAUKADIAL NC/MCI, English ↔ Mandarin, audio plus matched transcript. English reference cohort is **Delaware**, Mandarin reference cohort is **Chou**. ADReSSo is not an input cohort here.
- Use speech_v4, verified against `configs/data/release_v4.json`: 30-second maximum, 27-second stride; drop a terminal window strictly under 15 seconds only after an earlier window from that recording. Preserve whole recordings under 15 seconds. Train 266 English + 309 Mandarin windows, validation 71 + 99, test 142 + 121 (263 total). Participant splits and quarantine decisions remain fixed; 102/26/39 participants remain in train/validation/test.
- V4 reuses v3 source audio and ASR without a rerun. The empty-text 6.132-second validation tail is removed. Historical v3 WER/CER scores do not measure v4's changed retained-window union. Preserve v3 inputs/results; every new runner config explicitly selects `processed/speech_v4` and the new hashes/counts. See [the v4 data contract](speech_preprocessing_v4.md).
- The user explicitly chose **full Whisper fine-tuning for A**, with LoRA comparisons in B. Historical CL `All` meant LoRA + added modules, so its learning rates are references, not validated full-FT optima.
- One architecture: pinned public Whisper-medium, MCIVoice CAF, final 6 encoder/decoder mixture layers, hidden 128, dropout .1, two output classes, the existing legacy-EOS prompt and corrected masks. This uses the verified CAF_joint_top2 structural lineage. Chou's original mixture-10 recipe is deliberately harmonized to mixture 6. Do not import any old clinical weights.
- **Seeds 31, 42, 200**, the prior CL project's predesignated three-seed confirmation panel. Reuse the panel for provenance, not because of its scores. Do not replace a low-scoring seed. This intentionally changes staged-v1's 42/43/44; do not mix their result sets. These seeds have historical exposure and are not claimed to be previously unseen.
- Mandatory orders in A and every retained B/D/C comparison: **English→Mandarin and Mandarin→English**. Each method/order configuration uses all three seeds. B can select different methods for the two orders.
- All new setting selection uses validation. Historical method parameters had TEST-assisted selection and are disclosed as inherited priors, not test-blind optima. Overlap with historical Chou/Delaware research prevents a claim that the research program has never inspected these populations.

## Training dependency graph

```mermaid
flowchart TD
    I[Authenticate; restore and verify speech_v4; implement v2; pilot costs] --> S[Six source fits: English and Mandarin × three seeds]
    S --> V[Freeze source weights and four memory states; verify Drive backup]
    I --> J[Three joint fits from public initialization]
    V --> A[A: five methods × both orders × three seeds]
    A --> B[B: winner per order × four extra update scopes × three seeds]
    B --> F[Freeze one observed method-scope pair per order]
    F --> D[D: 5, 15, 20 percent; reuse 10 percent]
    F -. optional .-> C[C: competitors at selected scope]
    J --> E[Freeze reporting manifest; final test and uncertainty]
    D --> E
    C -. if completed .-> E
    A --> U[Verified upload after each run and method group]
    B --> U
    D --> U
```

S and J are training jobs, not hyperparameter-search phases. On one GPU run them serially; parallelize CPU preparation and immutable uploads, not competing full-FT processes.

### Single-GPU working storage

Configure one GPU worker and a 200GB container disk. Keep the input release, pretrained weights, all six source best checkpoints and their four memory states, the active run's resume state, and small configuration/metric/receipt files locally. Archive each completed source/run immediately to the designated private Drive folder, verify its payload and dependencies, then allow only eligible, inactive local checkpoint copies to be evicted. Do not delete remote artifacts. Completed-but-archived ledger entries must restore on demand rather than restart training. Final evaluation restores the selected weights, matching memory/configuration and required source dependencies one run at a time.

Allow at most one pending immutable upload snapshot. Retain at least 40GiB free, or the larger measured atomic-save/snapshot/restore peak; block new work when backups or disk reserve cannot keep up. Frequent local resume saves do not require uploading a new full model/optimizer pair at every epoch. Measure and record the remote resume cadence and transfer budget before research starts; source/run completion uploads remain mandatory. Use content-hash references for unchanged artifacts. Implement the archive ledger, verified eviction and restoration tests specified in the [backup contract](vast_backup_protocol.md) before admitting research jobs. This operational revision neither changes model precision nor resets the single campaign deadline.

## S: six reusable sources, also the single-language baselines

For each seed, initialize English-only and Mandarin-only models independently from the same public backbone and identically seeded added modules. Train only the respective language's TRAIN data. Select each source checkpoint using that language's participant-validation macro-F1. Evaluate each frozen source on both validation languages: the own-language row is the single-language baseline; the other is the zero-shot cross-language reference.

There are exactly **six source training trajectories**. Every target method, update scope and capacity references its source language/seed's same immutable weight SHA256. Do not run a separate `reference-en`/`reference-zh` fit. Do not retrain a source because the target method, target order label, memory percentage or target LR differs.

The source cache identity includes source language/split, seed, model/pretrained revision, preprocessing, source optimizer/loss/schedule/selection and precision. It excludes target method/scope/optimizer and buffer capacity. Store resumable source `last.pt` separately from inference/branching `best.pt`. Reset the target optimizer/scheduler for each method; do not carry source Adam moments into one method but reset another.

### Prepare every source-memory budget during the same fit

| Source language | 5% | 10% | 15% | 20% |
|---|---:|---:|---:|---:|
| English, 266 TRAIN windows | 14 | 27 | 40 | 54 |
| Mandarin, 309 TRAIN windows | 16 | 31 | 47 | 62 |

Capacity is `ceil(fraction × source TRAIN windows)`, fixed during target adaptation. It is **not** the minibatch replay percentage. Bilingual ordering changes the denominator; report actual sizes and participant coverage.

During source epoch 1, obtain each incoming window's pre-update logits and fixed retrieval key once; feed its entry to four separately seeded uniform reservoirs. Reservoir admission must not consume training/dropout RNG. Save the four states independently of the common selected source weights. Only the chosen budget is loaded into an experimental branch; preparation storage across four experiments is not counted as one method's deployed memory. Different capacities need not be nested, but every method at a given seed/order/capacity must receive identical initial entries/logits/keys.

Continue the chosen uniform reservoir in the target stage, admitting each distinct TRAIN window once, after its current update. No validation/test entry is admitted. Repeated epochs do not readmit the same window. Historical DER targets are trajectory logits, not recomputed from the final source model. Caching all validation/test embeddings or labels in memory is prohibited.

## J: joint reference

Train three joint models from public initialization on the union of the two TRAIN splits. Use the same mixture-6, binary CAF architecture. Select on the equal-language mean of participant-validation macro-F1, not a pooled window score. Evaluate each language separately.

The historical CAF joint architecture was developed on four cohorts for three classes, with LoRA; it is not a ready-made binary TAUKADIAL joint checkpoint. The user requests direct reuse of the canonical English-base optimizer/schedule values below, with **no LR calibration or search**. Joint retains this campaign's full-FT, binary architecture and common CE objective. These are inherited hyperparameters, not a claim that the historical LoRA recipe was a full-FT optimum. Joint is a reference, not a guaranteed upper bound. No old clinical weights, balancing filters, or dataset membership are inherited.

## A: main method comparison at 10% memory

Run **five methods × two orders × three seeds = 30 target adaptation trajectories** from S. Finish both orders and all seeds of one method before calling that method complete; upload after each individual run too.

| Method | Required behavior | Additional analysis |
|---|---|---|
| Sequential fine-tuning | Current-domain supervision; no replay or retrieval memory during adaptation | Forgetting reference |
| ER | Uniform labeled replay from the bounded reservoir | Effective replay weight and presentations |
| DER++ | Independent historical-logit and label replay draws | Logit and label loss components |
| Smart Replay, speech adaptation | Paper-based adaptive current/replay allocation controller | Ratio trajectory, current/replay exposure, controller cost |
| MbPA++, speech adaptation | Sparse global replay plus nearest-neighbor temporary local adaptation | Same global checkpoint with direct and random-local inference |

**Smart is not staged-v1's `smart_er` retrieval heuristic.** Port the verified adaptive scheduler from the other project, with its citation and explicit exposure adaptations. Keep the old heuristic named separately and out of these five main rows. Use uniform sampling within the current reservoir; do not scan discarded history.

ER and DER++ retain the controlled four-replay-presentation comparison: ER 4 label entries; DER++ independent 2 logit + 2 label entries, replay microbatch 2, one combined optimizer transaction. Alpha/beta are specified below. This matches presentation counts, not FLOPs or label supervision. MbPA++'s sparse replay and Smart's dynamic allocation are native methodological differences: **do not claim equal replay exposure or compute across all five methods**. Report actual counts/time.

For efficiency and interpretability, all target methods consume the same ordered current-domain stream for the prescribed number of passes, with no early stopping; select the best checkpoint but finish the pass budget. For Smart, use logical batch 4, dynamically allocate replay, require at least one current sample per update, and stop only after the same current-example budget is consumed. This clips its replay fraction to at most 3/4 and is an explicit small-data/full-pass adaptation. Because the number of optimizer updates is now variable, define its time weight as `exp(delta_rho * (current_examples_consumed / prescribed_current_examples - 1))`; retain controller updates every 50 optimizer steps. Do not substitute an unknown future step count into the original fixed-R formula. Source and target current-example orders must be independent of replay/retrieval RNG. Smart controller state and counters must resume exactly. Group boundaries need not give identical final logits, but the same per-window admission stream must give identical final reservoir membership.

### MbPA++ without three redundant global fits

Train **one sparse-replay global trajectory** per seed/order/scope/budget. During training, use direct prediction on validation to select one common global epoch. On that selected checkpoint, evaluate:

1. Direct: sparse replay only.
2. Nearest-local: the speech-adapted MbPA++ prediction.
3. Random-local: same number of neighbors/steps, random training cases.

This is sparse replay plus local adaptation, unlike the old hybrid P4 on ER/DER++ parents. Common direct-validation epoch selection is a declared adaptation that isolates the inference mechanism and avoids local updates at every epoch. Report that choice; do not claim each view was independently optimized over all epochs. The direct control is not ordinary dense ER.

Use a frozen public-backbone retrieval encoder, K=8, 30 local Adam steps, LR=.001, anchor strength=.001, microbatch 2, float32 local updates. Eight neighbors remain fewer than the smallest 14/16-entry capacity. Preserve the prediction unit: adapt separately for each window, restore parameters/optimizer state between queries, then use the existing recording/participant aggregation. No query labels are supplied. For B, apply the selected trainable scope to both global and local updates; call this a scope-of-adaptation ablation, not an isolation of global updates only.

Sparse global replay: every 100 **unique new target windows**, draw up to 8 uniformly from the current buffer and perform one separate mean-CE update; no repeated admission or trigger on later revisits. With v4, English→Mandarin has 309 target windows and three triggers; Mandarin→English has 266 target windows and two triggers. Replay batch 8 stays fixed across capacity comparisons. Log the actual count. The paper's 10,000-new-example interval would trigger zero times here; this is a disclosed small-data schedule, not the original hyperparameters. Local nearest/random evaluation cost must be piloted separately.

Evaluate source and final checkpoints with direct and, for MbPA++, local inference so local-source retention is compared with the corresponding local-source baseline. A uses the source's 10% memory and full update scope for its initial local view. B/D/C must recompute that local source view with the branch's own capacity, trainable scope and identical local settings; a 10%-full local baseline cannot stand in for another capacity/scope. Its direct source result remains the common single-language baseline.

## B: update scope, with a separate winner per order

For each direction, choose the best of ER/DER++/Smart/MbPA++ using **mean participant-validation macro-F1 over three seeds and both evaluation languages (six cells)**. MbPA++ uses its nearest-local deployed score for method ranking; retain its direct/random controls. Do not choose using target-language accuracy alone. A tie uses fixed method order ER, DER++, Smart, MbPA++; no manual overrides.

For each direction's winner, add four scopes × three seeds = **12 fits per direction, 24 total**:

| Scope | Trainable parameters in target adaptation |
|---|---|
| Added modules only | Layer mixture, attentive pooling, CAF fusion and classifier; Whisper frozen |
| Encoder LoRA + added | Above plus rank-16 adapters in last 10 encoder layers |
| Decoder LoRA + added | Above plus rank-16 adapters in last 10 decoder layers |
| Both LoRA + added | Above plus adapters in last 10 layers of both branches |

LoRA alpha 32, dropout .05; use the existing speech linear target list (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`). Include decoder self/cross attention where those names match. Audit the actual named modules and parameter counts. Reuse A's full-update result as the fifth candidate. Keep the same target LR/epoch/supervision settings for these scope comparisons; old LoRA optima are references, not a reason to secretly tune one scope more.

Select each direction's observed method/scope using the same six-cell validation criterion. For scope ties prefer added-only, encoder, decoder, both, full as a declared deterministic ordering, not a measured compute ranking. A provides matched-method, matched-scope comparisons of the two prescribed language-order protocols. Report actual stage exposures, including source early stopping: this is not an isolated permutation experiment with identical realized training exposure. B's different winning methods are separately tuned pipelines and do not isolate order alone.

## D: memory sensitivity before optional C

Freeze the A+B selected pair separately for each direction. Add **5%, 15%, 20% × two directions × three seeds = 18 target fits**; reuse 10%. Within a direction, hold everything except capacity fixed, including source weights, selected scope, LR, replay batch/controller settings, MbPA K/steps and pass budget.

Run capacity groups in order **5%, 20%, 15%**, with both orders and all seeds in each group. This secures both extremes first. A full four-capacity claim requires all three groups; if time permits only extremes, label 15% unrun. Do not let an optional C prerequisite block D.

## C: optional interaction confirmation, after D

At each direction's selected scope, test its other three replay methods, three seeds each. If full update wins, those cells already exist in A and require no fits. New fits range **0–18** across two directions. Do not rerun existing cells. Report as confirmation of the fixed A+B choice. C may reveal a different method is better at that scope; do not silently replace the D pair or reinterpret its completed capacity sweep. A follow-up D sweep for a newly selected C winner would be a separately versioned extension.

## Locked starting recipes and provenance limits

These are **new controlled recipes using historical priors**, not an exact reproduction of the paper-final runs. Full-FT choice, common mixture 6, binary task, v4 windows on the original participant splits, common CE and participant-level validation make that distinction material. Source-paper-specific focal/class-weight choices remain in the evidence table, not silently mixed across methods.

| Setting | English source / target | Mandarin source / target | Joint |
|---|---:|---:|---:|
| AdamW initial LR | `5e-6` | `5e-5` | `1e-4`, fixed English-base value |
| Weight decay | .001 | .001 | .01 |
| Epoch cap | 10 | 7 | 10 |
| StepLR step / gamma | 2 / .1 | 3 / .1 | 2 / .1 |
| Source/joint early stop | Minimum 5, patience 3 | Disabled | Minimum 5, patience 3 |
| Target early stop | Disabled; finish 10 passes | Disabled; finish 7 passes | Not applicable |
| Current batch / accumulation | 2 / 1 | 2 / 1 | 2 / 1 |

Common loss: unweighted mean CE, including labeled replay; this controls the objective across directions/methods. Source/joint checkpoint selection uses participant macro-F1 as specified above; target selection uses equal-language participant macro-F1. Gradient norm cap 1.0. Full training starts with float32 and gradient checkpointing. An OOM-driven common precision/microbatch revision must be versioned before research runs; pilot costs alone do not justify changing one method's epochs or inference settings. Microbatching may preserve the logical loss/update, but changes to effective current batch require a new protocol.

**Joint runs exactly three fits, seeds 31/42/200, with no LR calibration.** Directly inherit the verified English-base settings: AdamW LR `1e-4`, weight decay `.01`, batch 2 with no accumulation, StepLR every 2 epochs × `.1`, maximum 10 epochs, minimum 5 and patience 3. Validation selects the checkpoint/early-stop epoch, not a new learning rate. The historical source used LoRA and weighted CE; the new campaign keeps its already specified full-FT and common unweighted CE. Record this as parameter transfer, not an exact reproduction of the old English-base experiment. A hardware timing pilot remains required and must not become a hidden LR search.

Method-specific inherited priors:

| Method | New-plan starting value | Meaning / limitation |
|---|---|---|
| ER | Replay CE weight `.7525521892463037` | Historical trial 7 coefficient; current loop needs explicit support |
| DER++ | `beta=.762724222601884`, `alpha=.6727537999848822` | Alpha multiplies elementwise mean MSE for two classes; converted from old sample-mean class-sum coefficient `.3363768999924411` |
| Smart | gamma `.9467685862873171`, delta-rho `1.1179984898909545`, interval 50, initial fraction .2, step anchor .01 | Port the controller; do not confuse gamma with StepLR gamma=.1 |
| MbPA++ | K8, local steps30, LR.001, anchor.001; sparse interval100/batch8 | Paper-based and small-data adaptations; no prior project winner exists |

A uses target-language full-FT LRs above **for every method**. The older ER/DER/Smart method-specific LRs were selected for LoRA+head and are retained in provenance only. There is no additional broad method-LR/HPO grid in the first 48-hour campaign. New tuning can be a subsequent validation-only extension with a recorded, equal search budget.

## Efficient priority and completeness accounting

1. Setup, provenance/implementation checks, write/read backup test, genuine GPU timing pilots.
2. S: six sources, every completed source backed up and verified. Cache fixed retrieval keys and reusable log-Mel/tokenized inputs, never fine-tuned feature activations.
3. J: three joint fits using the fixed inherited English-base recipe, seeds31/42/200. No calibration candidates or additional joint fits.
4. A: sequential, ER, DER++, Smart, MbPA++ — complete the six direction/seed cells per method. Within a group interleave directions: en→zh/s31, zh→en/s31, then seed42, then200.
5. B: complete each scope's two direction-specific winners and three seeds; reuse full from A.
6. D: 5%,20%,15% groups as above.
7. C only if remaining measured time permits complete groups.
8. Reserve final time for all frozen evaluation rows, participant uncertainty and verified cloud backups.

| Training work | Distinct fits / trajectories |
|---|---:|
| S, also the two single-language baselines | 6 |
| J, reported three-seed joint panel | 3 |
| A target adaptation | 30 |
| B extra scopes | 24 |
| D extra capacities | 18 |
| C optional confirmation | 0–18 |
| **S+J+A+B** | **63** |
| **Through D** | **81** |
| **Through D plus C** | **81–99** |

These count training trajectories, not end-to-end config files, validation passes or inference costs. MbPA direct/random controls add **zero global fits** but substantial evaluation time. Do not equate 81 fits with a measured two-day ETA.

Use one persistent 48-hour wall-clock deadline starting at setup on the rented instance. Reserve at least four hours, or a larger measured final-evaluation+upload estimate. Admit a complete comparison group only when its measured cost, pending uploads and reserve fit. Pilots must measure full-FT training, each LoRA scope, Smart controller overhead and MbPA local inference separately. If A cannot fit, do not spend its remaining time on B/C/D; finish/backup complete A groups and report omissions.

## Required result tables and cloud records

- Baselines: English-only, Mandarin-only, joint; own-language and cross-language metrics.
- A: method × order × seed, source-before/after, target-before/after; explicit source checkpoint hashes.
- B: per-order validation winner and every tested scope, including A's full reference.
- D: per-order fixed pair × actual capacity, 5/10/15/20% completion status.
- MbPA: sparse-direct / nearest-local / random-local, the same selected global checkpoint and memory, local/global retention separately.
- Metrics: participant accuracy, macro-F1, balanced accuracy, AUROC; three-seed mean±SD and participant bootstrap intervals. Resample participants within language, retain all their windows/recordings, and do not treat repeated seed predictions as independent people.
- Transfer: old-language before/after change, zero-shot new-language performance and final target-minus-target-only baseline. The latter is an adaptation gain, not automatically the conventional FWT statistic.
- Cost: trainable parameters, current/replay presentations, optimizer/local steps, actual buffer entries/bytes and participant coverage, wall time, peak GPU memory, model/checkpoint storage and upload status.
- Freeze a reporting manifest before final tests, including all completed screening comparisons, not only winners. Final-test labels never control settings, scope, seeds, memory construction or report inclusion.
- New result folder: https://drive.google.com/drive/folders/1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf?usp=sharing . Upload and checksum-verify each source, each run, each completed method group and final reports; checkpoint-boundary resume snapshots protect interrupted runs too.

Amazon/Yelp, Nested Learning mechanisms, the old retrieval-heuristic Smart variant and hybrid P4-on-DER are not part of this initial schedule. The course-required baselines, both orderings, memory methods and module ablations take priority.
