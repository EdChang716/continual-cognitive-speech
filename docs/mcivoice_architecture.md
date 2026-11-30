# MCIVoice CAF for continual cognitive-speech classification

> This page describes the implemented staged-v1 defaults (including mixture10 and hybrid P4). The [Vast v2 plan](speech_vast_experiment_plan.md) fixes mixture6, full FT in A, rank16 LoRA in B and a sparse-global MbPA baseline. Those changes are planned integration work; the model interfaces and padding explanation below remain relevant.

The main speech campaign now uses the user's **MCIVoice CAF** architecture from [MCIVoice_multilingual](https://github.com/EdChang716/MCIVoice_multilingual), pinned for reference to commit `80c2bfaec794f93918620dd0966b99c369359846`. The relevant implementation is [models/fusion.py](https://github.com/EdChang716/MCIVoice_multilingual/blob/80c2bfaec794f93918620dd0966b99c369359846/models/fusion.py), with a concrete MCIVoice paper recipe in [the Chou final configuration](https://github.com/EdChang716/MCIVoice_multilingual/blob/80c2bfaec794f93918620dd0966b99c369359846/paper_pipeline/configs/chou_reruns/Chou_MCIVoice_focal_v5_theirsplit_theirtranscript_raw/config.yaml). This is CAF, not the separate WISF architecture.

## Inputs and architecture

```mermaid
flowchart LR
    A[TAUKADIAL audio window] --> M[Log-Mel features]
    M --> E[Whisper-medium encoder]
    T[Matched window ASR transcript] --> K[Whisper tokenizer and fixed prompt]
    K --> D[Whisper decoder]
    E -->|Audio cross-attention| D
    E --> PE[Layer mixture and masked attentive mean]
    D --> PD[Layer mixture and masked attentive mean]
    PE --> F[CAF pooled-vector fusion]
    PD --> F
    F --> C[MLP: normal cognition / MCI]
```

The decoder receives transcript tokens and audio encoder states. Its representation is therefore audio-conditioned linguistic information, not an independent text-only encoder. The classifier does not generate a diagnosis as text or optimize an ASR generation loss.

The port mixes the final 10 encoder and final 10 decoder hidden layers with learned scalar weights, pools each stream to a 1024-dimensional vector, applies the original two-direction CAF attention, concatenates the results, and uses a `2048 → 128 → 2` GELU/dropout MLP. The original CAF computes attentive mean and standard deviation but discards the standard deviation in this branch; the port computes the used attentive mean directly. CAF attends between two already pooled single-token vectors. Its single-key attention weights are trivially one: this is learned vector fusion, **not token-to-frame alignment**. Whisper's internal decoder cross-attention still attends over the audio sequence.

Only the architecture and declared prompt convention are transferred. Every run starts from the same pinned public `openai/whisper-medium` checkpoint. Old clinical Chou/Delaware checkpoints are not loaded because those cohorts overlap TAUKADIAL. The common CL protocol keeps cross-entropy, five source/target epochs, rank-8 LoRA ablations and the same validation selection rules across methods; it does not reproduce the original Chou-specific focal-loss, rank-32, seven-epoch recipe or its published scores.

## Transcript and padding contract

Use `matched_transcript` from each existing v3 window. Audio remains the actual TAUKADIAL waveform, at most 30 seconds with a 27-second stride. No new ASR or data release is needed.

- Decoder tokens follow the CAF `legacy_eos` convention: EOS + tokens for `CI classification ` and the matched transcript + EOS. The fixed prompt is identical for both diagnoses and both languages; labels never enter it.
- Right truncation preserves both boundary EOS tokens. The main campaign allows up to 448 positions, including prompt and boundary tokens. The collator additionally enforces the loaded Whisper checkpoint's actual context limit.
- An explicit decoder mask distinguishes real EOS positions from EOS-valued padding. Decoder attention and attentive pooling exclude padded text positions. Audio pooling excludes padded frames after the encoder's stride-2 convolution.
- Whisper's pretrained acoustic encoder and decoder-to-audio attention retain their fixed-window behavior. The audio mask corrects pooling; it is not claimed to alter every internal acoustic attention operation.
- The one flagged empty-ASR validation tail remains in the dataset with prompt-only decoder input. Human transcripts are not substituted. Record transcript truncation and empty-text counts when auditing a run.

The original CAF loader/model did not mask padded transcript positions consistently. The explicit masks are a documented correction, so this port is not a bitwise reproduction of the legacy implementation. Tests verify transcript-padding/batch-companion invariance and that changing either audio or transcript can change logits.

## Continual-learning interfaces

All P0 reference models and all CL methods use this same multimodal architecture. A replay entry refers to an audio window **and its matched transcript**; its budget unit remains one window. The stored labels/logits and participant-level evaluation protocol are unchanged.

Fixed retrieval keys concatenate masked means of the final pretrained encoder and decoder states, with all retrieval parameters frozen. They bypass the randomly initialized CAF pooling/fusion/head, so retrieval does not depend on those untrained added layers. The same fixed representation supports smart replay and nearest-neighbor MbPA adaptation.

The existing code attribute `model.encoder` contains the whole Whisper encoder-decoder backbone for interface compatibility. `model.classifier` contains all added layer-mixture, attentive-pooling, CAF and MLP parameters. Therefore `classifier_only` means **added modules only**, not just the final linear layer. `encoder_interval` controls the whole backbone in the optional timescale experiment. Results include architecture, adapter scope and actual trainable parameter counts.

The staged scope comparison varies encoder, decoder, both-branch LoRA + added modules, and added-modules-only updating. The previous exhaustive menu retains optional early/late and decoder-cross-attention-only controls. Source training is shared only when model, data and source-training settings match. Old audio-only caches and timing evidence cannot be reused for this campaign.

## What P4 tests

| P4 condition | Global model and memory | Prediction |
|---|---|---|
| Direct control | Selected 10% replay-trained checkpoint, unchanged | Ordinary forward pass |
| Nearest-local | Exact same checkpoint and memory | Retrieve nearest stored pairs, temporarily update on their labels, predict the query, then restore global parameters |
| Random-local | Exact same checkpoint and memory | Same temporary updates, but using randomly sampled pairs |

No extra global training or variant-specific checkpoint selection occurs. Query diagnoses never enter retrieval or local updates. This is **MbPA-inspired query-local adaptation**, not original MbPA++ reproduction: the original sparse global replay schedule is not part of this controlled extension. Global replay remains exactly the same across all three predictions.
The default local setting uses up to 32 neighbors and 30 update steps per query, making P4 potentially much slower than ordinary replay. Measure it on the actual GPU with this full encoder-decoder model after the higher-priority comparisons; do not infer its cost from audio-only pilots.

## Run the correct campaign

Use `configs/campaigns/speech_staged.json` through `ccspeech.training.staged` and [the updated Claude handoff](claude_runpod_speech.md). The core stage has 30 configurations; validation-selected scopes/confirmation and the late capacity sweep make 72–84 global configurations in total, all with three seeds. P4 is a separately admitted prediction-only extension. The previous `speech_mcivoice_priority.json` and encoder-only `speech_priority.json` remain legacy experiments with different replay exposure; do not mix their results with the matched staged protocol.

Model/data tests and tiny-model integration checks establish implementation behavior. Full pretrained GPU training, performance gains and a two-day completion time still require the RunPod pilots and experiments.
