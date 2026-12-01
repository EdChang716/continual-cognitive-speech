# Input and model parity audit — 2026-12-01

The current TAUKADIAL experiment is not an identical rerun of the earlier MCIVoice experiment. Shared audio is very similar where alignment can be established, but window coverage, transcripts, participant splits, some diagnoses, and whole-run initialization/order differ. These checks do not identify a single cause of the classification gap.

The user authorized the existing English-only and Mandarin-only runs to finish during this audit. All six fits (seeds 31, 42, 200) and their six final-test snapshots completed and have verified Drive backups. Joint remains deferred by `SOURCE_ONLY.json`. Completed fits used their frozen configuration; the new reference-execution options were not retroactively applied.

## Actual inputs

Speech release v4 uses 30-second windows with a 27-second stride (3-second overlap). It drops a final window shorter than 15 seconds only if the recording already has an earlier window; whole recordings shorter than 15 seconds remain. It contains 1,008 windows from 482 recordings and 167 participants. The audit verified all 1,008 training-manifest text bindings against their sidecars and source ASR/time maps: no mismatched exports or empty transcripts were found. This verifies provenance, not human transcription or speaker-label accuracy.

| Comparison | Chou / Mandarin | Delaware / English |
|---|---:|---:|
| Old windows/candidates examined | 559 old windows | 383 candidate pairs, 376 unique old windows |
| Supported waveform comparison | All 559 on shared source-time coverage | 103 fully mapped unique old windows |
| Identical complete old/current window boundaries | 238 | Not established for current model rows |
| Median aligned waveform correlation | 0.999988 | 0.999693 |
| Median old/current amplitude ratio | 0.99935 | 0.94996 |
| Median residual after amplitude/DC alignment | 0.482% RMS | 2.478% RMS |

For Chou, current audio retains 92.20% of the old windows' unique source-time coverage. Ten raw-source controls reproduced current PCM exactly with its documented resampling pipeline. Loading the same raw source with the old librosa procedure reproduced old PCM within one 16-bit quantization step, without adding a separate low-pass filter or peak normalization. This supports resampling/rounding as the small waveform difference in those controls.

For English, accepted mappings require 3–13 source-time pieces per old window; a constant start offset is insufficient. Of the 103 fully mapped old windows, 92 have complete retained current audio. The other 280 candidate pairs do not pass this strict full-mapping procedure; they are not certified equivalent or proven irrecoverably absent. All 242 current English windows checked reconstruct exactly from raw TAUKADIAL and the recorded cuts. All 269 available old-parent slices equal the actual old segment PCM exactly. These findings do not establish whole-English input equivalence.

The current pipeline adds no explicit LPF or peak normalization. An old Chou README describes an 8 kHz/order-5 filter and peak normalization, but that description alone does not establish the lineage of every final old WAV. There is no evidence here to justify adding an arbitrary filter to the current 16 kHz input. Raw TAUKADIAL files may have upstream processing outside this pipeline.

## Transcript differences

| Validated comparison panel | Text agreement measure |
|---|---|
| 238 Chou pairs with identical complete audio boundaries | 16.8900% normalized CER; 7 normalized exact matches |
| 92 English old windows with fully mapped, retained audio | 24.8100% normalized WER; no normalized exact matches |
| 88 English windows additionally meeting the 10 ms fitted-boundary criterion | 24.4170% normalized WER |

Chou normalization includes punctuation/spacing removal and traditional-to-simplified Chinese conversion. English ASR is projected onto verified old-window support; these are not identical existing current 30-second rows. Both measures compare current ASR to old reference-assisted matched text. They are disagreement rates, not independently annotated ASR error rates or corpus-wide English WER.

The old text-matching implementation can return a whole-task reference when local matching fails. Some shorter old windows contain that whole-task text, so old matched text must not automatically be treated as perfect segment-level ground truth. Current text adds the same classifier prefix and token budget as the reference; none of the 1,008 current texts is truncated. One of the 559 old Chou texts exceeds the old token budget.

A private controlled panel is prepared: **129 TRAIN and 45 validation pairs**, with identical actual current audio, IDs, splits and labels, varying only current ASR versus old matched text. All 174 audio pairs are verified. Test windows are excluded. This is a diagnostic input panel, not a completed training experiment; whole-task reference flags remain attached.

## Model and training checks

The reference is MCIVoice commit `80c2bfaec794f93918620dd0966b99c369359846`. The audit executes its actual CAF/PEFT model and training-step code against the current implementation, with identical tensors, mapped weights, trainability and controlled runtime settings.

Core single-language recipe fields match the audited reference: backbone, LoRA targets/rank/alpha/dropout, layer mixture, learning rate, weight decay, objective, batch size, scheduler and checkpoint rules. English uses TRAIN-frequency weighted cross entropy; Mandarin uses unweighted focal loss with gamma 2. Both select the best own-language **validation segment macro-F1**, keeping the latest tied epoch. English uses its minimum-epoch/patience rule; Mandarin runs seven epochs without early stopping. See [the frozen recipe table](speech_paper_lora_baselines.md#frozen-recipes).

Two opt-ins restore reference operation order:

```yaml
model:
  padding_policy: legacy_unmasked
  head_numerics: legacy
updates:
  forward_order: base_first
```

| Actual Whisper-medium GPU check | Current execution | Reference execution options |
|---|---:|---:|
| English maximum gradient difference | 1.49e-6 | 0 |
| English maximum parameter-update difference | 6.41e-7 | 0 |
| Mandarin maximum gradient difference | 2.06e-6 | 0 |
| Mandarin maximum parameter-update difference | 1.49e-6 | 0 |

With the reference options, logits, losses, all gradients and all updated tensors match bitwise: 340/340 English and 212/212 Mandarin trainable tensors. The real-GPU checks cover one initialized-adapter update on two TRAIN windows per language, with gradient checkpointing enabled. Identical-gradient single-versus-split AdamW checks also match exactly. These small current-execution discrepancies are not demonstrated causes of the clinical performance gap.

Additional controlled CPU evidence includes 24 depth-preserving tiny-model cases and three two-epoch/six-update probes using the actual old and current training loops. With matched initialization, Torch DataLoader order and RNG, the probes match step losses, gradients, AdamW states and selected checkpoints. This initialization/shuffle control is an audit prototype, not integrated into the completed campaign.

Whole historical execution remains unmatched: production initialization and minibatch order differ, historical library versions are not fully established, and the old English window-balancing behavior has not been established as identical. Populations and input text also differ. Consequently neither a matching configuration table nor one-step parity proves an identical full fit. A controlled rerun must fix these factors before attributing differences specifically to segmentation or ASR.

## Evidence and validation

The implementation options are committed in `3366728`; the complete suite passed **630 tests with one skip**. The audit used Torch 2.8.0, Transformers 4.51.3 and PEFT 0.15.2. No additional clinical fit was launched for the controlled input panel.

Private evidence is under `runs/input_model_parity_20261201/`: `audio/summary.json`, `audio/english_mapping_summary.json`, `audio/english_current_summary.json`, `transcripts/summary.json`, `transcripts/controlled_train_validation/quality_metadata.json`, and `model/audit_index.json`. The model index names authoritative reports and superseded exploratory outputs. Source audio, participant records, transcripts and predictions remain outside Git.
