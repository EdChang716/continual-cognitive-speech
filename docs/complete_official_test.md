# Complete official test coverage

`speech_v4_complete_test_v1` is a test-only overlay on the frozen speech v4 release. It contains **276 windows from all 120 official test recordings and all 40 participants** (20 English, 20 Mandarin). The original 263 window rows, audio hashes and transcripts are unchanged; 13 windows from six previously quarantined recordings are appended.

All 120 original WAV hashes and their normalized/candidate reconstructions were checked. The overlay retains the existing 30-second windows, 27-second stride and short-tail policy. Complete coverage means every official recording contributes candidate windows, not that every original second is retained.

The restored recordings still carry unresolved scope/speaker-boundary flags and their original source quarantine status. Inclusion does not certify participant-only speaker purity. The inclusion decision did not use diagnosis labels or model scores. TRAIN, validation and frozen v4 files are unchanged.

## Restore

First restore the standard speech v4 bundle. Its original test WAVs remain dependencies; this overlay does not duplicate them. With the existing authorized private data remote:

```bash
rclone copy \
  cl_data:continual-cognitive-speech/overlays/speech_v4_complete_test_v1 \
  data/processed/speech_v4_complete_test_v1 \
  --drive-root-folder-id 1F8PnLDto77jWNNTvXChJH-DefKO3Z6Gp \
  --checksum
```

The test manifest SHA256 is `f497a1a3f0c2f4c46a38ebee7a8e3bceb446683c1ee5140fcf681c2f9c695df6`. Verify the audit, every manifest-bound WAV hash, the complete official recording/participant identities, and disjointness from TRAIN/validation before evaluation.

For test-only loading, use `speech_dir: processed/speech_v4_complete_test_v1` with the same data root. This directory intentionally has no TRAIN or validation manifests. Model-facing test rows have no diagnosis labels; the original locked official label file is used only for final scoring.

## Separate evaluation

The earlier v4 scores covered 39 participants and 114 recordings. Retain those scores and their denominator. A complete-test reassessment must use the same frozen checkpoints, original model settings, batch size, aggregation and argmax decision rule; do not select models or thresholds using the new results.

The prepared private evaluator in `runs/seed31_diagnostics_20261201/reassess_complete120.py` admits only the six already-frozen paper-LoRA source checkpoints. It verifies them against their archived hashes, performs CPU qualification by default, and requires `--execute` for GPU inference. It writes new results to `runs/test_complete120_reassessment_20261201/`, including a separately named recomputation on the original windows. It never evaluates the ongoing TRAIN/validation diagnostic models.

Input audits and the portable payload are archived privately with the diagnostic evidence. Final scores on this overlay should disclose the restored candidate-speech quality flags and the evaluation cohort. The use of the official participant set alone does not establish identical preprocessing to a challenge baseline.
