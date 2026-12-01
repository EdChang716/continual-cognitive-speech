# Seed-31 speech learning diagnostics

These isolated diagnostics investigate the English single-language collapse before expanding experiments. They use a new ignored directory, retain the completed source campaign, and do not read test data or choose a test threshold. Their pass conditions are engineering checks, not estimates of clinical performance.

## Balanced TRAIN memorization

On the existing authorized GPU, with the frozen local data and model cache:

```bash
HF_HOME=/workspace/continual-cognitive-speech/artifacts/huggingface \
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src \
.venv/bin/python scripts/diagnose_speech_learning.py \
  --protocol runs/paper_lora_20261201/protocol.json \
  --output runs/seed31_diagnostics_20261201/memorization \
  --condition both
```

The output directory must be new and below `runs/`. The runner checks the frozen TRAIN manifest hash and selects one window from each of 16 distinct English TRAIN participants, eight per class, by a deterministic seed-31 hash. Selection never uses model scores.

Both conditions start with identical weights and RNG state, use the existing Whisper-medium CAF/LoRA architecture, and explicitly enable reference head numerics and base-before-adapter execution:

| Condition | Head LR | LoRA LR | Objective | Maximum updates |
|---|---:|---:|---|---:|
| `reference_lr` | 5e-6 | 5e-6 | Original full-TRAIN class weights | 40 |
| `capacity` | 1e-3 | 5e-5 | Unweighted CE on the balanced panel | 200 |

The first condition isolates the initial reference LR on this panel; it is not a complete baseline reproduction. The second is a capacity stress check that changes LR and loss together. Success does not identify which change matters or select a research recipe.

The memorization gate requires accuracy at least .95 and both class F1 scores at least .90. On 16 examples, this requires all predictions to be correct. Evaluation uses the same ordered batch pairs throughout because legacy unmasked decoder padding makes the batch partner relevant. The runner saves step-zero, every-20-update and final predictions; per-step loss, gradient norm and LR; parameter movement; optimizer counts; and trainable-only diagnostic checkpoints. Those checkpoints are not campaign checkpoints.

## Gates before expansion

1. Pass the TRAIN memorization check.
2. Verify multiple actual old/native model updates with identical initialization, data batches, RNG and reference execution options, including updates after LoRA-B becomes nonzero.
3. Run one complete English seed-31 TRAIN/validation control, restoring the actual old CPU initialization and Torch DataLoader order. Record initial and per-epoch TRAIN/validation predictions, loss, LR and checkpoint decisions. Keep the original segment-macro-F1 checkpoint rule.
4. Before expanding seeds, require the selected checkpoint to predict both classes on validation, exceed the fixed majority-only validation baseline, reach participant macro-F1 at least .50 and TRAIN segment macro-F1 at least .75. This is a small-sample viability check; it does not establish generalization.

If the original full-data recipe fails, a separately declared update-budget control may test a constant initial LR for ten epochs. It starts from the same initialization and preserves the data, objective and batch-order rule. It changes the optimization budget and stopping schedule, so it must not be described as the unchanged paper recipe. No diagnostic automatically launches extra seeds or updates the frozen campaign.

Private audit helpers, the predeclared decision plan, per-epoch controls and numerical reports live under `runs/seed31_diagnostics_20261201/`. Back up each completed condition to the existing restricted Results Drive and verify its files before removing any local payload.
