# Frozen v2 aggregate reports

`python -m ccspeech.evaluation.v2_reporting` is a read-only, offline reporter for the research campaign. It reads the frozen reporting manifest, the ledger, verified snapshot manifests and their saved `VERIFIED.json` receipts, and completed results. It does not start models, select settings, contact Drive, modify the ledger, or open the raw locked test-label file. Run it after the runner freezes the reporting manifest; test reporting additionally requires the runner to have performed final-test evaluation.

```bash
python -m ccspeech.evaluation.v2_reporting \
  --root runs/vast_v2/campaign \
  --protocol runs/vast_v2/campaign/protocol.json \
  --plan runs/vast_v2/campaign/plan_b.json \
  --plan runs/vast_v2/campaign/plan_d.json \
  --split test --bootstrap-samples 1000 \
  --output runs/vast_v2/aggregates/test_report.json
```

Omit plans that were never generated. The core S6/J3/A30 plan is always audited; repeated `--plan` arguments add expected B/D/C cells. `--split validation` produces a separately identified validation report. Choose a new output filename each time: the CLI creates JSON and a flat CSV sidecar under an ignored `runs/` directory and never overwrites either. Both outputs contain aggregate results and seed-level scalar metrics, not participant IDs or transcripts. Keep the campaign, predictions, receipts, and generated reports private.

## What the rows mean

Each row identifies the baseline or method, direction, update scope, replay fraction and absolute capacity, inference view, stage, evaluated language, and metric. Accuracy, macro-F1, balanced accuracy, and AUROC remain on the 0–1 scale. The reporter uses the fixed seeds **31, 42, 200** and reports their arithmetic mean and **sample SD (`ddof=1`)**. It never selects seeds. Missing seeds produce null mean/SD and explicit missing-seed fields. Undefined AUROC remains null; available runs and defined metric values have separate flags.

Single-language S and joint J results are separate baseline rows. Target runs include source-stage and final-stage rows for both languages. MbPA direct, nearest-local, and random-local views stay separate. The derived quantities are seed-paired:

| Quantity | Definition |
| --- | --- |
| `source_change` | Final minus source-stage metric on the source language, using the same inference view. |
| `forgetting` | Source-stage minus final source-language metric; negative means improvement. |
| `target_only_gain` | Final target-language metric minus its separately trained target-language-only S baseline with direct inference. This is **not FWT**: it includes target-domain training and may compare local inference with the direct baseline. |

`both_orders_complete` requires three seeds in both directions at the same method/scope/fraction/view. Scores compare the same evaluated language; source-change and target-only-gain rows compare the corresponding source/target role in the opposite direction. Since B/D may intentionally select different methods/scopes per direction, a complete per-direction result can correctly lack an identical bilateral comparison. A missing reverse direction is never represented as a completed paired-order study. Coverage lists missing core/declared runs and missing verified test reports; it does not infer that unplanned C fits were required.

## Uncertainty and provenance

The reporter always verifies participant prediction CSV hashes, recomputes their metrics, and checks participant identity/label alignment, including when bootstrap is disabled. With `--bootstrap-samples 1000`, it additionally calculates intervals. Within each evaluated language, it aligns participant IDs and labels across all three seeds and both sides of a comparison. Every resample uses the same participant indices for every fitted model. It computes the metric separately for each seed and then averages metrics or paired metric differences. It neither ensembles probabilities nor treats seed replicas as extra people. AUROC resamples lacking a class are omitted and their valid count is reported.

The percentile intervals describe participant-sampling uncertainty **conditional on these three fitted models**; they do not estimate variability over newly drawn training seeds or cohorts. Sample SD describes variation across the three fixed seeds separately. Existing per-run confidence intervals are retained in JSON, never averaged into a combined interval. `--bootstrap-samples 0` skips combined interval computation; prediction provenance and participant alignment checks still run.

Every included run must match its frozen completion snapshot, result SHA256, scientific configuration identity, and pinned data manifest hashes. Final-test snapshots must additionally name the exact frozen reporting-manifest hash and depend on the frozen completion snapshot. Conflicting final-test snapshots are rejected. The checks attest consistency with the saved verification receipts; they do not recheck Drive remotely. Missing local results, participant prediction files, or receipts cause an explicit error: restore those archived files using the established verified restore process, then rerun. Checkpoints and raw audio are not needed by this reporter.
