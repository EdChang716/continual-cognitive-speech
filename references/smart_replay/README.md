# Historical Smart Replay controller reference

`historical_controller.py` is an unchanged, code-only copy of the user's prior paper-based controller. It is **reference code, not the new campaign's runtime implementation**. The existing `ccspeech.methods.memory.smart_sample` is a different retrieval heuristic and must not be substituted for this scheduler.

Source: prior project `outputs/p3_implementation_handoff_20261115/package/source_reference/ad543bbeca42/continual/smart_replay_source.py`, archived commit lineage `ad543bbeca42`. SHA256:

```text
6223d86bb6d1e319c97f69fc1f8fd68bcf5a705cac0d5a3dbede45783a67091e
```

Reference: Jianting Chen, Dianzhi Yu and Irwin King. **Smart Replay: Adaptive Scheduling of Memory Rehearsal for Computational Resource-Aware Incremental Learning.** CVPR2026. [Primary paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Smart_Replay_Adaptive_Scheduling_of_Memory_Rehearsal_for_Computational_Resource-Aware_CVPR_2026_paper.pdf). The copied source is the user's paper-based adaptation, not verified author code.

For the new speech port, implement the integration in the normal methods/training packages and add behavior/resume tests. The v2 plan changes the old fixed-update budget to fixed current-example passes, uses current-example progress in the time weight, caps replay at3/4 to ensure progress, and uses the shared window reservoir rather than the old boundary participant memory. Persist scheduler interval statistics, stream/RNG state and realized counts. Use the selected reference gamma/delta-rho values from the v2 manifest; the copied module's original defaults are not the new resolved configuration.

Do not import this reference directly into production as though those adaptations already exist. See [parameter provenance](../../docs/speech_parameter_provenance.md) and [the v2 plan](../../docs/speech_vast_experiment_plan.md).
