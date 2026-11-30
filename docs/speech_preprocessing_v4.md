# Speech v4: remove short terminal tails

Speech v4 is the input release for the active Vast campaign, `speech_vast_v2_20261130_r4`. It changes window retention while preserving the v3 source audio, ASR word streams, participant splits and quarantine decisions. The historical [v3 release](speech_preprocessing_v3.md), its reports and its experiment identities remain separate.

## Retention rule

Keep the existing 16 kHz mono PCM16 windows, with a maximum length of 30 seconds and a 27-second stride. For each eligible recording:

- Remove its final window only when it is **strictly shorter than 15 seconds** and an earlier window from that recording exists.
- Preserve a whole recording shorter than 15 seconds when it has only one window.
- Preserve windows exactly 15 seconds long and every other retained window at its actual length. Padding happens only during model collation.

This is a tail-only rule, not a blanket minimum recording length. It does not resegment the source, extend boundaries, move words between windows, rerun ASR or change participant membership. Retained windows keep their audio and matched transcript content, with v4 identifiers/provenance. The 6.132-second validation tail with empty matched ASR text is removed by this rule.

## Counts and comparison budgets

| Split | English windows | Mandarin windows | Total windows | Participants | Removed tails |
|---|---:|---:|---:|---:|---:|
| Train | 266 | 309 | 575 | 102 | 117 |
| Validation | 71 | 99 | 170 | 26 | 26 |
| Test, label-free model manifest | 142 | 121 | 263 | 39 | 40 |
| Total | 479 | 529 | 1,008 | 167 | 183 |

All 482 eligible recordings and 167 eligible participants remain. The 25 quarantined English recordings remain excluded; v4 does not turn the eligible subset into the full 169-participant benchmark. There are 18 preserved whole-recording windows under 15 seconds: 11 train, four validation and three test. Split membership is inherited before segmentation. Model-facing test CSVs remain label-free, and locked test diagnoses must remain closed during preparation, preflight, training and validation selection.

Replay capacity is `ceil(fraction × source-language TRAIN windows)`:

| Source language | 5% | 10% | 15% | 20% |
|---|---:|---:|---:|---:|
| English, 266 windows | 14 | 27 | 40 | 54 |
| Mandarin, 309 windows | 16 | 31 | 47 | 62 |

At one sparse global replay trigger per 100 unique new target windows, English→Mandarin yields three triggers and Mandarin→English yields two. Later passes do not retrigger on already encountered windows. These count changes must also enter pilot extrapolation, source-memory construction and preflight validation; old v3 timing/configuration evidence is not v4 evidence.

## Normal restore and preflight

Use the restricted input Drive folder documented in [data access](data_access.md). The release files are `speech_data_v4.zip`, `SHA256SUMS_v4` and `README_DATA_v4.md`; the committed integrity authority is [release_v4.json](../configs/data/release_v4.json). Confirm publication and the exact archive checksum before using the download commands. A documentation update alone is not proof of upload or verification.

```bash
bash scripts/download_from_drive.sh gdrive 4 speech_v4
python scripts/restore_data.py --release 4 --dataset speech_v4
python -m ccspeech preflight --config configs/experiments/speech_v4_preflight.json
```

Normal use restores prepared v4 inputs; it does not need a v3 download or an ASR model. The standalone preflight checks the data without launching research training. After implementing the new Vast runner, also preflight an actual generated research configuration.

Every new runner configuration must explicitly set `data.speech_dir` to `processed/speech_v4`, use the v4 manifest hashes, and check the counts above. Historical campaign/pilot modules and specs pin v3, while generic defaults may fall back to v2. Preserve those historical contracts; do not silently reuse old checkpoints, memory states or timing results under a new v4 label. A data-version change invalidates source-cache reuse.

| Artifact | Purpose |
|---|---|
| `processed/speech_v4/{train,validation,test}.csv` | Model inputs; audio paths are relative to the data root. |
| `processed/speech_v4/audio/` | Retained actual-length WAV windows. |
| `processed/speech_v4/segments.jsonl` | Retained window text, word times and source-time provenance. |
| `reports/speech_v4/audit.json` | Retention policy, counts and exclusions for this release. |
| `reports/speech_v4/file_hashes.json` | Versioned integrity inventory. |
| `sources/speech_v3/` | Unchanged source candidates and ASR evidence reused by v4. |

## Regenerate without rerunning ASR

The portable v4 package includes the v3 source candidates and original split metadata needed to reconstruct its parent windows. It does not need to bundle a second complete set of prepared v3 WAVs. In a fresh restored data root, regenerate v3 first, then apply the explicit v4 tail policy:

```bash
python -m ccspeech.data.speech_v3 prepare --data-root data
python -m ccspeech.data.speech_v4 prepare --data-root data \
  --short-recording-policy preserve
```

Alternatively, restore the preserved v3 release into the same data root before the v4 prepare command. The v3 preparation step rebuilds windows/reports from the packaged source audio and ASR word timestamps; it does not run recognition again. Do not substitute raw Chou/Delaware recordings, edit transcripts, relax quarantine or overwrite historical release artifacts to make a regeneration pass. Integrity mismatches require investigation.

The exporter also supports a distinct short-recording policy, but the active release explicitly uses `preserve`. Dropping whole short recordings would change the cohort and counts and therefore requires a separately recorded protocol/release decision.

## Quality evidence and limits

V3's source extraction and ASR provenance remain applicable to the unchanged sources. Its historical validation CER/WER and complete-window-coverage claims **do not measure the v4 retained-window union**. Removing tails can remove words or unique audio coverage even though every surviving window is unchanged. Any v4 retained-window coverage, WER or CER result must come from a separate versioned audit, not a relabeled v3 report.

ASR text is not a human-corrected transcript, and reference-assisted source extraction is not certification of speaker purity. The existing source-review limitations and quarantines remain in force. Release integrity, actual local test/preflight results and cloud upload verification are separate evidence; consult the release manifest and verification records rather than inferring them from these instructions.
