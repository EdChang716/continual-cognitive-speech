# Private data access and server setup

The owner's [dataset_CL Drive folder](https://drive.google.com/drive/folders/1F8PnLDto77jWNNTvXChJH-DefKO3Z6Gp) is the designated release destination. Its general access is **Restricted**, with the owner as the only listed user. Do not make the folder public to simplify downloads. The current input contract is speech_v4; confirm that its files have been published and match [release_v4.json](../configs/data/release_v4.json). Documentation updates do not themselves verify an upload.

## Browser download

Sign into the authorized Google account. For the current speech project, download `speech_data_v4.zip`, `SHA256SUMS_v4`, and `README_DATA_v4.md`. Place the ZIP in `artifacts/data_v4/`, then run:

```bash
python scripts/restore_data.py --release 4 --dataset speech_v4
python -m ccspeech preflight --config configs/experiments/speech_v4_preflight.json
```

To use the review-text experiments too, download `text_data_v1.zip` into the same directory and run `python scripts/restore_data.py --release 4 --dataset training`. The original `taukadial_data_v1.zip` remains unchanged and is optional for raw-audio audits. Download it too and use `--release 4 --dataset all` to restore every package. Select one package with `--dataset text`, `--dataset speech_v4`, or `--dataset taukadial`.

Restore compares whole-archive SHA256 against the manifest committed in Git, checks every member, and rejects conflicting existing data. V4 changes only window retention: drop a terminal window under 15 seconds when an earlier window from the same recording exists; preserve whole recordings under 15 seconds. Source candidate audio, ASR word times, interval maps, split membership, quarantine decisions and separately locked test labels retain their v3 provenance. Normal training needs only the v4 release, not the larger raw-v1 archive or an ASR rerun. See [the v4 protocol](speech_preprocessing_v4.md) for regeneration prerequisites and inherited quality-audit limits.

To restore an older release explicitly, use `--release 3 --dataset speech_v3 --bundle-dir artifacts/data_v3`, `--release 2 --dataset speech_v2 --bundle-dir artifacts/data_v2`, or `--release 1 --dataset all --bundle-dir artifacts/data_v1`. Historical specs retain their original data contract. New Vast runner configs must explicitly select `processed/speech_v4` and pin its hashes/counts; do not silently relabel old configs, checkpoints or results as v4.

## Vast.ai, RunPod or another headless Linux server

Install Python3.10+, Git, curl, and [rclone](https://rclone.org/install/) from their official distributions/package sources. Use persistent storage for code, data, model caches, and runs. Clone and install the project using the README. The code does not create a GPU instance or authenticate a future instance automatically.

Configure an authorized Google Drive remote named `gdrive`:

```bash
rclone config
```

Choose Google Drive and the read-only scope (`drive.readonly`) for downloads. Follow the [official Drive configuration guide](https://rclone.org/drive/) for your own OAuth client setup; the installed rclone warns that its old shared client is being retired. On a headless server, answer **No** to opening the browser, run the exact authorization command printed by rclone on your own browser-equipped machine, and paste its response back into the server terminal. See [remote setup](https://rclone.org/remote_setup/). Keep tokens and the rclone configuration out of Git and chat messages. An already authorized remote can be reused by substituting its name for `gdrive`.

```bash
bash scripts/download_from_drive.sh gdrive 4 speech_v4
python scripts/restore_data.py --release 4 --dataset speech_v4
python -m ccspeech preflight --config configs/experiments/speech_v4_preflight.json

# Optional: both text and speech training inputs.
bash scripts/download_from_drive.sh gdrive 4 training
python scripts/restore_data.py --release 4 --dataset training
```

The download script selects filenames from the committed release manifest and copies only those bundles and that version's documentation. Its arguments are remote name, release number, and dataset selection; the current default is release 4 / `speech_v4`. Use explicit `training` for text plus speech, `all` for the optional raw archive, or `3 speech_v3` for the preceding speech release. It does not change cloud files, permissions, or other folders. Anonymous `gdown --folder` cannot download the owner-restricted folder.

For Phase1 alone, Drive is optional:

```bash
python -m ccspeech.data.download
python -m ccspeech.data.text --seed 42
```

These commands rebuild text from pinned public sources. Clinical source acquisition remains an authorized-data step; this repository does not obtain access for new users.

## Access and provenance

TAUKADIAL access is managed through [DementiaBank/TalkBank](https://dementia.talkbank.org/TAUKADIAL/), subject to [TalkBank's rules](https://talkbank.org/0share/rules.html). This private archive is not a public mirror. Amazon/Yelp retain their upstream terms as well.

Version 1 preserves original archives and deterministic sample/participant splits. Version 2 adds candidate audio and timestamp-matched ASR. Version 3 adds conservative supported interval recovery, fresh ASR for changed audio, explicit quarantine, complete short-tail coverage and versioned quality reports. Version 4 reuses those sources and removes only short terminal tails, preserving short whole recordings. The v3 WER/CER scores are historical and do not measure v4's changed window union. Portable releases exclude workstation paths, credentials, prior diagnostic predictions and human-reference text. Prepared ASR text and speaker labels are not manually certified. See [v4 preprocessing](speech_preprocessing_v4.md), [historical v3 preprocessing](speech_preprocessing_v3.md) and the [historical v2 protocol](speech_preprocessing.md).
