# Vast.ai access and verified result backups

This is an execution contract for the Claude agent on the user's existing Vast.ai instance. It does not provision an instance, authorize a new account, or claim that an upload hook already exists. Implement and test the checkpoint/snapshot integration below before launching the research queue. The experiment protocol and final parameter manifest determine what to train; this file determines how to obtain inputs and preserve outputs.

**Operational revision 3: one GPU, approximately 200 GB of local working storage, with verified Drive archives.** This replaces revision 2's keep-everything-local policy. It changes storage and recovery behavior, not the research recipes, seeds, stage priorities or existing campaign deadline. The retention manager described here is an implementation requirement, not a claim that automatic cleanup already exists.

## Fixed destinations

| Purpose | Location |
|---|---|
| Code | `git@github.com:EdChang716/continual-cognitive-speech.git` |
| Frozen input data, read only | [dataset_CL](https://drive.google.com/drive/folders/1F8PnLDto77jWNNTvXChJH-DefKO3Z6Gp) |
| Results and checkpoints | [User-designated results folder](https://drive.google.com/drive/folders/1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf?usp=sharing) |
| Data folder ID | `1F8PnLDto77jWNNTvXChJH-DefKO3Z6Gp` |
| Result folder ID | `1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf` |

The input folder was previously verified restricted. The result folder was initially publicly link-readable; the user explicitly requested restricted storage. On2026-11-30 at17:06UTC, a fresh Drive API check verified **only the owner permission, no public-link permission, and permission to add children**. Recheck on the actual instance before uploading participant predictions or checkpoints: replay checkpoints contain training records and matched transcripts. Do not infer sharing from `?usp=sharing`. A folder path/root setting in rclone is an operational guard, not a narrower Google OAuth grant.

## 1. Connect to the existing instance and clone

Use the exact SSH host, username and port from this instance's Vast.ai **Connect/SSH** control. A local-machine SSH key for entering Vast.ai and a key for the instance to access GitHub are separate credentials. Keep private keys on their intended machine. See the [Vast.ai instance guide](https://github.com/vast-ai/docs/blob/main/guides/instances/manage-instances.mdx).

Inspect the instance's documented persistent mount rather than assuming `/workspace` exists. Work under that mount, use a persistent terminal such as tmux, and record the actual location in the campaign manifest. Do not stop or destroy the instance as an automatic cleanup step.

If GitHub access already works, reuse it. Otherwise, generate a dedicated key on the instance without overwriting an existing file:

```bash
umask 077
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
if [ ! -e "$HOME/.ssh/ccspeech_github" ] && [ ! -e "$HOME/.ssh/ccspeech_github.pub" ]; then
  ssh-keygen -t ed25519 -f "$HOME/.ssh/ccspeech_github" -C "ccspeech-vast"
else
  printf '%s\n' 'Existing key path found; inspect and reuse it without overwriting.'
fi
cat "$HOME/.ssh/ccspeech_github.pub"
```

The user registers **only the public key** as a repository deploy key or an authorized account key. Read access is sufficient to clone. The project authorizes code fixes/commit/push, so use a write-enabled key for this specific repository if the instance will push those changes. Do not paste the private key into a chat or ask the user to do so. Set `GIT_SSH_COMMAND` to select this key if it is not the account's default identity:

```bash
export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/ccspeech_github -o IdentitiesOnly=yes"
ssh -i "$HOME/.ssh/ccspeech_github" -o IdentitiesOnly=yes -T git@github.com
```

On the first connection, verify the displayed host fingerprint against [GitHub's published fingerprints](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints). Do not disable host verification. GitHub's successful authentication test may still return a nonzero exit status because it provides no interactive shell. Follow the [official key setup instructions](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent) if a passphrase or ssh-agent setup is needed.

From the persistent workspace:

```bash
git clone git@github.com:EdChang716/continual-cognitive-speech.git
cd continual-cognitive-speech
git status --short
git rev-parse HEAD
```

If the checkout already exists, inspect and reuse it without overwriting uncommitted work. Record and pin the actual commit used for training. A resumed campaign must use its recorded commit/protocol, not silently advance to the newest main branch.

## 2. Authorize rclone without exposing credentials

Install rclone from its [official installation instructions](https://rclone.org/install/) or a trusted system package source. Record `rclone version`. Configure two explicitly named remotes:

```bash
rclone config
```

- `cl_data`: Google Drive with `drive.readonly` scope; root folder is the input folder ID above.
- `cl_results`: Google Drive with read/write `drive` scope; root folder is the result folder ID above. A read-only token cannot upload. The narrower `drive.file` scope normally cannot see an existing browser-created destination folder, so do not assume it works for this folder.

Use an existing valid user OAuth client if available, or follow rclone's current instructions for creating one. In headless configuration, answer **No** when asked whether to open a browser. Run the exact `rclone authorize ...` command that the instance prints on the user's browser-equipped machine, preferably using the same rclone version. Paste the returned authorization response directly into the waiting instance terminal. The agent must not capture or repeat that response in a transcript, logfile, Git commit or result archive. This is the human sign-in step; the agent cannot complete it by guessing credentials. See [Drive scopes and root folders](https://rclone.org/drive/) and [headless authorization](https://rclone.org/remote_setup/).

Keep the rclone config outside the repository and outside every backup payload, readable only by the account that runs the queue. Do not run `rclone config show`/`dump`, shell tracing (`set -x`), or environment dumps in captured logs. If an already authorized remote is used instead, explicitly substitute its name in all commands; never change the account's default remote to make these examples work.

Confirm folder access using the pinned roots, without listing unrelated Drive folders:

```bash
rclone lsf cl_data: --max-depth 1 \
  --drive-root-folder-id 1F8PnLDto77jWNNTvXChJH-DefKO3Z6Gp
rclone lsf cl_results: --max-depth 1 \
  --drive-root-folder-id 1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf
```

Before training, perform a small nonclinical upload/download verification in a unique campaign `setup/` subdirectory. Confirm the expected account and destination, nonzero write failure handling, and the remote verification receipt. A successful directory listing alone is not a write test.

## 3. Restore only the frozen speech input release

After installing this repository's dependencies, run:

```bash
bash scripts/download_from_drive.sh cl_data 4 speech_v4
python scripts/restore_data.py --release 4 --dataset speech_v4
python -m ccspeech preflight --config configs/experiments/speech_v4_preflight.json
```

`configs/data/release_v4.json` is the integrity authority for `speech_data_v4.zip`; use its exact SHA256 rather than a copied hash from an older handoff. Confirm that this release has been published and verify the downloaded archive and members. These setup instructions do not themselves establish upload verification.

The standalone v4 preflight checks inputs. Run preflight again with an actual generated research config before training, explicitly selecting `processed/speech_v4` and the new manifest hashes/counts. The active planning identity is `speech_vast_v2_20261130_r4`; this data revision leaves the operational revision 3 storage policy unchanged. Inputs remain TAUKADIAL audio with matched transcripts, maximum 30-second windows and 27-second stride. V4 removes only terminal windows under 15 seconds after an earlier window, preserving short whole recordings. It has 575 train, 170 validation and 263 test windows; participant splits and source ASR remain unchanged. Do not download review data, rerun ASR, replace audio with Chou/Delaware recordings, or inspect locked test labels during setup. See [data access](data_access.md) and [speech v4](speech_preprocessing_v4.md). Preserve historical v3 archives and results under their original identities.

## 4. Upload boundaries and ownership

Uploads are more frequent than one per completed method: a method has both directions and three seeds, so waiting for all six runs risks avoidable loss.

| Boundary | Required retained artifact | Queue behavior |
|---|---|---|
| Setup completed | Commit/protocol, environment, pinned parameter plan, input integrity report | Verify cloud write/read before first research run |
| Each source model completed | Source `best.pt`, resumable `last.pt`, validation, training config, completion metadata and source hash | Verify backup before branching methods from that source |
| Each local resumable checkpoint boundary | Atomic current resume state and the associated selected-model identity | Save locally; do not enqueue another full cloud copy at every epoch by default |
| Scheduled remote resume boundary | Consistent resume state, selected-model state or verified reference, progress manifest | Snapshot while producer is quiescent; upload on the measured, recorded cadence below |
| Each order/seed adaptation run completed | Selected checkpoint, final resume state, validation predictions/metrics, training costs and logs | Upload and verify before marking that run safely backed up |
| Each method's required runs completed | Immutable group summary with the six run IDs and six verified receipts | Mark group complete only when every required run is verified |
| Each selection and final evaluation completed | Frozen selection evidence, complete result tables and participant uncertainty estimates | Upload immediately; no new setting selection after opening test reports |

Store the six source models once, then reference their hashes from dependent runs. Do not duplicate the same source checkpoint inside every target result bundle. A different replay capacity should reference the same source **weights** and its separately versioned memory construction, once the common-source refactor has been implemented and tested. Backup commands alone do not implement that refactor.

The current training engine atomically writes individual checkpoint files by replacing `.part` files. That prevents a half-written final file; it does **not** make a whole directory a transactional snapshot. A backup hook must execute after the checkpoint transaction at a controlled boundary, or snapshot a completed/non-writing run. Copying `last.pt` and `best.pt` while training independently replaces them can produce an inconsistent pair. Exclude `.part` and lock files; never rely on a periodic `rclone copy runs/` of the live tree as a resumable snapshot.

For efficiency, freeze the local snapshot quickly and use **one background upload worker and at most one pending immutable snapshot, including an in-flight upload**. The GPU may continue already admitted work only while its next atomic checkpoint and temporary files fit above the free-space reserve. Do not create a second copied snapshot or compressed archive while the first is pending. Wait at the next safe checkpoint boundary when a required snapshot cannot be queued; retain the last consistent local resume state. Stop admitting new runs if an upload fails, verification is incomplete, or pending work would exhaust storage. Retry the transfer without retraining. Source fan-out and method-completion barriers require verified backups. Never delete the sole copy of an artifact to make room.

Set a distinct local-save cadence and remote-resume cadence before research starts. Local saves remain frequent at consistent training boundaries. Choose the remote interval from measured checkpoint size, upload time, expected daily bytes and acceptable lost work on host failure; persist those values and the resulting maximum recovery gap in the operational manifest. Completed sources, completed runs and final evaluation artifacts are always uploaded immediately at the next available backup slot, irrespective of that interval. A short run can use its completed-run backup instead of an extra periodic copy. Do not interpret this as permission to omit resumable cloud protection from long runs.

Measure the actual Drive account's free storage and applicable transfer quotas without exposing credentials. For example, [Google documents a 750 GB daily upload limit for Google Workspace users](https://developers.google.com/workspace/drive/api/guides/quotas); do not assume the account type or that replacing an old file avoids byte quotas. A full-FT selected checkpoint plus resume checkpoint is estimated at about 12.4 GB, so uploading a fresh pair at every epoch can multiply traffic far beyond the final results. Keep a rolling uploaded-byte ledger, deduplicate unchanged files as specified below, and pause admission when required backups cannot complete within the transfer budget or campaign deadline. Log any operational cadence revision; do not silently weaken backups or reset the clock.

The runtime hook/snapshot writer must be implemented and tested before this schedule is launched. It should use the following contract:

1. Generate one persistent campaign ID and retain it across resume. Identify snapshots by run/config hash, stage, checkpoint step, and an immutable snapshot ID. Do not generate a new campaign on every continuation.
2. Freeze a consistent payload under ignored `runs/backups/staging/<snapshot-id>/payload/`; preserve repository-relative run/source paths. Refuse symlinks, `.part` files, mutable active directories, and attempts to include credentials or the entire workspace.
3. Include `manifest.json`: campaign/snapshot ID, Git commit, protocol and config hashes, data release/hash, seed/order/method/scope/capacity, source checkpoint hash, epoch/next-batch cursor, completion status, file paths/sizes/SHA256, parent source dependency, and creation time. Add `SHA256SUMS` for materialized payload files. Final-test evidence and validation evidence must remain labeled separately. An unchanged file may instead reference its path and SHA256 in an earlier verified immutable snapshot of this campaign. Verify the complete, acyclic dependency chain before publication; references do not make missing files optional. Upload common source weights only once and reference them from branches.
4. Copy the immutable payload, verify cloud hashes, then upload a `VERIFIED.json` receipt **last**. A directory without the receipt is incomplete. Treat interrupted uploads as retryable, not as a reason to rerun training.
5. Keep the upload receipt, manifest hash and dependency snapshot IDs in a private local/remote campaign ledger. Track training completion, evaluation completion, backup verification and local file residency separately. Repeated calls for the same immutable snapshot must be idempotent. Conflicting contents at the same remote path must fail rather than overwrite.

### Local retention on a 200 GB instance

The working set, not the sum of every experiment's outputs, must fit locally. Use the following explicit policy only after the upload, integrity and restore tests pass:

| Artifact | Local retention |
|---|---|
| Frozen speech inputs, pinned model cache and environment | Retain; these are reused throughout the campaign |
| Six source `best.pt` files and **all four initial memory states per source** | Pin locally for branch reuse; selected weights total approximately 19 GB before small memory/metadata files |
| Completed source `last.pt` | Eligible for local eviction after its complete source archive is verified; retain the selected weights and memory states |
| Active run's latest `last.pt`, `best.pt` and current state | Retain while training or required local evaluation is active; never evict the active resume state |
| Completed target/joint selected and resume checkpoints | Eligible after required immediate validation/inference artifacts are saved and the complete run archive is verified; restore later for final evaluation |
| Pending upload snapshot | Retain until verification and receipt publication succeed; one snapshot at a time |
| Configurations, manifests, `result.json`, metrics, logs, selection evidence and receipts | Retain locally and in Drive; preserve training/evaluation status even when weights are archived |

Keep at least **40 GiB free**, or a larger measured reserve sufficient for the next atomic checkpoint replacement, snapshot staging and restore operation. Admission must project peak bytes, including `.part` files and temporary CPU-to-disk saves; checking only current free space is insufficient. The planning estimate for a single-GPU working set including reserves is approximately 100–155 GB, not a tested capacity guarantee. Avoid making an additional compressed archive beside a copied snapshot unless the measured peak budget permits it.

Local eviction is a narrow operation on an explicit list of inactive checkpoint/staging files inside this campaign. Under a run/retention lock, verify the completed upload receipt, snapshot manifest identity, every required cloud file/reference and that no worker currently needs those files. Persist the archive locator and file hashes in the ledger before unlinking eligible local copies; record the eviction result idempotently afterward. Refuse symlinks, paths outside the campaign, active checkpoints, pinned source artifacts, unverified snapshots and any remote deletion. The input data and another project's files are outside this policy.

Do not infer that a run needs training because `best.pt` or `last.pt` is absent locally. An archived completed run keeps its original completion identity and evidence. Resolve and verify its remote archive when inference or continuation needs a file; an inaccessible archive is a recovery blocker, not authorization to retrain a completed seed. Keep all remote results and snapshot dependencies for the campaign; this revision authorizes cleanup of verified **local copies only**, not pruning Drive history.

## 5. Concrete upload and verification commands

The following is the transfer sequence for an already frozen snapshot, **not** a command to snapshot live training. Set the three values to the actual validated campaign ID, snapshot ID and local snapshot directory. They must be retained in the campaign ledger; the directory contains `payload/` and an upload-only `control/` directory. These commands check materialized payload files. If the manifest deduplicates unchanged files by reference, the implementation must additionally verify the referenced manifests, receipts and files before publishing this snapshot's receipt; these commands alone do not implement dependency verification or local eviction.

```bash
set -euo pipefail
: "${SPEECH_CAMPAIGN_ID:?Set the persisted campaign ID}"
: "${SPEECH_SNAPSHOT_ID:?Set the immutable snapshot ID}"
: "${SPEECH_SNAPSHOT_DIR:?Set the frozen local snapshot directory}"
SPEECH_REMOTE_PATH="cl_results:continual-cognitive-speech/${SPEECH_CAMPAIGN_ID}/snapshots/${SPEECH_SNAPSHOT_ID}"
test -f "$SPEECH_SNAPSHOT_DIR/payload/manifest.json"
test -f "$SPEECH_SNAPSHOT_DIR/payload/SHA256SUMS"
mkdir -p "$SPEECH_SNAPSHOT_DIR/control"

rclone copy "$SPEECH_SNAPSHOT_DIR/payload" "$SPEECH_REMOTE_PATH/payload" \
  --drive-root-folder-id 1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf \
  --immutable --checksum --transfers 2 --checkers 4 \
  --retries 5 --retries-sleep 10s \
  --log-file "$SPEECH_SNAPSHOT_DIR/control/upload.log" --log-level INFO

rclone check "$SPEECH_SNAPSHOT_DIR/payload" "$SPEECH_REMOTE_PATH/payload" \
  --drive-root-folder-id 1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf \
  --one-way --checkers 4 \
  --combined "$SPEECH_SNAPSHOT_DIR/control/check.txt"
```

Use `copy`, not `sync`, `move` or `purge`: [copy preserves extra destination files](https://rclone.org/commands/rclone_copy/). [Check compares matching sizes and available hashes without changing the files](https://rclone.org/commands/rclone_check/). For ordinary checkpoint/JSON files in Google Drive this uses Drive's stored hash; it is not an independent remote SHA256 calculation. Keep local SHA256 manifests for restoration. Do not accept `--size-only` as the final integrity check. If hashes are unavailable, use `rclone check --download` or explicitly download and verify; do not silently call a size comparison checksum verification.

Only after both commands succeed, create a deterministic `control/VERIFIED.json` containing the snapshot ID, manifest SHA256, verification type (`rclone size+common-hash`, or actual downloaded SHA256), and relative source dependencies. Persist it once so retries do not rewrite a timestamp. Then upload it last:

```bash
test -f "$SPEECH_SNAPSHOT_DIR/control/VERIFIED.json"
rclone copyto "$SPEECH_SNAPSHOT_DIR/control/VERIFIED.json" \
  "$SPEECH_REMOTE_PATH/VERIFIED.json" \
  --drive-root-folder-id 1yyABhPdYVpq1IeAAAVbW46aiykfgDWGf \
  --immutable --checksum
```

Inspect upload exit codes and verification output. The marker's existence is only a completion claim; restore still validates the manifest and all downloaded SHA256 values. Do not upload secrets, OAuth responses, `.ssh/`, rclone config, a raw environment dump, the Hugging Face cache, or another copy of the input dataset. Logs and file names can themselves be sensitive, so include them only within the verified restricted destination.

## 6. Restore and resume on a replacement instance

1. Clone the recorded commit and restore the same frozen data release. Reauthorize private Drive access on the replacement host as needed; credentials are intentionally absent from backups.
2. Retrieve a snapshot with `VERIFIED.json` and resolve its complete referenced-file/source dependency chain. Check the free-space reserve before downloading only the files needed for the requested operation into a clean staging directory. Verify receipt→manifest identity and every materialized file's SHA256, including files restored through references. Do not overlay mismatching existing run files.
3. Restore the preserved relative `runs/`/source paths under the same campaign output root. The target may depend on `_source/<hash>/best.pt`; a target checkpoint alone is not necessarily sufficient for the existing final-test path.
4. For a completed run, preserve `result.json` and its ledger completion identity and skip global retraining. Final evaluation normally restores the selected checkpoint, its matching TRAIN memory, config and source dependencies; it need not download every historical optimizer checkpoint. For an interrupted run, use the original config and `--resume`; `last.pt` contains optimizer, RNG, cursor, memory and other resume state, while `best.pt` is selected model state. One cannot substitute for the other. A completed training run with pending local-inference/final-test work resumes that evaluation only.
5. Verify source weight/config/data hashes before reusing a checkpoint across methods. A source language, architecture, preprocessing or source optimization change invalidates that reuse. Record any hardware/software change; do not assume old timing estimates remain valid.
6. Resume pending uploads before launching new expensive work. Report unverified snapshots explicitly. Before the instance is stopped by the user, finish pending backups and test restoration of at least one representative source and target checkpoint into a separate directory.

The v2 runner publishes the ledger, original session/deadline, resolved protocol and small control artifacts through immutable control states and an append-only verified pointer. `control/pending_control.json` records an unfinished publication before the checkpoint archive or final-test lock can advance. An upload or pointer-verification failure keeps this intent across process restarts and blocks admission until recovery succeeds. Source/run backup barriers include this control acknowledgment; local checkpoint and staging cleanup waits for it. The `control_state_pending` status field makes an outstanding acknowledgment visible.

Use the v2 `bootstrap` command to recover into a fresh campaign root. It verifies control files and snapshot receipts, restores local `VERIFIED.json` files needed for reporting, and installs the original ledger last. If Drive contains a verified snapshot missing from the latest control ledger, bootstrap stops so completed work cannot be silently scheduled again. A damaged newest control pointer also blocks recovery; falling back to an older pointer could erase completion records or reopen the test gate. Recover the missing control generation from a surviving instance or investigate the archive before resuming. These checks use read/copy operations and never remove remote history.

Before the first locked-test-label read, final evaluation persists `final_test_opened` and synchronously verifies its control-state publication. A failed publication exposes no labels; retrying publishes the lock even if it is already set locally. Fresh-root recovery preserves that lock and the original deadline, so training and validation-based selection remain disabled after final-test access.

Preserve successful artifacts and all required dependencies in Drive for the full campaign. Revision 3 permits only the verified local-copy eviction policy above. Its implementation and tests must pass before enabling cleanup; no files are deleted merely by updating this document.

## Verification status of this document

Prepared locally on2026-11-30 and updated to operational revision 3 for the single-GPU working-cache plan. Existing project data restore and atomic-save code were inspected; local rclone v1.75.1 and an existing `cl_drive` remote were available. The authorized Drive token was used internally for a targeted folder-permission check without displaying it. Result-folder read access, owner-only restricted permission and upload capability were verified. The new upload/retention hooks and GPU research training have **not** been tested by this documentation update. Keep actual instance setup evidence in the private campaign ledger. Any local planning-bundle upload verifies only that bundle, not future checkpoint backups; repeat the setup checks on the instance.
