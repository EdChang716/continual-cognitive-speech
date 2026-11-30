"""Derive speech v4 by filtering short final windows from the verified v3 release.

The 30-second window / 27-second stride, ASR matching, participant splits, and
quarantine decisions are unchanged. Retained WAVs are copied byte-for-byte.
Whole recordings shorter than 15 seconds are preserved by default; dropping
them requires an explicit policy. No model or locked test diagnosis is loaded.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

from .speech import (
    SAMPLE_RATE, STRIDE_SECONDS, WINDOW_SECONDS, json_bytes, load_jsonl,
    load_recording_splits, stable_write, window_bounds,
)
from .speech_v3 import _write_csv, _write_jsonl
from .taukadial import safe_member_path, sha256_file

VERSION = "speech_v4"
PARENT_VERSION = "speech_v3"
MIN_TAIL_SECONDS = 15
SPLITS = ("train", "validation", "test")
SHORT_RECORDING_POLICIES = ("preserve", "drop")
_TEST_LABEL_FIELDS = {"label", "labels", "diagnosis", "diagnostic_label", "groundtruth", "mmse", "moca"}


def _read_manifest(path: Path, split: str) -> tuple[list[str], list[dict]]:
    # Access fieldnames before iterating data rows. An accidentally substituted
    # diagnosis-bearing test CSV is rejected without reading its data records.
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)):
            raise ValueError("Missing or duplicate manifest columns")
        if split == "test" and _TEST_LABEL_FIELDS.intersection(key.lower() for key in fields):
            raise ValueError("Test manifest must not contain labels or diagnoses")
        return fields, list(reader)


def _csv_value(value: object) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return "" if value is None else str(value)


def _samples(value: object) -> int:
    seconds = float(value)
    if not math.isfinite(seconds) or abs(seconds * SAMPLE_RATE - round(seconds * SAMPLE_RATE)) > 1e-5:
        raise ValueError("Window timestamp is not on the 16 kHz sample grid")
    return round(seconds * SAMPLE_RATE)


def _counts(rows: list[dict]) -> dict:
    return {split: {
        "segments": sum(row["split"] == split for row in rows),
        "language_segments": dict(sorted(Counter(row["language"] for row in rows if row["split"] == split).items())),
        "recordings": len({row["recording_id"] for row in rows if row["split"] == split}),
        "participants": len({row["participant_id"] for row in rows if row["split"] == split}),
    } for split in SPLITS}


def prepare_windows_v4(data_root: Path, *, short_recording_policy: str = "preserve") -> dict:
    """Filter verified v3 model windows, preserving v3 and refusing conflicts.

    Only a final window after an earlier window is a *tail*. The explicit
    ``drop`` policy additionally excludes whole recordings below 15 seconds.
    Decisions depend only on sample counts, never transcript content or labels.
    The parent release can be rebuilt from its portable ``sources/speech_v3``
    with ``prepare_windows_v3``; retaining its duplicate WAVs in a v4 bundle is
    unnecessary.
    """
    import soundfile as sf

    if short_recording_policy not in SHORT_RECORDING_POLICIES:
        raise ValueError("short_recording_policy must be preserve or drop")
    data_root = data_root.resolve()
    parent = data_root / "processed" / PARENT_VERSION
    output = data_root / "processed" / VERSION
    reports = data_root / "reports" / VERSION
    source_output = data_root / "sources" / VERSION
    # Both test manifests have an explicit header gate before any row parsing.
    fields, csv_rows = {}, {}
    fields["test"], csv_rows["test"] = _read_manifest(parent / "test.csv", "test")
    _read_manifest(data_root / "processed/taukadial/test.csv", "test")
    for split in ("train", "validation"):
        fields[split], csv_rows[split] = _read_manifest(parent / f"{split}.csv", split)
    recordings, split_hashes = load_recording_splits(data_root)
    parent_audit_path = data_root / "reports" / PARENT_VERSION / "audit.json"
    parent_audit = json.loads(parent_audit_path.read_text(encoding="utf-8"))
    if (parent_audit.get("dataset_version") != PARENT_VERSION or not parent_audit.get("complete")
            or parent_audit.get("window_seconds") != WINDOW_SECONDS
            or parent_audit.get("stride_seconds") != STRIDE_SECONDS
            or parent_audit.get("min_tail_seconds") != 0
            or not parent_audit.get("checks", {}).get("test_labels_not_read_or_exported")):
        raise ValueError("A complete all-tail v3 release with label-safe test inputs is required")
    if parent_audit.get("split_manifest_sha256") != split_hashes:
        raise ValueError("Original participant split manifests differ from the v3 audit")
    parent_hash_path = data_root / "reports" / PARENT_VERSION / "file_hashes.json"
    parent_hashes = json.loads(parent_hash_path.read_text(encoding="utf-8"))

    def verify_parent_file(path: Path) -> str:
        relative = path.relative_to(data_root).as_posix()
        digest = sha256_file(path)
        if parent_hashes.get(relative) != digest:
            raise ValueError("Parent v3 file hash mismatch")
        return digest

    input_hashes = {}
    source_prefix = "sources/speech_v3/"
    expected_sources = {name for name in parent_hashes if name.startswith(source_prefix)}
    source_root = data_root / "sources" / PARENT_VERSION
    actual_sources = {path.relative_to(data_root).as_posix() for path in source_root.rglob("*") if path.is_file()}
    if not expected_sources or actual_sources != expected_sources:
        raise ValueError("Parent portable source inventory differs from its hash manifest")
    # The portable v4 bundle carries these exact upstream records and candidate
    # WAVs, so verify all of them, not only the model-facing window copies.
    verified_source_hashes = {
        name: verify_parent_file(safe_member_path(name, data_root)) for name in sorted(expected_sources)
    }
    for path in [*(parent / f"{split}.csv" for split in SPLITS),
                 parent / "segments.jsonl", parent / "quarantined_recordings.jsonl",
                 data_root / "sources/speech_v3/manifest.jsonl", data_root / "sources/speech_v3/provenance.json"]:
        input_hashes[path.relative_to(data_root).as_posix()] = verify_parent_file(path)
    details = load_jsonl(parent / "segments.jsonl")
    quarantined = load_jsonl(parent / "quarantined_recordings.jsonl")
    if len(details) != parent_audit.get("retained_segments") or len(quarantined) != parent_audit.get("quarantined_recordings"):
        raise ValueError("Parent release counts disagree with its audit")
    by_id = {row["segment_id"]: row for row in details}
    if len(by_id) != len(details):
        raise ValueError("Duplicate parent segment identity")
    seen, groups, hash_splits = set(), defaultdict(list), {}
    for split in SPLITS:
        for row in csv_rows[split]:
            sid = row["segment_id"]
            detail = by_id.get(sid)
            if sid in seen or detail is None:
                raise ValueError("Parent CSV and segment identities disagree")
            seen.add(sid)
            if any(row.get(key) != _csv_value(detail.get(key)) for key in fields[split]):
                raise ValueError("Parent CSV and segment metadata disagree")
            if detail.get("split") != split or detail.get("dataset_version") != PARENT_VERSION:
                raise ValueError("Parent segment version or split mismatch")
            if split == "test" and _TEST_LABEL_FIELDS.intersection(key.lower() for key in detail):
                raise ValueError("Parent test segment must not contain labels or diagnoses")
            known = recordings.get(detail["recording_id"])
            if known is None or any(detail.get(key) != known.get(key) for key in ("participant_id", "language", "split")):
                raise ValueError("Parent window differs from its original participant split")
            if detail.get("eligibility") != "participant_candidate":
                raise ValueError("Quarantined source found in primary windows")
            if split != "test" and detail.get("label") != known["label"]:
                raise ValueError("Parent training/validation label mismatch")
            if detail.get("sample_rate") != SAMPLE_RATE or detail.get("channels") != 1:
                raise ValueError("Parent window must be 16 kHz mono")
            start, end = _samples(detail["start_seconds"]), _samples(detail["end_seconds"])
            if not 0 <= start < end or end - start != detail.get("num_samples") or end - start != _samples(detail["duration_seconds"]):
                raise ValueError("Parent window timing/sample count mismatch")
            if not isinstance(detail.get("matched_transcript"), str) or not isinstance(detail.get("quality_flags"), list):
                raise ValueError("Parent transcript/quality metadata are invalid")
            if detail["sha256"] in hash_splits and hash_splits[detail["sha256"]] != split:
                raise ValueError("Byte-identical audio occurs across partitions")
            hash_splits[detail["sha256"]] = split
            groups[detail["recording_id"]].append(detail)
    if seen != set(by_id):
        raise ValueError("Parent segments are missing from CSV manifests")
    quarantine_ids = {row["recording_id"] for row in quarantined}
    if len(quarantine_ids) != len(quarantined) or quarantine_ids.intersection(groups):
        raise ValueError("Parent quarantine/primary recording identities overlap")
    if set(recordings) != set(groups) | quarantine_ids:
        raise ValueError("Parent release does not account for every original recording")
    for row in quarantined:
        known = recordings[row["recording_id"]]
        if (row.get("eligibility") != "quarantined" or not row.get("exclusion_reasons")
                or any(row.get(key) != known[key] for key in ("participant_id", "language", "split"))):
            raise ValueError("Invalid parent quarantine metadata")

    retained, dropped, operations = [], [], []
    for rid in sorted(groups):
        windows = sorted(groups[rid], key=lambda row: row["start_seconds"])
        bounds = [(_samples(row["start_seconds"]), _samples(row["end_seconds"])) for row in windows]
        if bounds != window_bounds(bounds[-1][1], min_tail_seconds=0)[0]:
            raise ValueError("Parent recording does not follow the complete 30/27 window grid")
        for index, row in enumerate(windows):
            short = row["num_samples"] < MIN_TAIL_SECONDS * SAMPLE_RATE
            reason = ("short_final_tail" if short and index > 0 else
                      "short_whole_recording" if short and short_recording_policy == "drop" else None)
            audio = safe_member_path(row["audio_path"], data_root)
            if not audio.is_relative_to(parent / "audio"):
                raise ValueError("Parent audio path is outside the v3 window directory")
            digest = verify_parent_file(audio)
            if digest != row["sha256"]:
                raise ValueError("Parent WAV hash differs from its segment manifest")
            info = sf.info(audio)
            if (info.samplerate != SAMPLE_RATE or info.channels != 1 or info.subtype != "PCM_16"
                    or info.frames != row["num_samples"]):
                raise ValueError("Parent WAV metadata differ from its segment manifest")
            if reason:
                dropped.append({key: row[key] for key in (
                    "segment_id", "recording_id", "participant_id", "language", "split", "audio_path",
                    "start_seconds", "end_seconds", "duration_seconds", "num_samples", "sha256", "quality_flags")}
                    | {"reason": reason, "parent_dataset_version": PARENT_VERSION})
                continue
            old_id = row["segment_id"]
            if old_id != f"{rid}-v3-seg{index:03d}":
                raise ValueError("Unexpected parent segment naming/index")
            sid = f"{rid}-v4-seg{index:03d}"
            destination = safe_member_path(f"audio/{row['split']}/{sid}.wav", output)
            updated = {**row, "segment_id": sid, "parent_segment_id": old_id,
                       "dataset_version": VERSION, "audio_path": destination.relative_to(data_root).as_posix()}
            if short:
                updated["quality_flags"] = sorted(set(row["quality_flags"] + ["short_recording_retained_v4"]))
            retained.append(updated)
            operations.append((audio, destination, digest))
    if not retained:
        raise ValueError("Window policy leaves no eligible model inputs")
    expected = {destination for _, destination, _ in operations}
    actual = set((output / "audio").rglob("*.wav"))
    if actual - expected:
        raise ValueError("Unexpected stale v4 audio; choose a new version directory")
    provenance = {
        "schema_version": 4, "dataset_version": VERSION, "parent_dataset_version": PARENT_VERSION,
        "derivation": "timing_only_filter_of_verified_v3_windows_byte_identical_retained_wavs",
        "window_seconds": WINDOW_SECONDS, "stride_seconds": STRIDE_SECONDS,
        "min_tail_seconds": MIN_TAIL_SECONDS, "short_recording_policy": short_recording_policy,
        "parent_audit_sha256": sha256_file(parent_audit_path),
        "parent_file_hash_manifest_sha256": sha256_file(parent_hash_path),
        "parent_metadata_sha256": input_hashes, "split_manifest_sha256": split_hashes,
        "regeneration_commands": [
            "python -m ccspeech.data.speech_v3 prepare --data-root DATA_ROOT",
            f"python -m ccspeech.data.speech_v4 prepare --data-root DATA_ROOT --short-recording-policy {short_recording_policy}",
        ],
        "asr_rerun": False, "transcript_rematching": False, "test_labels_read": False,
    }
    # Refuse a different policy before writing any WAV into an existing release.
    stable_write(source_output / "provenance.json", json_bytes(provenance))
    for audio, destination, digest in operations:
        content = audio.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Parent WAV changed during export")
        stable_write(destination, content)
    for split in SPLITS:
        names = fields[split] + ["parent_segment_id"]
        rows = [{key: row[key] for key in names} for row in retained if row["split"] == split]
        _write_csv(output / f"{split}.csv", rows, names)
    _write_jsonl(output / "segments.jsonl", retained)
    # Preserve the original quarantine including review evidence without
    # promoting any source or changing its provenance paths.
    stable_write(output / "quarantined_recordings.jsonl", (parent / "quarantined_recordings.jsonl").read_bytes())
    _write_jsonl(reports / "dropped_windows.jsonl", dropped)
    parent_recordings, retained_recordings = set(groups), {row["recording_id"] for row in retained}
    participants = {row["participant_id"] for row in recordings.values()}
    retained_participants = {row["participant_id"] for row in retained}
    report = {
        **provenance, "complete": True, "source_recordings": len(recordings), "source_participants": len(participants),
        "parent_segments": len(details), "retained_segments": len(retained), "dropped_segments": len(dropped),
        "dropped_final_tails": sum(row["reason"] == "short_final_tail" for row in dropped),
        "dropped_whole_recordings": sum(row["reason"] == "short_whole_recording" for row in dropped),
        "retained_short_whole_recordings": sum(row["num_samples"] < MIN_TAIL_SECONDS * SAMPLE_RATE for row in retained),
        "retained_recordings": len(retained_recordings), "retained_participants": len(retained_participants),
        "quarantined_recordings": len(quarantined),
        "recordings_excluded_by_window_policy": sorted(parent_recordings - retained_recordings),
        "recordings_without_eligible_audio": sorted(set(recordings) - retained_recordings),
        "participants_without_eligible_audio": sorted(participants - retained_participants),
        "participant_coverage_complete": participants == retained_participants,
        "split_counts": _counts(retained), "dropped_split_counts": _counts(dropped),
        "all_splits_have_eligible_input": all(any(row["split"] == split for row in retained) for split in SPLITS),
        "segment_hours_including_overlap": sum(row["num_samples"] for row in retained) / SAMPLE_RATE / 3600,
        "short_segments_under_15s": sum(row["num_samples"] < MIN_TAIL_SECONDS * SAMPLE_RATE for row in retained),
        "empty_matched_transcripts": sum(not row["matched_transcript"] for row in retained),
        "quality_flag_segment_counts": dict(Counter(flag for row in retained for flag in row["quality_flags"])),
        "speaker_condition": "participant_candidates", "manual_speaker_purity_verified": False,
        "source_provenance": parent_audit.get("source_provenance"),
        "checks": {"test_labels_not_read_or_exported": True, "participant_disjointness": True,
                   "retained_wavs_byte_identical_to_v3": True, "parent_wav_hashes_and_metadata": True,
                   "complete_parent_portable_sources_verified": True,
                   "quarantined_sources_in_primary_windows": 0, "cross_split_byte_duplicates": 0,
                   "parent_version_preserved": True, "window_decisions_use_only_timing": True},
    }
    stable_write(reports / "audit.json", json_bytes(report))
    checksums = dict(verified_source_hashes)
    checksums.update({path.relative_to(data_root).as_posix(): sha256_file(path)
                      for folder in (source_output, output)
                      for path in sorted(folder.rglob("*")) if path.is_file()})
    checksums[(reports / "dropped_windows.jsonl").relative_to(data_root).as_posix()] = sha256_file(reports / "dropped_windows.jsonl")
    stable_write(reports / "file_hashes.json", json_bytes(checksums))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--data-root", type=Path, default=Path("data"))
    prepare.add_argument("--short-recording-policy", choices=SHORT_RECORDING_POLICIES, default="preserve")
    args = parser.parse_args()
    report = prepare_windows_v4(args.data_root, short_recording_policy=args.short_recording_policy)
    # CLI output is aggregate-only; participant identities remain in private data.
    print(json.dumps({key: report[key] for key in (
        "dataset_version", "short_recording_policy", "parent_segments", "retained_segments", "dropped_segments",
        "dropped_final_tails", "dropped_whole_recordings", "retained_short_whole_recordings",
        "retained_recordings", "retained_participants", "quarantined_recordings", "split_counts",
        "dropped_split_counts", "empty_matched_transcripts", "checks")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
