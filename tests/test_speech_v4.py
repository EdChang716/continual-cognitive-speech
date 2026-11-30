"""Timing-only v4 filtering, immutable parent inputs, and held-out label safety."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ccspeech.data.speech_v3 import prepare_windows_v3
from ccspeech.data.speech_v4 import prepare_windows_v4


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def hashes(folder):
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.rglob("*") if path.is_file()}


@pytest.fixture
def parent_release(tmp_path):
    root = tmp_path / "data"
    source = root / "sources/speech_v3"
    (source / "audio").mkdir(parents=True)
    (source / "records").mkdir()
    rows, portable = {split: [] for split in ("train", "validation", "test")}, []
    examples = [
        ("train", "en", 14, "participant_candidate"),
        ("validation", "zh", 42, "participant_candidate"),  # Exact 15 s tail retained.
        ("test", "en", 60, "participant_candidate"),       # Final 6 s tail dropped.
        ("validation", "en", 31, "participant_candidate"), # Final 4 s tail dropped.
        ("train", "zh", 15, "participant_candidate"),      # Exact 15 s whole clip.
        ("train", "zh", .1, "participant_candidate"),      # Short whole clip policy.
        ("train", "en", 42, "quarantined"),
    ]
    for i, (split, language, seconds, eligibility) in enumerate(examples, 1):
        rid, pid = f"taukdial-{i:03d}-1", f"taukdial-{i:03d}"
        samples = np.random.default_rng(i).integers(-2000, 2000, round(seconds * 16000), dtype=np.int16)
        audio = source / f"audio/{rid}.wav"
        sf.write(audio, samples, 16000, subtype="PCM_16")
        digest = hashlib.sha256(audio.read_bytes()).hexdigest()
        known = {"recording_id": rid, "participant_id": pid, "language": language, "split": split,
                 "sha256": f"raw{i}", "audio_path": f"raw/{rid}.wav"}
        if split != "test":
            known["label"] = i % 2
        rows[split].append(known)
        item = {
            "recording_id": rid, "participant_id": pid, "language": language,
            "audio_path": f"audio/{rid}.wav", "sha256": digest, "original_wav_sha256": f"raw{i}",
            "num_samples": len(samples), "normalized_original_num_samples": len(samples),
            "time_map": [{"source_start": 0., "source_end": float(seconds),
                          "clean_start": 0., "clean_end": float(seconds)}],
            "words": [], "quality_flags": ["speaker_purity_not_manually_verified"],
            "extraction_condition": "test_participant_candidate", "eligibility": eligibility,
            "exclusion_reasons": ["unresolved_speaker_identity"] if eligibility == "quarantined" else [],
            "review_intervals": [],
        }
        (source / f"records/{rid}.json").write_text(json.dumps(item))
        portable.append({key: item[key] for key in (
            "recording_id", "participant_id", "language", "audio_path", "sha256", "original_wav_sha256", "eligibility")})
    for split in rows:
        write_csv(root / f"processed/taukadial/{split}.csv", rows[split])
    (source / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in portable))
    (source / "provenance.json").write_text(json.dumps({"schema_version": 3, "manual_speaker_purity_verified": False}))
    prepare_windows_v3(root)
    return root


def test_v4_default_drops_only_short_tails_preserves_parent_and_is_reproducible(parent_release):
    root = parent_release
    before = {name: hashes(root / name) for name in ("processed/speech_v3", "sources/speech_v3", "reports/speech_v3")}
    first = prepare_windows_v4(root)
    assert prepare_windows_v4(root) == first
    assert first["parent_segments"] == 10
    assert first["retained_segments"] == 8
    assert first["dropped_final_tails"] == 2
    assert first["dropped_whole_recordings"] == 0
    assert first["retained_short_whole_recordings"] == 2
    assert first["recordings_excluded_by_window_policy"] == []
    assert first["quarantined_recordings"] == 1
    assert first["dropped_split_counts"]["validation"]["language_segments"] == {"en": 1}
    assert first["dropped_split_counts"]["test"]["language_segments"] == {"en": 1}
    assert first["checks"]["test_labels_not_read_or_exported"]
    assert first["empty_matched_transcripts"] == 8  # Empty ASR never controls retention.
    for name, values in before.items():
        assert hashes(root / name) == values
    for split in ("train", "validation", "test"):
        old = {row["segment_id"]: row for row in read_csv(root / f"processed/speech_v3/{split}.csv")}
        rows = read_csv(root / f"processed/speech_v4/{split}.csv")
        for row in rows:
            parent = old[row["parent_segment_id"]]
            assert (root / row["audio_path"]).read_bytes() == (root / parent["audio_path"]).read_bytes()
            assert row["dataset_version"] == "speech_v4"
            assert "-v4-seg" in row["segment_id"]
            for key in ("split", "participant_id", "recording_id", "matched_transcript", "sha256",
                        "original_time_pieces", "source_review_intervals", "start_seconds", "end_seconds"):
                assert row[key] == parent[key]
            assert ("label" in row) == (split != "test")
    validation = read_csv(root / "processed/speech_v4/validation.csv")
    assert [float(row["duration_seconds"]) for row in validation] == [30., 15., 30.]
    assert (root / "processed/speech_v4/quarantined_recordings.jsonl").read_bytes() == (
        root / "processed/speech_v3/quarantined_recordings.jsonl").read_bytes()
    dropped = [json.loads(line) for line in (root / "reports/speech_v4/dropped_windows.jsonl").read_text().splitlines()]
    assert all("matched_transcript" not in row and "label" not in row for row in dropped)
    assert str(root) not in (root / "sources/speech_v4/provenance.json").read_text()


def test_v4_drop_whole_short_recordings_explicitly_reports_coverage_change(parent_release):
    root = parent_release
    audit = prepare_windows_v4(root, short_recording_policy="drop")
    assert audit["retained_segments"] == 6
    assert audit["dropped_final_tails"] == 2
    assert audit["dropped_whole_recordings"] == 2
    assert audit["short_segments_under_15s"] == 0
    assert audit["recordings_excluded_by_window_policy"] == ["taukdial-001-1", "taukdial-006-1"]
    assert audit["participants_without_eligible_audio"] == ["taukdial-001", "taukdial-006", "taukdial-007"]
    assert [float(row["duration_seconds"]) for row in read_csv(root / "processed/speech_v4/train.csv")] == [15.]


@pytest.mark.parametrize("relative", ["processed/speech_v3/test.csv", "processed/taukadial/test.csv"])
def test_v4_rejects_test_label_header_before_iterating_rows(parent_release, monkeypatch, relative):
    path = parent_release / relative
    text = path.read_text().splitlines()
    path.write_text(text[0] + ",diagnosis\n" + "MUST_NOT_READ_DATA_ROW\n")
    original_next = csv.DictReader.__next__

    def guarded_next(reader):
        if "diagnosis" in (reader.fieldnames or []):
            raise AssertionError("Test data rows read before checking header")
        return original_next(reader)

    monkeypatch.setattr(csv.DictReader, "__next__", guarded_next)
    with pytest.raises(ValueError, match="must not contain labels"):
        prepare_windows_v4(parent_release)
    assert not (parent_release / "processed/speech_v4").exists()


def test_v4_does_not_open_locked_test_diagnoses(parent_release, monkeypatch):
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if "locked" in path.parts:
            raise AssertionError("Locked diagnosis path accessed")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    assert prepare_windows_v4(parent_release)["test_labels_read"] is False


def test_v4_catches_parent_audio_corruption_even_in_a_dropped_tail(parent_release):
    row = read_csv(parent_release / "processed/speech_v3/test.csv")[-1]
    path = parent_release / row["audio_path"]
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError, match="file hash mismatch"):
        prepare_windows_v4(parent_release)
    assert not (parent_release / "processed/speech_v4").exists()


@pytest.mark.parametrize("mutation", ["record", "audio", "missing", "unexpected"])
def test_v4_verifies_complete_portable_source_provenance(parent_release, mutation):
    source = parent_release / "sources/speech_v3"
    if mutation == "record":
        path = source / "records/taukdial-001-1.json"
        record = json.loads(path.read_text())
        record["words"] = [{"word": "modified", "start": 0., "end": .1}]
        path.write_text(json.dumps(record))
    elif mutation == "audio":
        path = source / "audio/taukdial-007-1.wav"  # Quarantined input is still verified.
        value = bytearray(path.read_bytes())
        value[-1] ^= 1
        path.write_bytes(value)
    elif mutation == "missing":
        (source / "records/taukdial-001-1.json").unlink()
    else:
        (source / "unexpected.txt").write_text("not part of the verified release")
    with pytest.raises(ValueError, match="hash mismatch|source inventory"):
        prepare_windows_v4(parent_release)
    assert not (parent_release / "sources/speech_v4").exists()


def test_v4_portable_bundle_regenerates_without_parent_windows_or_reports(parent_release, tmp_path):
    from ccspeech.data.bundle import build, restore

    first = prepare_windows_v4(parent_release)
    before = {name: hashes(parent_release / name)
              for name in ("sources/speech_v4", "processed/speech_v4", "reports/speech_v4")}
    archive = tmp_path / "speech_data_v4.zip"
    bundle = build(parent_release, archive, "speech_v4")
    restored = tmp_path / "restored"
    restore(archive, restored, bundle["sha256"])
    assert not (restored / "processed/speech_v3").exists()
    assert not (restored / "reports/speech_v3").exists()
    assert not (restored / "raw").exists()
    prepare_windows_v3(restored)
    assert prepare_windows_v4(restored) == first
    for name, expected in before.items():
        assert hashes(restored / name) == expected


def test_v4_refuses_reusing_version_for_another_policy(parent_release):
    prepare_windows_v4(parent_release, short_recording_policy="drop")
    before = hashes(parent_release / "processed/speech_v4")
    with pytest.raises(ValueError, match="Existing output differs"):
        prepare_windows_v4(parent_release, short_recording_policy="preserve")
    assert hashes(parent_release / "processed/speech_v4") == before


def test_v4_rejects_changed_original_split_and_stale_outputs(parent_release):
    path = parent_release / "processed/taukadial/validation.csv"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="split manifests differ"):
        prepare_windows_v4(parent_release)
    path.write_bytes(original)
    stale = parent_release / "processed/speech_v4/audio/train/stale.wav"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    with pytest.raises(ValueError, match="Unexpected stale"):
        prepare_windows_v4(parent_release)


def test_v4_rejects_invalid_policy(parent_release):
    with pytest.raises(ValueError, match="must be preserve or drop"):
        prepare_windows_v4(parent_release, short_recording_policy="silently_filter")
