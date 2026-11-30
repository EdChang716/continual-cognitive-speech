import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from ccspeech.data.bundle import build, restore, safe_destination, verify_members


def fixture_data(root):
    paths = ["raw/text/amazon/train.csv", "raw/text/amazon/test.csv",
             "raw/text/yelp/train.parquet", "raw/text/yelp/test.parquet",
             "reports/text.json", "processed/text/index.csv"]
    paths += [f"processed/text/{d}/{s}.parquet" for d in ("amazon", "yelp")
              for s in ("train", "validation", "test")]
    for path in paths:
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"toy data\n")


def test_bundle_reproducible_restore_and_conflict(tmp_path):
    source = tmp_path / "source"
    fixture_data(source)
    a = build(source, tmp_path / "a.zip", "text")
    b = build(source, tmp_path / "b.zip", "text")
    assert a["sha256"] == b["sha256"]
    dest = tmp_path / "restored"
    restore(tmp_path / "a.zip", dest, a["sha256"])
    assert (dest / "raw/text/amazon/train.csv").read_bytes() == b"toy data\n"
    (dest / "raw/text/amazon/train.csv").write_text("existing user data")
    with pytest.raises(ValueError, match="Existing data differ"):
        restore(tmp_path / "a.zip", dest, a["sha256"])
    assert (dest / "raw/text/amazon/train.csv").read_text() == "existing user data"


@pytest.mark.parametrize("name", ["../escape", "/raw/escape", "raw/../../escape", ".git/config", "raw\\escape"])
def test_reject_escape(tmp_path, name):
    with pytest.raises(ValueError):
        safe_destination(tmp_path, name)


def test_reject_corrupt_payload(tmp_path):
    path = tmp_path / "bad.zip"
    manifest = {"format_version": 1, "dataset": "text", "files": [
        {"path": "raw/text/x", "size_bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    ]}
    with ZipFile(path, "w") as z:
        z.writestr("raw/text/x", "bad")
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest))
    with ZipFile(path) as z, pytest.raises(ValueError, match="checksum"):
        verify_members(z)


def test_ignore_download_quarantine_and_reject_temporary_symlink(tmp_path):
    source = tmp_path / "source"
    fixture_data(source)
    (source / "raw/text/amazon/train.csv.part.invalid-1").write_text("quarantine")
    result = build(source, tmp_path / "a.zip", "text")
    with ZipFile(tmp_path / "a.zip") as z:
        assert not any("invalid" in name for name in z.namelist())
    dest = tmp_path / "restored"
    partial = dest / "raw/text/amazon/train.csv.part"
    partial.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.write_text("keep")
    partial.symlink_to(outside)
    with pytest.raises(ValueError):
        restore(tmp_path / "a.zip", dest, result["sha256"])
    assert outside.read_text() == "keep"


def fixture_speech_data(root, version):
    dataset = f"speech_v{version}"
    source_version = "speech_v3" if version == 4 else dataset
    paths = [f"sources/{source_version}/records/recording.json",
             f"sources/{source_version}/audio/recording.wav",
             f"processed/{dataset}/segments/window.wav",
             f"reports/{dataset}/audit.json", "locked/taukadial/test_labels.csv"]
    paths += [f"processed/{name}/{split}.csv" for name in (dataset, "taukadial")
              for split in ("train", "validation", "test")]
    if version == 4:
        paths += ["sources/speech_v4/provenance.json", "reports/speech_v4/dropped_windows.jsonl"]
    for name in paths:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((name + "\n").encode())


@pytest.mark.parametrize("version", [2, 3])
def test_existing_speech_bundles_still_restore(tmp_path, version):
    source = tmp_path / "source"
    fixture_speech_data(source, version)
    bundle = tmp_path / "speech.zip"
    result = build(source, bundle, f"speech_v{version}")
    dest = tmp_path / "restored"
    restore(bundle, dest, result["sha256"])
    assert (dest / f"sources/speech_v{version}/records/recording.json").is_file()
    assert (dest / f"processed/speech_v{version}/segments/window.wav").is_file()


def test_v4_bundle_preserves_sources_without_duplicating_v3_windows(tmp_path):
    source = tmp_path / "source"
    fixture_speech_data(source, 3)
    fixture_speech_data(source, 4)
    v3_bundle = tmp_path / "v3.zip"
    v3 = build(source, v3_bundle, "speech_v3")
    v4_bundle = tmp_path / "v4.zip"
    v4 = build(source, v4_bundle, "speech_v4")
    repeated = build(source, tmp_path / "v4-repeat.zip", "speech_v4")
    assert repeated["sha256"] == v4["sha256"]
    with ZipFile(v4_bundle) as archive:
        manifest = verify_members(archive)
        names = set(archive.namelist())
    assert manifest["dataset"] == "speech_v4"
    assert {"sources/speech_v3/records/recording.json", "sources/speech_v3/audio/recording.wav",
            "sources/speech_v4/provenance.json", "processed/speech_v4/segments/window.wav",
            "reports/speech_v4/dropped_windows.jsonl", "reports/speech_v4/audit.json",
            "processed/taukadial/test.csv", "locked/taukadial/test_labels.csv"} <= names
    assert not any(name.startswith(("processed/speech_v3/", "reports/speech_v3/")) for name in names)
    dest = tmp_path / "restored"
    restore(v3_bundle, dest, v3["sha256"])
    original_window = (dest / "processed/speech_v3/segments/window.wav").read_bytes()
    restore(v4_bundle, dest, v4["sha256"])
    assert (dest / "processed/speech_v3/segments/window.wav").read_bytes() == original_window
    assert (dest / "processed/speech_v4/segments/window.wav").read_bytes() == (
        source / "processed/speech_v4/segments/window.wav").read_bytes()
    # The new bundle is also self-contained for its own paths on a fresh host.
    fresh = tmp_path / "fresh"
    restore(v4_bundle, fresh, v4["sha256"])
    assert (fresh / "sources/speech_v3/records/recording.json").is_file()
    assert not (fresh / "processed/speech_v3").exists()


@pytest.mark.parametrize("missing", ["sources/speech_v3/records/recording.json",
                                     "sources/speech_v4/provenance.json"])
def test_v4_bundle_requires_regeneration_provenance(tmp_path, missing):
    source = tmp_path / "source"
    fixture_speech_data(source, 4)
    (source / missing).unlink()
    with pytest.raises(FileNotFoundError, match="speech_v4 requires"):
        build(source, tmp_path / "v4.zip", "speech_v4")


def _restore_script(tmp_path, monkeypatch, release, datasets):
    import importlib.util

    spec = importlib.util.spec_from_file_location("restore_data_test", Path(__file__).resolve().parents[1] / "scripts/restore_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metadata = tmp_path / f"configs/data/release_v{release}.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps({"bundles": [{"dataset": dataset, "file": dataset + ".zip", "sha256": "test"}
                                               for dataset in datasets]}))
    monkeypatch.setattr(module, "REPO", tmp_path)
    calls = []
    monkeypatch.setattr(module, "restore", lambda bundle, root, sha: calls.append((bundle, root, sha)))
    return module, calls


def test_restore_default_v4_selects_only_speech(tmp_path, monkeypatch):
    import sys

    module, calls = _restore_script(tmp_path, monkeypatch, 4, ["text", "taukadial", "speech_v3", "speech_v4"])
    monkeypatch.setattr(sys, "argv", ["restore_data.py"])
    module.main()
    assert [bundle for bundle, _, _ in calls] == [tmp_path / "artifacts/data_v4/speech_v4.zip"]


def test_restore_explicit_training_v4_selects_latest_speech(tmp_path, monkeypatch):
    import sys

    module, calls = _restore_script(tmp_path, monkeypatch, 4, ["text", "taukadial", "speech_v3", "speech_v4"])
    monkeypatch.setattr(sys, "argv", ["restore_data.py", "--dataset", "training"])
    module.main()
    assert [bundle.name for bundle, _, _ in calls] == ["text.zip", "speech_v4.zip"]


@pytest.mark.parametrize(("version", "datasets", "expected"), [
    (1, ["text", "taukadial"], ["text.zip", "taukadial.zip"]),
    (2, ["text", "taukadial", "speech_v2"], ["text.zip", "speech_v2.zip"]),
    (3, ["text", "taukadial", "speech_v3"], ["text.zip", "speech_v3.zip"]),
])
def test_restore_older_release_without_dataset_keeps_training_selection(tmp_path, monkeypatch,
                                                                      version, datasets, expected):
    import sys

    module, calls = _restore_script(tmp_path, monkeypatch, version, datasets)
    monkeypatch.setattr(sys, "argv", ["restore_data.py", "--release", str(version)])
    module.main()
    assert [bundle.name for bundle, _, _ in calls] == expected
    assert all(bundle.parent == tmp_path / f"artifacts/data_v{version}" for bundle, _, _ in calls)


def test_restore_explicit_v2_still_resolves_its_own_bundle_directory(tmp_path, monkeypatch):
    import sys

    module, calls = _restore_script(tmp_path, monkeypatch, 2, ["text", "speech_v2"])
    monkeypatch.setattr(sys, "argv", ["restore_data.py", "--release", "2"])
    module.main()
    assert [bundle.parent for bundle, _, _ in calls] == [tmp_path / "artifacts/data_v2"] * 2
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["restore_data.py", "--release", "2", "--dataset", "speech_v3"])
    with pytest.raises(ValueError, match="unavailable"):
        module.main()
    assert not calls
