"""Control-state recovery and final-test locking without models or real data.

The remote is a disposable local directory. Synthetic archives contain only
small metadata and inert checkpoint bytes; the label loader is intercepted
before any dataset access. These tests exercise the production control paths.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from ccspeech.backup import (BackupError, LocalDirRemote, RcloneRemote, RemoteError, bootstrap_control,
                             build_snapshot, latest_verified_state, publish_snapshot, sha256_file)
from ccspeech.training import v2_select
from ccspeech.training.config import canonical_hash, semantic_config
from ccspeech.training.v2_protocol import (engine_config, joint_job, make_plan, resolve_protocol,
                                          source_job)
from ccspeech.training.v2_runner import AdmissionError, Campaign, RecoveryBlocked


SESSION = {"started_unix": 1000, "deadline_unix": 100000}
EXPECTED_FAILURES = (BackupError, RemoteError, AdmissionError, RecoveryBlocked)


def test_recursive_archive_inventory_cannot_hide_a_failed_listing(tmp_path):
    local = LocalDirRemote(tmp_path / "remote")
    receipt = local.root / "snapshots/a/VERIFIED.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{}")
    assert local.list_files("snapshots") == []
    assert local.list_files("snapshots", recursive=True) == ["a/VERIFIED.json"]
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="a/VERIFIED.json\n", stderr="")

    remote = RcloneRemote("fixture:", "campaign", "ROOT", runner=runner)
    assert remote.list_files("snapshots", recursive=True) == ["a/VERIFIED.json"]
    assert "--recursive" in calls[-1] and "--files-only" in calls[-1]
    assert "--max-depth" not in calls[-1]
    remote.runner = lambda command, **kwargs: subprocess.CompletedProcess(command, 1, stdout="", stderr="failed")
    with pytest.raises(RemoteError, match="listing failed"):
        remote.list_files("snapshots", recursive=True)


class ControlFailure(LocalDirRemote):
    """Inject faults in control publication while leaving checkpoint uploads healthy."""

    fail_at = None

    def copy_dir(self, local, remote, log_dir=None):
        if self.fail_at == "payload" and remote.startswith("control/"):
            raise RemoteError("Injected control payload failure")
        return super().copy_dir(local, remote, log_dir)

    def copy_file(self, local, remote):
        if self.fail_at == "pointer" and remote.startswith("control/pointers/"):
            raise RemoteError("Injected control pointer failure")
        return super().copy_file(local, remote)


@pytest.fixture
def protocol():
    contract = Path(__file__).resolve().parents[1] / "configs/protocols/speech_vast_v2.json"
    return resolve_protocol(json.loads(contract.read_text()), smoke=True, runtime={"device": "cpu"})


def _operational():
    return {"minimum_reserve_bytes": 0, "reserve_bytes": 0,
            "estimates_seconds": {"source": 1, "joint": 1, "target": 1}}


def _campaign(protocol, root, remote):
    return Campaign(protocol, root, remote=remote, operational=_operational(),
                    session=SESSION, clock=lambda: 1000)


def _stage_complete(campaign, job):
    """A complete computation awaiting its archive barrier; never run a model."""
    directory = campaign.job_directory(job)
    (directory / "stage").mkdir(parents=True)
    checkpoint = directory / "stage/best.pt"
    checkpoint.write_bytes(b"synthetic checkpoint: never deserialized")
    config = engine_config(campaign.protocol, job)
    identity = canonical_hash(semantic_config(config))
    result = {"job": job, "identity": identity, "protocol_id": campaign.protocol["protocol_id"],
              "protocol_hash": campaign.protocol["protocol_hash"], "smoke": True, "pilot": False,
              "kind": job["kind"], "best_sha256": sha256_file(checkpoint),
              "costs": {"train_seconds": 0, "evaluation_seconds": 0}}
    (directory / "job.json").write_text(json.dumps({"job": job, "identity": identity,
                                                    "engine_config": config}))
    result_path = directory / "result.json"
    result_path.write_text(json.dumps(result))
    campaign.ledger.update_job(
        job["key"], kind=job["kind"], group=job["group"], identity=identity,
        directory=str(directory.relative_to(campaign.root)), result_sha256=sha256_file(result_path),
        status={"trained": True, "evaluated": True},
    )
    files = [str(path.relative_to(campaign.root))
             for path in (directory / "job.json", result_path, checkpoint)]
    snapshot = build_snapshot(campaign.root, campaign.staging, campaign.ledger,
                              kind=job["kind"], job_key=job["key"], label="complete", files=files,
                              metadata={"job": job, "synthetic_test": True})
    return snapshot, result


def _remote_ledger(remote):
    pointer, _ = latest_verified_state(remote)
    return json.loads(remote.read_bytes(
        f"control/states/{pointer['state_id']}/payload/ledger/ledger.json"))


@pytest.mark.parametrize("failure_stage", ["payload", "pointer"])
def test_control_failure_survives_restart_and_retry_preserves_completion(
        protocol, tmp_path, monkeypatch, failure_stage):
    remote = ControlFailure(tmp_path / "remote")
    root = tmp_path / "campaign"
    original = _campaign(protocol, root, remote)
    original.publish_control_state()
    job = source_job("en", 31)
    snapshot, result = _stage_complete(original, job)
    remote.fail_at = failure_stage
    with pytest.raises(EXPECTED_FAILURES):
        original._publish(snapshot)

    restarted = _campaign(protocol, root, remote)
    monkeypatch.setattr(restarted, "_run_source", lambda *a: pytest.fail("Training must wait for control acknowledgment"))
    with pytest.raises(EXPECTED_FAILURES):
        restarted.ensure_recovered()
    with pytest.raises(EXPECTED_FAILURES):
        restarted.run_job(source_job("zh", 31))
    assert job["key"] not in _remote_ledger(remote)["jobs"]

    remote.fail_at = None
    healthy = _campaign(protocol, root, remote)
    healthy.ensure_recovered()
    durable = _remote_ledger(remote)["jobs"][job["key"]]
    assert all(durable["status"][key] for key in ("trained", "evaluated", "backed_up"))
    fresh = Campaign.bootstrap(protocol, tmp_path / "fresh", remote=remote,
                               operational=_operational(), clock=lambda: 1000)
    assert fresh.session == SESSION
    assert fresh.is_complete(job)
    monkeypatch.setattr(fresh, "_run_source", lambda *a: pytest.fail("An archived source must not retrain"))
    assert fresh.run_job(job) == result


def test_bootstrap_refuses_remote_verified_progress_missing_from_control(protocol, tmp_path):
    remote = LocalDirRemote(tmp_path / "remote")
    campaign = _campaign(protocol, tmp_path / "campaign", remote)
    campaign.publish_control_state()  # Deliberately stale, before the following archive.
    snapshot, _ = _stage_complete(campaign, joint_job(31))
    publish_snapshot(snapshot, remote, campaign.ledger)
    fresh = tmp_path / "fresh"
    with pytest.raises(BackupError):
        bootstrap_control(fresh, remote, campaign.campaign_id)
    assert not (fresh / "ledger/ledger.json").exists()


def test_bootstrap_restores_verified_receipts_needed_by_reporting(protocol, tmp_path):
    remote = LocalDirRemote(tmp_path / "remote")
    campaign = _campaign(protocol, tmp_path / "campaign", remote)
    snapshot, _ = _stage_complete(campaign, joint_job(31))
    campaign._publish(snapshot)
    fresh = Campaign.bootstrap(protocol, tmp_path / "fresh", remote=remote,
                               operational=_operational(), clock=lambda: 1000)
    record = fresh.ledger.snapshot(snapshot.name)
    receipt = fresh.staging / snapshot.name / "control/VERIFIED.json"
    assert receipt.is_file()
    assert sha256_file(receipt) == record["receipt_sha256"]
    assert json.loads(receipt.read_text())["manifest_sha256"] == record["manifest_sha256"]


def test_bootstrap_does_not_roll_back_a_damaged_newest_test_lock(protocol, tmp_path):
    remote = LocalDirRemote(tmp_path / "remote")
    campaign = _campaign(protocol, tmp_path / "campaign", remote)
    snapshot, _ = _stage_complete(campaign, joint_job(31))
    campaign._publish(snapshot)  # An older valid state has the same archives but is unlocked.
    campaign.lock_final_test()
    pointer, _ = latest_verified_state(remote)
    manifest = remote.root / "control/states" / pointer["state_id"] / "payload/manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")  # Valid JSON, different content hash.
    fresh = tmp_path / "fresh"
    with pytest.raises(BackupError):
        bootstrap_control(fresh, remote, campaign.campaign_id)
    assert not (fresh / "ledger/ledger.json").exists()


class LabelBoundary(Exception):
    pass


def test_final_test_lock_is_durable_before_labels_and_survives_bootstrap(protocol, tmp_path, monkeypatch):
    remote = ControlFailure(tmp_path / "remote")
    campaign = _campaign(protocol, tmp_path / "campaign", remote)
    job = joint_job(31)
    snapshot, _ = _stage_complete(campaign, job)
    campaign._publish(snapshot)
    record = campaign.ledger.job(job["key"])
    v2_select._write_immutable(campaign.root / "reports/reporting_manifest.json", {
        "schema_version": 1, "kind": "reporting_manifest", "protocol_hash": protocol["protocol_hash"],
        "runs": {job["key"]: {"completion_snapshot": record["completion_snapshot"],
                                "result_sha256": record["result_sha256"]}},
        "selections": {}, "groups": {},
    })
    campaign.publish_control_state()
    accesses = []

    def intercept_split(config, split, **kwargs):
        assert split == "test" and kwargs.get("allow_test_labels")
        accesses.append(_remote_ledger(remote)["final_test_opened"])
        raise LabelBoundary()

    monkeypatch.setattr("ccspeech.training.engine.load_split", intercept_split)
    monkeypatch.setattr(campaign, "_build", lambda *a: pytest.fail("No model is needed to test the lock"))
    remote.fail_at = "payload"
    with pytest.raises(EXPECTED_FAILURES):
        v2_select.final_test(campaign, job)
    assert accesses == []

    remote.fail_at = None
    with pytest.raises(LabelBoundary):
        v2_select.final_test(campaign, job)
    assert accesses == [True]
    fresh = Campaign.bootstrap(protocol, tmp_path / "fresh", remote=remote,
                               operational=_operational(), clock=lambda: 1000)
    assert fresh.session == SESSION
    assert fresh.ledger.read()["final_test_opened"]
    monkeypatch.setattr(fresh, "_run_job", lambda *a: pytest.fail("Training reached after locked-label access"))
    with pytest.raises(AdmissionError, match="[Ff]inal-test"):
        fresh.run_plan(make_plan(protocol, "core", [joint_job(42)]))
    monkeypatch.setattr(v2_select, "candidate", lambda *a, **k: pytest.fail("Selection reached after locked-label access"))
    with pytest.raises(v2_select.SelectionError, match="[Ff]inal-test"):
        v2_select.select_method(fresh, ["en", "zh"])
