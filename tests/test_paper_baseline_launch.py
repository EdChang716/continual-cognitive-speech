"""Launch/recovery checks using local storage only; no training or raw data."""
import json
from pathlib import Path
import re
import subprocess

import pytest

from ccspeech.backup import LocalDirRemote
from ccspeech.evaluation import paper_baselines as reporting
from ccspeech.training import paper_baselines, v2_select
from ccspeech.training.v2_protocol import resolve_protocol

REPO = Path(__file__).resolve().parents[1]


def test_audit_hold_blocks_training_even_with_unopened_test_gate(tmp_path):
    base = resolve_protocol(json.loads((REPO / "configs/protocols/speech_vast_v2.json").read_text()))
    recipes = json.loads((REPO / "configs/protocols/speech_paper_lora_baselines.json").read_text())
    protocol = paper_baselines.resolve(base, recipes)
    root = tmp_path / "campaign"
    campaign = paper_baselines.PaperBaselineCampaign(
        protocol, root, remote=LocalDirRemote(tmp_path / "remote"),
        session={"started_unix": 0, "deadline_unix": 1}, operational={})
    campaign.assert_training_allowed()
    hold = tmp_path / "AUDIT_HOLD.json"
    hold.write_text('{"reason": "input/model parity audit"}')
    with pytest.raises(RuntimeError, match="held for input/model audit"):
        campaign.assert_training_allowed()
    # Read-only state and backup recovery remain available while held.
    assert campaign.status()["final_test_opened"] is False
    hold.unlink()
    campaign.assert_training_allowed()
    (tmp_path / "SOURCE_ONLY.json").write_text('{}')
    campaign.assert_training_allowed()  # User allowed single-language work to continue.
    with pytest.raises(RuntimeError, match="Only source fits"):
        campaign.admit_group("J", [{"kind": "joint"}])
    with pytest.raises(RuntimeError, match="Joint is deferred"):
        campaign._run_joint({"kind": "joint"}, {}, root / "unused")


def test_report_recovers_interrupted_frozen_manifest_after_test_gate(tmp_path, monkeypatch):
    base = resolve_protocol(json.loads((REPO / "configs/protocols/speech_vast_v2.json").read_text()))
    recipes = json.loads((REPO / "configs/protocols/speech_paper_lora_baselines.json").read_text())
    protocol = paper_baselines.resolve(base, recipes)
    root, remote_root = tmp_path / "campaign", tmp_path / "remote"
    session = {"started_unix": 0, "deadline_unix": 1}
    operational = {"control_state": True}
    remote = LocalDirRemote(remote_root, fail_after_files=0)
    campaign = paper_baselines.PaperBaselineCampaign(
        protocol, root, remote=remote, session=session, operational=operational)
    with pytest.raises(RuntimeError, match="upload"):
        v2_select.freeze_report(campaign)
    assert (root / "reports/reporting_manifest.json").is_file()
    failed = [sid for sid, value in campaign.ledger.read()["snapshots"].items()
              if value["state"] == "failed"]
    assert len(failed) == 1
    campaign.ledger.mark_final_test_opened()

    # The nine-run aggregation itself has its own synthetic tests. Here the
    # stand-in checks the archive state at the exact CLI reporting boundary.
    def checked_summary(actual_root, actual_protocol, *, split):
        assert actual_root == root and actual_protocol == protocol and split == "test"
        ledger = campaign.ledger.read()
        assert ledger["final_test_opened"]
        assert ledger["snapshots"][failed[0]]["state"] == "verified"
        assert (root / "backups/staging" / failed[0] / "control/VERIFIED.json").is_file()
        return {"synthetic_aggregate": True}
    monkeypatch.setattr(reporting, "summarize", checked_summary)
    paths = {}
    for name, value in (("protocol", protocol), ("session", session), ("operational", operational)):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(value))
    destination = root / "reports/test_class_f1.json"
    paper_baselines.main([
        "report", "--protocol", str(paths["protocol"]), "--root", str(root),
        "--session", str(paths["session"]), "--operational", str(paths["operational"]),
        "--local-remote", str(remote_root), "--output", str(destination)])
    assert json.loads(destination.read_text()) == {"synthetic_aggregate": True}
    ledger = campaign.ledger.read()
    assert all(value["state"] == "verified" for value in ledger["snapshots"].values())
    assert not (root / "control/pending_control.json").exists()


def test_queue_process_guard_matches_actual_module_command():
    script = (REPO / "scripts/paper_lora_queue.sh").read_text()
    pattern = re.search(r"pgrep -f '([^']+)'", script).group(1)
    for command in ("python -m ccspeech.training.paper_baselines run --plan plan.json",
                    "/repo/.venv/bin/ccspeech v2 run --plan plan.json"):
        assert subprocess.run(["grep", "-E", "-q", pattern], input=command, text=True).returncode == 0
    assert subprocess.run(["grep", "-E", "-q", pattern],
                          input="python -m ccspeech.training.paper_baselines status", text=True).returncode == 1
