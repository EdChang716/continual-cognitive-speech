"""Recipe fidelity and real tiny-model LoRA baseline archive/restore checks."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ccspeech.backup import LocalDirRemote
from ccspeech.models import build_model, configure_updates
from ccspeech.training.config import canonical_hash
from ccspeech.training.paper_baselines import (PaperBaselineCampaign, baseline_plan, engine_config,
                                               resolve, selection_report)
from ccspeech.training.state import read_checkpoint
from ccspeech.training.v2_protocol import resolve_protocol, resolved_identity
from v2_fixtures import make_data, operational, patch_tokenizer, session, smoke_protocol

REPO = Path(__file__).resolve().parents[1]


def recipes():
    return json.loads((REPO / "configs/protocols/speech_paper_lora_baselines.json").read_text())


def test_paper_recipes_are_distinct_and_do_not_mutate_full_ft_protocol():
    old = resolve_protocol(json.loads((REPO / "configs/protocols/speech_vast_v2.json").read_text()))
    before = deepcopy(old)
    p = resolve(old, recipes())
    assert old == before
    assert p["campaign_id"] != old["campaign_id"]
    assert p["baseline_recipes"]["prior_test_access"]["date"] == "2026-12-01"
    jobs = baseline_plan(p)["jobs"]
    assert len(jobs) == 9 and {j["seed"] for j in jobs} == {31, 42, 200}
    expected = {"en": (6, 10, 4, "cross_entropy"), "zh": (10, 6, 32, "focal"),
                "joint": (6, 10, 16, "cross_entropy")}
    for job in jobs:
        c = engine_config(p, job)
        name = job.get("language", "joint")
        mix, layers, rank, loss = expected[name]
        assert c["model"]["enc_use_layers"] == c["model"]["dec_use_layers"] == mix
        assert c["model"]["padding_policy"] == "legacy_unmasked"
        assert c["updates"]["num_layers"] == layers and c["updates"]["rank"] == rank
        assert c["updates"]["scope"] == "both" and c["updates"]["policy"] == "lora_classifier"
        assert c["training"]["loss"]["type"] == loss
        assert c["training"]["max_length"] == 448 and c["evaluation"]["batch_size"] == 2
        assert c["training"]["max_grad_norm"] is None
        assert c["data_manifest_sha256"] == old["data"]["manifest_sha256"]


def test_selection_respects_old_segment_vs_participant_units():
    rows = [{"participant_id": "a", "label": 0}] * 3 + [{"participant_id": "b", "label": 1}]
    probabilities = np.array([[.6,.4],[.6,.4],[.1,.9],[.4,.6]])
    raw = {"selection_score": 0., "domains": {"en": {"records": rows, "probabilities": probabilities,
                                                     "metrics": {"macro_f1": 0.}}}}
    segment = selection_report(raw, "segment_macro_f1")
    participant = selection_report(raw, "pooled_participant_mean_macro_f1")
    assert segment["selection_score"] == pytest.approx(.7333333333333334)
    assert participant["selection_score"] == pytest.approx(1/3)
    assert segment["selection_population_metrics"]["n"] == 4
    assert participant["selection_population_metrics"]["n"] == 2


def test_lora_baseline_training_snapshot_and_restore(tmp_path, monkeypatch):
    patch_tokenizer(monkeypatch)
    torch.set_num_threads(1)
    hashes = make_data(tmp_path / "data")
    base = smoke_protocol(tmp_path / "data", hashes)
    base["smoke"] = False
    base["pilot"] = False
    contract = recipes()
    contract["shared"].update(max_length=64, evaluation_batch_size=2)
    for r in contract["recipes"].values():
        r.update(mixture_layers=2, lr=.003, epochs=1, early_stopping=None)
        r["lora"].update(rank=2, alpha=4, dropout=0., last_layers=1)
    p = resolve(base, contract)
    p["smoke"] = True
    p["protocol_hash"] = canonical_hash(resolved_identity(p))
    campaign = PaperBaselineCampaign(p, tmp_path / "campaign", remote=LocalDirRemote(tmp_path / "remote"),
                                      operational=operational(), session=session())
    plan = baseline_plan(p)
    run = campaign.run_plan(plan)
    assert len(run["ran"]) == 9
    assert campaign.status()["jobs"] == {"trained": 9, "evaluated": 9, "backed_up": 9}
    assert not campaign.ledger.read()["final_test_opened"]
    for job in plan["jobs"]:
        directory = campaign.job_directory(job)
        best = campaign.verified_local(job["key"], str((directory / "stage/best.pt").relative_to(campaign.root)))
        checkpoint = read_checkpoint(best)
        config = campaign.engine_config(job)
        model = build_model(config["model"], 2)
        configure_updates(model, config["updates"])
        model.load_state_dict(checkpoint["model_state"], strict=True)
        assert any("lora_A" in name for name in checkpoint["model_state"])
        assert not any(parameter.requires_grad for name, parameter in model.encoder.named_parameters()
                       if "lora_" not in name)
        assert checkpoint["supervised_loss"]["type"] == config["training"]["loss"]["type"]
        result = json.loads((directory / "result.json").read_text())
        assert result["selection"] == config["selection_protocol"]
    # Verified completion means a restart reuses all nine fits.
    assert campaign.run_plan(plan)["ran"] == []
    from ccspeech.training import v2_select
    from ccspeech.training.v2_runner import AdmissionError
    v2_select.freeze_report(campaign)
    for job in (plan["jobs"][0], plan["jobs"][-1]):
        report = v2_select.final_test(campaign, job)
        assert set(report["reports"]["final_direct"]) == {"en", "zh"}
    with pytest.raises(AdmissionError, match="no further training"):
        campaign.run_plan(plan)
