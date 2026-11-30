"""Synthetic speech_v4-shaped data and smoke protocols for v2 runner tests.

Audio is synthetic, the model is a real tiny random Whisper encoder-decoder
MCIVoice CAF, and the remote is a local directory. No human data, pretrained
weights or network access are used.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf

from ccspeech.backup import LocalDirRemote
from ccspeech.training.budgets import fraction_capacity
from ccspeech.training.config import canonical_hash
from ccspeech.training.v2_protocol import resolve_protocol, resolved_identity
from ccspeech.training.v2_runner import Campaign

CONTRACT = Path(__file__).resolve().parents[1] / "configs/protocols/speech_vast_v2.json"
TRAIN_PEOPLE = {"en": 8, "zh": 10}   # x3 recordings -> 24 / 30 TRAIN windows
VALIDATION_PEOPLE = {"en": 4, "zh": 4}
TEST_PEOPLE = {"en": 3, "zh": 3}
RECORDINGS = {"train": 3, "validation": 2, "test": 2}


class TokenizerFixture:
    eos_token_id = 2
    pad_token_id = 2

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[3 + ord(char) % 200 for char in text] for text in texts]}


def patch_tokenizer(monkeypatch) -> None:
    from transformers import WhisperTokenizer
    monkeypatch.setattr(WhisperTokenizer, "from_pretrained", lambda name, **kwargs: TokenizerFixture())


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_data(root: Path) -> dict:
    truth = []
    for split, people in (("train", TRAIN_PEOPLE), ("validation", VALIDATION_PEOPLE), ("test", TEST_PEOPLE)):
        rows = []
        for language, count in people.items():
            for person in range(count):
                label = person % 2
                participant = f"{language}-{split}-p{person}"
                for recording in range(RECORDINGS[split]):
                    recording_id = f"{participant}-r{recording}"
                    segment = f"{recording_id}-v4-seg000"
                    relative = f"processed/speech_v4/audio/{split}/{segment}.wav"
                    path = root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    frequency = .02 + .01 * label + .002 * recording + (.004 if language == "zh" else 0)
                    waveform = ((.1 + .1 * label) * np.sin(np.arange(4000) * frequency)).astype(np.float32)
                    sf.write(path, waveform, 16000, subtype="PCM_16")
                    row = {"segment_id": segment, "recording_id": recording_id, "participant_id": participant,
                           "audio_path": relative, "language": language, "split": split, "num_samples": 4000,
                           "matched_transcript": ("slow pause" if label else "clear story") + f" {language}",
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    if split == "test":
                        truth.append({"recording_id": recording_id, "participant_id": participant, "label": label})
                    else:
                        row["label"] = label
                    rows.append(row)
        _write(root / "processed/speech_v4" / f"{split}.csv", rows)
    _write(root / "locked/taukadial/test_labels.csv", truth)
    return {split: hashlib.sha256((root / "processed/speech_v4" / f"{split}.csv").read_bytes()).hexdigest()
            for split in ("train", "validation")}


TINY_MODEL = {"architecture": "mcivoice_caf", "name": "tiny-offline-whisper", "revision": None,
              "enc_use_layers": 2, "dec_use_layers": 2, "hidden_size": 8, "fusion_num_heads": 2,
              "dropout": .1, "num_classes": 2, "prompt_prefix_style": "legacy_eos",
              "prompt_text": "CI classification ", "gradient_checkpointing": False,
              "modality": "audio", "pretrained": False, "local_files_only": True,
              "random_config": {"num_mel_bins": 8, "d_model": 8, "encoder_layers": 2,
                                "encoder_attention_heads": 2, "encoder_ffn_dim": 12, "decoder_layers": 2,
                                "decoder_attention_heads": 2, "decoder_ffn_dim": 12,
                                "max_source_positions": 16, "max_target_positions": 64, "vocab_size": 210,
                                "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
                                "decoder_start_token_id": 1, "dropout": .1, "attention_dropout": 0.,
                                "activation_dropout": 0.}}


def smoke_contract(hashes: dict) -> dict:
    contract = json.loads(CONTRACT.read_text())
    train = {language: count * RECORDINGS["train"] for language, count in TRAIN_PEOPLE.items()}
    contract["data"].update(manifest_sha256=hashes, train_windows=train,
                            validation_windows={k: v * RECORDINGS["validation"] for k, v in VALIDATION_PEOPLE.items()},
                            validation_participants=dict(VALIDATION_PEOPLE))
    contract["memory"]["capacity"] = {language: [fraction_capacity(f, count) for f in contract["memory"]["fractions"]]
                                      for language, count in train.items()}
    priors = contract["optimization_priors"]
    priors["en"].update(lr=.003, epochs=3, step_size=2, source_early_stopping={"min_epochs": 2, "patience": 1})
    priors["zh"].update(lr=.003, epochs=2, step_size=1)
    priors["joint"].update(lr=.003, epochs=2, step_size=1, early_stopping={"min_epochs": 2, "patience": 1})
    contract["methods"]["mbpa_speech"].update(sparse_unique_new_window_interval=10, neighbors=1, local_steps=2)
    contract["methods"]["smart_replay_adaptive"].update(controller_interval=3)
    contract["staging"]["lora"].update(last_layers=1, rank=2, alpha=4)
    return contract


def smoke_protocol(data_root: Path, hashes: dict, **runtime) -> dict:
    protocol = resolve_protocol(smoke_contract(hashes), data_root=str(data_root), smoke=True,
                                runtime={"device": "cpu", "num_threads": 1, **runtime})
    protocol["model"] = json.loads(json.dumps(TINY_MODEL))
    protocol["max_length"] = 64
    protocol["evaluation"]["bootstrap_samples"] = 20
    protocol["protocol_hash"] = canonical_hash(resolved_identity(protocol))
    return protocol


def operational(**extra) -> dict:
    value = {"estimates_seconds": {"source": 5, "joint": 5, "target": 5}, "retention_enabled": True,
             "reserve_bytes": 1, "minimum_reserve_bytes": 1, "projected_job_bytes": 0}
    value.update(extra)
    return value


def session(hours: float = 48.0) -> dict:
    import time
    return {"started_unix": time.time(), "deadline_unix": time.time() + hours * 3600}


def campaign(protocol: dict, root: Path, remote_root: Path, **kwargs) -> Campaign:
    kwargs.setdefault("operational", operational())
    # Default: reuse the campaign's persisted original session (never reset).
    kwargs.setdefault("session", None)
    return Campaign(protocol, root, remote=LocalDirRemote(remote_root), **kwargs)


def clone(world: dict, target: Path) -> dict:
    """Independent copy of a completed campaign (local root, remote, data)."""
    shutil.copytree(world["root"], target / "campaign", symlinks=True)
    shutil.copytree(world["remote"], target / "remote", symlinks=True)
    return dict(world, root=target / "campaign", remote=target / "remote")
