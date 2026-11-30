"""Offline tests of the matched-transcript decoder input contract.

Only the tokenizer download is replaced with a character tokenizer fixture;
audio loading, feature extraction, padding and model-facing masks are real.
"""
import numpy as np
import pytest
import soundfile as sf
import torch

from ccspeech.training.data import make_collator


class TokenizerFixture:
    eos_token_id = 2
    pad_token_id = 2  # Whisper normally uses EOS for padding too.

    def __init__(self):
        self.calls = []
        self.loads = []

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        assert kwargs == {"add_special_tokens": False, "padding": False,
                          "truncation": False, "return_tensors": None}
        return {"input_ids": [[3 + ord(char) % 200 for char in text] for text in texts]}


@pytest.fixture
def tokenizer(monkeypatch):
    from transformers import WhisperTokenizer

    fixture = TokenizerFixture()

    def load(name, **kwargs):
        fixture.loads.append((name, kwargs))
        return fixture

    monkeypatch.setattr(WhisperTokenizer, "from_pretrained", load)
    return fixture


def config(**overrides):
    return {"modality": "audio", "architecture": "mcivoice_caf",
            "name": "tiny-offline-whisper", "pretrained": False,
            "prompt_prefix_style": "legacy_eos", "prompt_text": "CI classification ",
            "random_config": {"num_mel_bins": 8, "max_source_positions": 16,
                              "max_target_positions": 448}, **overrides}


@pytest.fixture
def record(tmp_path):
    path = tmp_path / "segment.wav"
    sf.write(path, np.sin(np.arange(2400) / 20).astype(np.float32), 16000)
    return {"_audio_file": str(path), "num_samples": 2400,
            "segment_id": "segment-a", "participant_id": "person-a",
            "matched_transcript": "hello", "quality_flags": "asr_unverified"}


def test_audio_and_window_transcript_are_both_inputs(record, tokenizer):
    collator = make_collator(config(), max_length=64)
    labeled = {**record, "label": 1, "original_transcript": "DO NOT USE THIS"}
    batch = collator([labeled])
    assert set(batch["inputs"]) == {"input_features", "attention_mask",
                                   "decoder_input_ids", "decoder_attention_mask"}
    assert batch["inputs"]["input_features"].shape == (1, 8, 32)
    assert tokenizer.calls[0][0] == ["CI classification hello"]
    assert batch["labels"].tolist() == [1]
    assert batch["records"][0]["quality_flags"] == "asr_unverified"
    # Labels and alternate transcript fields do not influence model inputs.
    unlabeled = collator([record])
    assert unlabeled["labels"] is None
    for key in batch["inputs"]:
        assert torch.equal(batch["inputs"][key], unlabeled["inputs"][key])
    changed = collator([{**record, "matched_transcript": "world"}])
    assert not torch.equal(batch["inputs"]["decoder_input_ids"], changed["inputs"]["decoder_input_ids"])
    assert torch.equal(batch["inputs"]["input_features"], changed["inputs"]["input_features"])


def test_decoder_padding_distinguishes_actual_eos_from_padding(record, tokenizer):
    collator = make_collator(config(prompt_text=""), max_length=64)
    records = [{**record, "matched_transcript": "a"},
               {**record, "matched_transcript": "longer"}]
    together = collator(records)["inputs"]
    alone = collator(records[:1])["inputs"]
    ids, mask = together["decoder_input_ids"], together["decoder_attention_mask"]
    assert ids[0].tolist() == [2, 3 + ord("a"), 2, 2, 2, 2, 2, 2]
    assert mask[0].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    assert mask[1].tolist() == [1] * 8
    assert torch.equal(ids[0, :3], alone["decoder_input_ids"][0])
    assert torch.equal(mask[0, :3], alone["decoder_attention_mask"][0])


def test_empty_asr_and_chinese_are_preserved_without_replacement(record, tokenizer):
    rows = [{**record, "matched_transcript": "", "quality_flags": "empty_asr"},
            {**record, "matched_transcript": "這個 女孩 在說話"}]
    result = make_collator(config(), max_length=64)(rows)
    assert tokenizer.calls[0][0] == ["CI classification ", "CI classification 這個 女孩 在說話"]
    assert result["records"][0]["matched_transcript"] == ""
    assert result["records"][0]["quality_flags"] == "empty_asr"
    assert result["inputs"]["decoder_attention_mask"][0].sum() > 2


@pytest.mark.parametrize("requested, expected", [(100, 8), (5, 5)])
def test_right_truncation_respects_model_and_requested_limits(record, tokenizer, requested, expected):
    cfg = config(prompt_text="")
    cfg["random_config"]["max_target_positions"] = 8
    inputs = make_collator(cfg, max_length=requested)(
        [{**record, "matched_transcript": "abcdefghijk"}])["inputs"]
    assert inputs["decoder_input_ids"].shape == (1, expected)
    assert inputs["decoder_input_ids"][0].tolist() == [2, *[3 + ord(c) for c in "abcdefghijk"[:expected - 2]], 2]
    assert inputs["decoder_attention_mask"].tolist() == [[1] * expected]


@pytest.mark.parametrize("text", [None, 17])
def test_nonstring_transcript_is_rejected(record, tokenizer, text):
    with pytest.raises(ValueError, match="string matched_transcript"):
        make_collator(config())([{**record, "matched_transcript": text}])


def test_missing_transcript_is_rejected(record, tokenizer):
    record.pop("matched_transcript")
    with pytest.raises(ValueError, match="string matched_transcript"):
        make_collator(config())([record])


def test_pinned_tokenizer_and_model_context_loading(record, tokenizer, monkeypatch):
    from transformers import WhisperConfig, WhisperFeatureExtractor

    feature_extractor = WhisperFeatureExtractor(feature_size=8, chunk_length=0.32)
    feature_extractor.n_samples = 5120
    loaded = []

    def load_config(name, **kwargs):
        loaded.append((name, kwargs))
        return WhisperConfig(max_target_positions=12)

    monkeypatch.setattr(WhisperConfig, "from_pretrained", load_config)
    monkeypatch.setattr(WhisperFeatureExtractor, "from_pretrained", lambda *args, **kwargs: feature_extractor)
    cfg = config(pretrained=True, revision="pinned-revision", local_files_only=True, cache_dir="/unused/cache")
    collator = make_collator(cfg, max_length=256)
    assert collator.decoder_max_length == 12
    assert loaded == tokenizer.loads == [("tiny-offline-whisper", {
        "local_files_only": True, "revision": "pinned-revision", "cache_dir": "/unused/cache"})]
    assert collator([record])["inputs"]["decoder_input_ids"].shape[1] == 12


def test_tokenizer_load_failure_is_not_replaced(monkeypatch):
    from transformers import WhisperTokenizer

    def fail(*args, **kwargs):
        raise OSError("pinned tokenizer unavailable")

    monkeypatch.setattr(WhisperTokenizer, "from_pretrained", fail)
    with pytest.raises(OSError, match="pinned tokenizer unavailable"):
        make_collator(config())


@pytest.mark.parametrize("overrides, length, message", [
    ({"prompt_prefix_style": "sot_native"}, 256, "legacy_eos"),
    ({"prompt_text": None}, 256, "prompt_text"),
    ({}, 1, "prefix and suffix"),
])
def test_invalid_decoder_protocol_is_rejected(tokenizer, overrides, length, message):
    with pytest.raises(ValueError, match=message):
        make_collator(config(**overrides), max_length=length)


def test_encoder_only_audio_keeps_existing_input_contract(record):
    cfg = config()
    del cfg["architecture"]
    result = make_collator(cfg)([record])
    assert set(result["inputs"]) == {"input_features", "attention_mask"}
