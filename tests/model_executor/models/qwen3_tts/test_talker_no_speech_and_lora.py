# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-TTS talker: the silent end of a reply with nothing to speak, and the
LoRA declarations a per-request voice adapter needs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import (
    Qwen3TTSTalkerForConditionalGeneration,
    talker_reply_is_empty,
)
from vllm_omni.model_executor.models.qwen3_tts.talker_sampler import Qwen3TTSTalkerSampler
from vllm_omni.model_executor.models.qwen3_tts.voice_adapter import convert_qwen3_tts_voice_adapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

EOS = 2150


def _sampler(no_speech: set[str], min_tokens: dict[int, int]) -> Qwen3TTSTalkerSampler:
    sampler = object.__new__(Qwen3TTSTalkerSampler)
    sampler._talker = SimpleNamespace(_codec_eos_token_id=EOS)
    sampler._no_speech = no_speech
    sampler._no_speech_left = {}
    slots = np.zeros(8, dtype=np.int64)
    for slot, value in min_tokens.items():
        slots[slot] = value
    sampler._min_tokens_by_slot = slots
    return sampler


def _batch(req_ids, *, slots=None, unfinished=()):
    n = len(req_ids)
    prefill = np.full(n, 10)
    computed = np.array([5 if i in unfinished else 10 for i in range(n)])
    return SimpleNamespace(
        num_reqs=n,
        req_ids=list(req_ids),
        idx_mapping_np=np.array(slots if slots is not None else range(n)),
        num_computed_prefill_tokens_np=computed,
        num_scheduled_tokens=np.zeros(n, dtype=np.int64),
        prefill_len_np=prefill,
    )


def _output(tokens):
    return SimpleNamespace(sampled_token_ids=torch.tensor(tokens, dtype=torch.long).reshape(-1, 1))


def test_no_speech_row_samples_the_eos_and_others_are_untouched():
    no_speech = {"silent"}
    sampler = _sampler(no_speech, {0: 0, 1: 0})
    out = sampler._end_no_speech(_output([7, 8]), _batch(["speaks", "silent"]))
    assert out.sampled_token_ids.flatten().tolist() == [7, EOS]
    assert no_speech == set()


def test_no_speech_lasts_min_tokens_steps():
    no_speech = {"silent"}
    sampler = _sampler(no_speech, {3: 2})
    batch = _batch(["silent"], slots=[3])
    assert sampler._end_no_speech(_output([9]), batch).sampled_token_ids.item() == EOS
    assert no_speech == {"silent"}
    assert sampler._end_no_speech(_output([9]), batch).sampled_token_ids.item() == EOS
    assert no_speech == set() and sampler._no_speech_left == {}


def test_unfinished_chunked_prefill_does_not_use_up_a_step():
    no_speech = {"silent"}
    sampler = _sampler(no_speech, {0: 0})
    sampler._end_no_speech(_output([9]), _batch(["silent"], unfinished=(0,)))
    assert no_speech == {"silent"}


def test_rows_that_are_not_one_per_request_are_left_alone():
    sampler = _sampler({"silent"}, {0: 0})
    out = sampler._end_no_speech(_output([9, 9]), _batch(["silent"]))
    assert out.sampled_token_ids.flatten().tolist() == [9, 9]


def test_reply_is_empty_only_when_the_handoff_says_so():
    assert talker_reply_is_empty({"meta": {"talker_no_speech": True}})
    assert not talker_reply_is_empty({"meta": {"talker_no_speech": True, "resumable": True}})
    assert not talker_reply_is_empty({"meta": {}})
    assert not talker_reply_is_empty({})


def test_talker_declares_lora_for_its_backbone_only():
    cls = Qwen3TTSTalkerForConditionalGeneration
    assert cls.supports_lora is True
    assert cls.embedding_modules == {}
    assert cls.packed_modules_mapping["qkv_proj"] == ["q_proj", "k_proj", "v_proj"]
    assert cls.lora_skip_prefixes == ["code_predictor."]
    # vLLM's runtime check: the instance must satisfy its SupportsLoRA protocol.
    from vllm.model_executor.models.interfaces import supports_lora

    assert supports_lora(cls)
    assert supports_lora(object.__new__(cls))
    # A PEFT key on the full checkpoint maps onto the backbone.
    mapped = cls.hf_to_vllm_mapper.apply_list(["talker.model.layers.3.self_attn.q_proj"])
    assert mapped == ["model.layers.3.self_attn.q_proj"]


def _trainer_adapter(path: Path, layers: int, *, drop=None) -> Path:
    names, a_list, b_list = [], [], []
    for layer in range(layers):
        for proj, out in (("q_proj", 8), ("k_proj", 4), ("v_proj", 4), ("o_proj", 8)):
            name = f"model.layers.{layer}.self_attn.{proj}"
            if name == drop:
                continue
            names.append(name)
            a_list.append(torch.randn(2, 8))
            b_list.append(torch.randn(out, 2))
    path.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"meta": {"scope": "attn", "rank": 2, "alpha": 2, "seed": 0}, "names": names, "A": a_list, "B": b_list},
        path / "adapter.pt",
    )
    return path


def test_converter_writes_peft_keys_on_the_full_checkpoint(tmp_path):
    source = _trainer_adapter(tmp_path / "ckpt", 2)
    out = convert_qwen3_tts_voice_adapter(source, tmp_path / "peft", num_layers=2)
    tensors = load_file(out / "adapter_model.safetensors")
    assert len(tensors) == 16
    saved = torch.load(source / "adapter.pt", weights_only=True)
    key = "base_model.model.talker.model.layers.1.self_attn.k_proj"
    index = saved["names"].index("model.layers.1.self_attn.k_proj")
    assert torch.equal(tensors[f"{key}.lora_A.weight"], saved["A"][index])
    assert torch.equal(tensors[f"{key}.lora_B.weight"], saved["B"][index])
    config = (out / "adapter_config.json").read_text()
    assert '"r": 2' in config and '"lora_alpha": 2.0' in config


def test_converter_refuses_a_missing_projection_or_layer_count(tmp_path):
    source = _trainer_adapter(tmp_path / "ckpt", 2, drop="model.layers.1.self_attn.v_proj")
    with pytest.raises(ValueError, match="layers \\[1\\]"):
        convert_qwen3_tts_voice_adapter(source, tmp_path / "peft")
    source = _trainer_adapter(tmp_path / "ok", 2)
    with pytest.raises(ValueError, match="talker has 3"):
        convert_qwen3_tts_voice_adapter(source, tmp_path / "peft2", num_layers=3)


def test_a_new_request_in_the_slot_starts_a_fresh_countdown():
    """An abort between the forced steps leaves a countdown; the slot's next
    request (same or reused id) must get the full min_tokens steps again."""
    no_speech = {"silent"}
    sampler = _sampler(no_speech, {0: 2})
    sampler.base_sampler = SimpleNamespace(add_request=lambda req_idx, params: None)
    sampler._enabled = False
    batch = _batch(["silent"])
    sampler._end_no_speech(_output([9]), batch)
    assert sampler._no_speech_left == {0: 1}
    # Aborted here; the slot is reused by a new request with the same id.
    sampler.add_request(0, SimpleNamespace(min_tokens=2))
    assert sampler._no_speech_left == {}
    sampler._end_no_speech(_output([9]), batch)
    assert no_speech == {"silent"}
    sampler._end_no_speech(_output([9]), batch)
    assert no_speech == set()
