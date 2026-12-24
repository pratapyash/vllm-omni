# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Which stages of an omni pipeline a LoRA request reaches.

Each LLM stage is a vLLM engine with its own LoRA slots. A request names one
adapter, as with vLLM, and the adapter's weight names say which stages it is
for: weights under thinker.* go to the thinker stage(s), talker.* to the talker.
An adapter with no stage-prefixed weights goes to the entry stage. A
stage_lora_requests entry names one stage's adapter and overrides the routed one.
"""

import logging
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from vllm.lora.request import LoRARequest

from vllm_omni.lora.stage_routing import StageLoRAInfo, adapter_stage_names, route_stage_lora_requests
from vllm_omni.model_executor.models.text_thinker_talker.pipeline import (
    TEXT_THINKER_TALKER_GEMMA4_PIPELINE,
    TEXT_THINKER_TALKER_QWEN2_5_OMNI_PIPELINE,
    TEXT_THINKER_TALKER_QWEN3_5_PIPELINE,
    TEXT_THINKER_TALKER_VOXTRAL_PIPELINE,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_QWEN3_OMNI = (
    StageLoRAInfo("thinker", lora_enabled=True),
    StageLoRAInfo("talker", lora_enabled=True),
    StageLoRAInfo("code2wav", lora_enabled=False),
)
_W = torch.zeros(2, 2)


def _adapter(tmp_path: Path, name: str, *keys: str, fmt: str = "safetensors") -> LoRARequest:
    adapter_dir = tmp_path / name
    adapter_dir.mkdir()
    tensors = {f"base_model.model.{key}.lora_A.weight": _W.clone() for key in keys}
    if fmt == "safetensors":
        save_file(tensors, adapter_dir / "adapter_model.safetensors")
    else:
        torch.save(tensors, adapter_dir / "adapter_model.bin")
    (adapter_dir / "adapter_config.json").write_text("{}")
    return LoRARequest(name, abs(hash(name)) % 1000 + 1, str(adapter_dir))


_THINKER_KEY = "thinker.model.layers.0.self_attn.q_proj"
_TALKER_KEY = "talker.model.layers.0.self_attn.q_proj"
_PREDICTOR_KEY = "talker.code_predictor.model.layers.0.self_attn.q_proj"
_TEXT_KEY = "model.layers.0.self_attn.q_proj"


def _route(lora_request=None, stage_lora_requests=None, *, stages=_QWEN3_OMNI, entry=0, final=2):
    return route_stage_lora_requests(
        lora_request, stage_lora_requests, stages=stages, entry_stage_id=entry, final_stage_id=final
    )


# ---------------------------------------------------------------------------
# What an adapter is for
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["safetensors", "bin"])
def test_adapter_stage_names_are_the_top_level_weight_prefixes(tmp_path: Path, fmt: str) -> None:
    request = _adapter(tmp_path, "full", _THINKER_KEY, _TALKER_KEY, _PREDICTOR_KEY, fmt=fmt)

    assert adapter_stage_names(request) == {"thinker", "talker"}


def test_keys_without_the_peft_prefix_are_read_the_same(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "bare"
    adapter_dir.mkdir()
    save_file({f"{_TALKER_KEY}.lora_A.weight": _W}, adapter_dir / "adapter_model.safetensors")

    assert adapter_stage_names(LoRARequest("bare", 1, str(adapter_dir))) == {"talker"}


def test_unreadable_adapter_has_no_stage_names(tmp_path: Path) -> None:
    assert adapter_stage_names(LoRARequest("missing", 1, str(tmp_path / "missing"))) is None


def test_rewritten_adapter_is_read_again(tmp_path: Path) -> None:
    request = _adapter(tmp_path, "rewritten", _THINKER_KEY)
    assert adapter_stage_names(request) == {"thinker"}

    weights = Path(request.lora_path) / "adapter_model.safetensors"
    save_file({f"base_model.model.{_TALKER_KEY}.lora_A.weight": _W}, weights)
    stat = weights.stat()
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    assert adapter_stage_names(request) == {"talker"}


# ---------------------------------------------------------------------------
# lora_request: the adapter's own stages
# ---------------------------------------------------------------------------


def test_thinker_adapter_reaches_the_thinker_only(tmp_path: Path) -> None:
    request = _adapter(tmp_path, "thinker", _THINKER_KEY)

    assert _route(request) == {0: request}


def test_talker_adapter_reaches_the_talker_only(tmp_path: Path) -> None:
    request = _adapter(tmp_path, "voice", _TALKER_KEY)

    assert _route(request) == {1: request}


def test_full_model_adapter_reaches_every_stage_it_has_weights_for(tmp_path: Path) -> None:
    request = _adapter(tmp_path, "full", _THINKER_KEY, _TALKER_KEY, _PREDICTOR_KEY)

    assert _route(request) == {0: request, 1: request}


@pytest.mark.parametrize("make", ["text-only", "unreadable"])
def test_adapter_without_stage_weights_reaches_the_entry_stage(tmp_path: Path, make: str) -> None:
    if make == "text-only":
        request = _adapter(tmp_path, "text", _TEXT_KEY, "lm_head")
    else:
        request = LoRARequest("unreadable", 5, str(tmp_path / "missing"))

    assert _route(request) == {0: request}
    assert _route(request, entry=1) == {1: request}


def test_adapter_for_a_stage_that_does_not_run_is_not_routed(tmp_path: Path) -> None:
    """A text-only request ends at the thinker: a voice adapter has nothing to act on."""
    request = _adapter(tmp_path, "voice", _TALKER_KEY)

    assert _route(request, final=0) == {}


def test_stage_before_the_entry_stage_is_not_routed(tmp_path: Path) -> None:
    request = _adapter(tmp_path, "full", _THINKER_KEY, _TALKER_KEY)

    assert _route(request, entry=1) == {1: request}


def test_every_stage_of_a_name_gets_the_adapter(tmp_path: Path) -> None:
    """Prefill/decode split: two thinker stages."""
    stages = (
        StageLoRAInfo("thinker", lora_enabled=True),
        StageLoRAInfo("thinker", lora_enabled=True),
        StageLoRAInfo("talker", lora_enabled=True),
    )
    request = _adapter(tmp_path, "thinker", _THINKER_KEY)

    assert _route(request, stages=stages) == {0: request, 1: request}


def test_stage_without_lora_is_skipped_with_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    stages = (StageLoRAInfo("thinker", lora_enabled=True), StageLoRAInfo("talker", lora_enabled=False))
    request = _adapter(tmp_path, "full-warn", _THINKER_KEY, _TALKER_KEY)

    with caplog.at_level(logging.WARNING):
        assert _route(request, stages=stages, final=1) == {0: request}

    assert "talker" in caplog.text and "LoRA" in caplog.text


def test_adapter_whose_stages_all_lack_lora_is_rejected(tmp_path: Path) -> None:
    stages = (StageLoRAInfo("thinker", lora_enabled=True), StageLoRAInfo("talker", lora_enabled=False))
    request = _adapter(tmp_path, "voice", _TALKER_KEY)

    with pytest.raises(ValueError, match="stage 1 \\(talker\\).*does not have LoRA enabled"):
        _route(request, stages=stages, final=1)


def test_non_lora_request_values_stay_on_the_entry_stage() -> None:
    stacked = [LoRARequest("a", 1, "/a"), LoRARequest("b", 2, "/b")]

    assert _route(stacked, entry=0) == {0: stacked}


def test_no_adapters_route_nothing() -> None:
    assert _route(None, None) == {}
    assert _route(None, {}) == {}


# ---------------------------------------------------------------------------
# stage_lora_requests: one stage's adapter, named explicitly
# ---------------------------------------------------------------------------


def test_stage_entry_overrides_the_routed_adapter(tmp_path: Path) -> None:
    full = _adapter(tmp_path, "full", _THINKER_KEY, _TALKER_KEY)
    voice = _adapter(tmp_path, "voice", _TALKER_KEY)

    assert _route(full, {1: voice}) == {0: full, 1: voice}


def test_stage_entries_may_name_the_entry_stage() -> None:
    thinker = LoRARequest("rl", 1, "/rl")
    voice = LoRARequest("voice", 2, "/voice")

    assert _route(None, {0: thinker, 1: voice}) == {0: thinker, 1: voice}


@pytest.mark.parametrize(
    ("stage_lora_requests", "entry", "match"),
    [
        pytest.param({0: LoRARequest("a", 1, "/a")}, 1, "runs before the entry stage 1", id="before-entry"),
        pytest.param({2: LoRARequest("a", 1, "/a")}, 0, "stage 2 does not have LoRA enabled", id="no-lora"),
        pytest.param({3: LoRARequest("a", 1, "/a")}, 0, "no stage 3", id="unknown"),
        pytest.param({"1": LoRARequest("a", 1, "/a")}, 0, "no stage 1", id="string-id"),
        pytest.param({1: "voice"}, 0, "must be a LoRARequest", id="not-a-request"),
    ],
)
def test_invalid_stage_entries_are_rejected(stage_lora_requests: dict, entry: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _route(None, stage_lora_requests, entry=entry)


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


def test_hub_adapter_is_read_from_the_local_cache_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A hub repo id is looked up in the local HF cache once per adapter, never downloaded."""
    local = _adapter(tmp_path, "hub-voice", _TALKER_KEY)
    calls: list[str] = []

    def cached(repo_id: str) -> str:
        calls.append(repo_id)
        return local.lora_path

    monkeypatch.setattr("vllm_omni.lora.stage_routing._cached_hub_snapshot", cached)
    request = LoRARequest("hub-voice", 77, "org/hub-voice")

    assert _route(request) == {1: request}
    assert _route(request) == {1: request}
    assert calls == ["org/hub-voice"]


def test_hub_adapter_not_yet_cached_is_looked_up_again(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A cache miss routes to the entry stage and is not remembered: once a
    stage has downloaded the adapter, the next request routes by its weights."""
    local = _adapter(tmp_path, "hub-late", _TALKER_KEY)
    snapshots: list[str | None] = [None, local.lora_path]
    monkeypatch.setattr("vllm_omni.lora.stage_routing._cached_hub_snapshot", lambda repo_id: snapshots.pop(0))
    request = LoRARequest("hub-late", 79, "org/hub-late")

    assert _route(request) == {0: request}
    assert _route(request) == {1: request}


def test_hub_lookup_never_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    seen: list[dict] = []

    def snapshot_download(**kwargs):
        seen.append(kwargs)
        raise FileNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    from vllm_omni.lora.stage_routing import _cached_hub_snapshot

    assert _cached_hub_snapshot("org/never-cached") is None
    assert seen == [{"repo_id": "org/never-cached", "local_files_only": True}]


def test_unreadable_adapter_warns_once(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    request = LoRARequest("remote-only", 78, str(tmp_path / "not-here"))

    with caplog.at_level(logging.WARNING):
        _route(request)
        _route(request)

    assert caplog.text.count("remote-only") == 1
    assert "stage_lora_requests" in caplog.text


def test_plain_adapter_reaches_every_stage_of_the_entry_stage_name(tmp_path: Path) -> None:
    """Prefill/decode split: a model.* adapter serves both thinker stages."""
    stages = (
        StageLoRAInfo("thinker", lora_enabled=True),
        StageLoRAInfo("thinker", lora_enabled=True),
        StageLoRAInfo("talker", lora_enabled=True),
    )
    request = _adapter(tmp_path, "plain", _TEXT_KEY)

    assert _route(request, stages=stages) == {0: request, 1: request}


def test_stage_without_lora_warns_once_per_adapter(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    stages = (StageLoRAInfo("thinker", lora_enabled=True), StageLoRAInfo("talker", lora_enabled=False))
    request = _adapter(tmp_path, "full-once", _THINKER_KEY, _TALKER_KEY)

    with caplog.at_level(logging.WARNING):
        _route(request, stages=stages, final=1)
        _route(request, stages=stages, final=1)

    assert caplog.text.count("full-once") == 1


def test_stage_lora_requests_must_be_a_mapping() -> None:
    with pytest.raises(ValueError, match="must map stage ids"):
        _route(None, [LoRARequest("a", 1, "/a")])


# ---------------------------------------------------------------------------
# Text-thinker-talker pipelines: another family's thinker, the Qwen3-Omni talker
# ---------------------------------------------------------------------------

# Qwen3.5 checkpoint names: full attention and the linear-attention (GDN) layers.
_QWEN3_5_KEYS = (
    "model.language_model.layers.3.self_attn.q_proj",
    "model.language_model.layers.0.linear_attn.in_proj_qkv",
    "model.language_model.layers.0.linear_attn.in_proj_z",
    "model.language_model.layers.0.linear_attn.out_proj",
    "model.language_model.layers.0.mlp.gate_proj",
)


def _text_thinker_stages(pipeline) -> tuple[StageLoRAInfo, ...]:
    return tuple(
        StageLoRAInfo(stage.model_stage, lora_enabled=stage.model_stage != "code2wav") for stage in pipeline.stages
    )


_TEXT_THINKER_PIPELINES = pytest.mark.parametrize(
    "pipeline",
    [
        TEXT_THINKER_TALKER_QWEN3_5_PIPELINE,
        TEXT_THINKER_TALKER_VOXTRAL_PIPELINE,
        TEXT_THINKER_TALKER_GEMMA4_PIPELINE,
        TEXT_THINKER_TALKER_QWEN2_5_OMNI_PIPELINE,
    ],
    ids=lambda pipeline: pipeline.model_type,
)


@_TEXT_THINKER_PIPELINES
def test_thinker_family_adapter_reaches_stage_zero_only(tmp_path: Path, pipeline) -> None:
    request = _adapter(tmp_path, "qwen3_5", *_QWEN3_5_KEYS)

    assert _route(request, stages=_text_thinker_stages(pipeline)) == {0: request}


@_TEXT_THINKER_PIPELINES
def test_voice_adapter_reaches_the_qwen3_omni_talker(tmp_path: Path, pipeline) -> None:
    request = _adapter(tmp_path, "voice", _TALKER_KEY)

    assert _route(request, stages=_text_thinker_stages(pipeline)) == {1: request}
    assert _route(request, stages=_text_thinker_stages(pipeline), final=0) == {}


@_TEXT_THINKER_PIPELINES
def test_thinker_adapter_and_voice_adapter_in_one_request(tmp_path: Path, pipeline) -> None:
    thinker = _adapter(tmp_path, "qwen3_5", *_QWEN3_5_KEYS)
    voice = _adapter(tmp_path, "voice", _TALKER_KEY)
    stages = _text_thinker_stages(pipeline)

    assert _route(thinker, {1: voice}, stages=stages) == {0: thinker, 1: voice}
    assert _route(voice, {0: thinker}, stages=stages) == {0: thinker, 1: voice}


def test_unprefixed_weights_beside_stage_weights_are_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """One file with a Qwen3.5 thinker part and a talker part: only the talker part has a stage."""
    stages = _text_thinker_stages(TEXT_THINKER_TALKER_QWEN3_5_PIPELINE)
    request = _adapter(tmp_path, "mixed", *_QWEN3_5_KEYS, _TALKER_KEY)

    with caplog.at_level(logging.WARNING):
        assert _route(request, stages=stages) == {1: request}

    assert "'model'" in caplog.text and "stage_lora_requests" in caplog.text
