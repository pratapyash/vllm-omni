# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Text Thinker -> Qwen3-Omni Talker pipelines and their bundled deploy YAMLs."""

import dataclasses
import importlib
import json
from types import SimpleNamespace

import pytest

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import (
    _apply_platform_overrides,
    load_deploy_config,
    merge_pipeline_deploy,
    resolve_deploy_yaml,
)
from vllm_omni.distributed.omni_connectors import load_omni_transfer_config
from vllm_omni.engine.stage_init_utils import get_stage_connector_spec
from vllm_omni.model_executor.models.qwen2_5_omni.pipeline import QWEN2_5_OMNI_PIPELINE
from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE
from vllm_omni.model_executor.stage_input_processors.text_thinker_talker import TALKER_MODEL_KEY
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

FAMILIES = {
    "qwen2_5_omni": "Qwen2_5OmniForConditionalGeneration",
    "voxtral": "VoxtralForConditionalGeneration",
    "gemma4": "Gemma4ForConditionalGeneration",
    "qwen3_5": "Qwen3_5ForConditionalGeneration",
}
TALKER = "Qwen/Qwen3-Omni-30B-A3B-Instruct"


def _key(family: str) -> str:
    return f"text_thinker_talker_{family}"


def _deploy(monkeypatch, family: str):
    # Resolve the CUDA profile even when this test runs on a different host.
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    path = get_deploy_config_path(f"{_key(family)}.yaml")
    return path, _apply_platform_overrides(load_deploy_config(path), platform="cuda")


def _fields(stage, *skip):
    return {f.name: getattr(stage, f.name) for f in dataclasses.fields(stage) if f.name not in skip}


@pytest.mark.parametrize("family", FAMILIES)
def test_pipeline_is_registered(family):
    pipeline = OMNI_PIPELINES[_key(family)]
    assert pipeline.model_type == _key(family)
    assert pipeline.model_arch == FAMILIES[family]
    assert pipeline.default_deploy_config_name == f"{_key(family)}.yaml"
    assert pipeline.duplex_plugin is None
    assert [stage.model_stage for stage in pipeline.stages][1:] == ["talker", "code2wav"]


@pytest.mark.parametrize("family", FAMILIES)
def test_talker_and_code2wav_are_qwen3_omni_stages(family):
    stages = OMNI_PIPELINES[_key(family)].stages
    talker, code2wav = QWEN3_OMNI_PIPELINE.get_stage(1), QWEN3_OMNI_PIPELINE.get_stage(2)
    assert _fields(stages[1], "model_arch", "sync_process_input_func") == _fields(
        talker, "model_arch", "sync_process_input_func"
    )
    assert _fields(stages[2], "model_arch") == _fields(code2wav, "model_arch")
    assert stages[1].sync_process_input_func is None
    for stage in stages[1:]:
        assert stage.model_arch == "Qwen3OmniMoeForConditionalGeneration"
        assert stage.supports_native_mrv2_data_plane is True
        assert stage.supports_duplex_mrv2 is True
    assert stages[1].recompute_preemption == "fail"


@pytest.mark.parametrize("family", FAMILIES)
def test_thinker_stage_feeds_the_talker_on_the_native_data_plane(family):
    thinker = OMNI_PIPELINES[_key(family)].get_stage(0)
    assert thinker.model_arch == FAMILIES[family]
    assert thinker.supports_native_mrv2_data_plane is True
    assert thinker.final_output_type == "text"
    assert thinker.owns_tokenizer is True
    assert thinker.custom_process_next_stage_input_func is None
    module, _, name = thinker.async_chunk_process_next_stage_input_func.rpartition(".")
    processor = getattr(importlib.import_module(module), name)
    assert processor.__name__ == f"{family}_thinker2talker_async_chunk"
    assert processor._requires_full_token_history is True


def test_qwen2_5_omni_thinker_keeps_its_own_stage_definition():
    thinker = OMNI_PIPELINES[_key("qwen2_5_omni")].get_stage(0)
    upstream = QWEN2_5_OMNI_PIPELINE.get_stage(0)
    skip = ("model_arch", "custom_process_next_stage_input_func", "async_chunk_process_next_stage_input_func")
    assert _fields(thinker, *skip) == _fields(upstream, *skip)
    assert thinker.model_stage == "thinker"


def test_stock_pipelines_are_untouched():
    assert QWEN3_OMNI_PIPELINE.get_stage(1).model_arch is None
    assert QWEN3_OMNI_PIPELINE.get_stage(1).sync_process_input_func.endswith(".thinker2talker_token_only")
    assert QWEN2_5_OMNI_PIPELINE.get_stage(0).custom_process_next_stage_input_func.endswith(
        ".thinker2talker_full_payload"
    )
    assert OMNI_PIPELINES["qwen3_omni_moe"] is not None
    assert all(
        stage.async_chunk_process_next_stage_input_func is None
        or "text_thinker_talker" not in stage.async_chunk_process_next_stage_input_func
        for key, pipeline in OMNI_PIPELINES.items()
        if not key.startswith(("text_thinker_talker_", "text_thinker_qwen3_tts_")) and not callable(pipeline)
        for stage in pipeline.stages
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_deploy_yaml_contract(monkeypatch, family):
    _, deploy = _deploy(monkeypatch, family)
    assert deploy.pipeline == _key(family)
    assert deploy.async_chunk is True
    assert deploy.model_runner == "v2"
    stages = merge_pipeline_deploy(OMNI_PIPELINES[_key(family)], deploy)
    args = [stage.yaml_engine_args for stage in stages]
    assert [a["use_v2_model_runner"] for a in args] == [True, True, True]
    assert [a["supports_native_mrv2_data_plane"] for a in args] == [True, True, True]
    assert [a["async_chunk"] for a in args] == [True, True, True]
    assert args[1]["recompute_preemption"] == "fail"
    assert args[0]["custom_process_next_stage_input_func"].endswith(f".{family}_thinker2talker_async_chunk")
    assert args[1]["custom_process_next_stage_input_func"].endswith(".talker2code2wav_async_chunk")
    # Stage 0 serves the model the user passes; stages 1-2 load the Talker.
    assert "model" not in args[0] and "hf_overrides" not in args[0]
    for stage_args in args[1:]:
        assert stage_args["model"] == TALKER
        assert stage_args["hf_overrides"] == {"async_chunk_prewarm_prompt_len": 9}
    assert args[1]["enable_prefix_caching"] is False
    assert args[0]["compilation_config"]["cudagraph_capture_sizes"] == list(range(1, args[0]["max_num_seqs"] + 1))
    assert args[1]["compilation_config"]["cudagraph_capture_sizes"] == list(range(1, 33))
    assert args[2]["enforce_eager"] is True


def test_qwen2_5_omni_deploy_sizing(monkeypatch):
    _, deploy = _deploy(monkeypatch, "qwen2_5_omni")
    args = merge_pipeline_deploy(OMNI_PIPELINES[_key("qwen2_5_omni")], deploy)[0].yaml_engine_args
    assert args["max_num_seqs"] == 8
    assert args["enable_prefix_caching"] is True
    assert args["kv_cache_memory_bytes"] == 4 * 1024**3
    assert args["limit_mm_per_prompt"] == {"audio": 1, "image": 0, "video": 0}


def test_qwen3_5_stage0_is_text_only(monkeypatch):
    """Qwen3.5 reads the turn as text: the only family whose stage 0 takes no
    multimodal data, with every modality limit 0 and its two stop ids."""
    for family in FAMILIES:
        thinker = OMNI_PIPELINES[_key(family)].get_stage(0)
        assert thinker.requires_multimodal_data is (family != "qwen3_5")
    thinker = OMNI_PIPELINES[_key("qwen3_5")].get_stage(0)
    assert thinker.model_stage == "text_thinker"
    assert thinker.engine_output_type == "text"
    _, deploy = _deploy(monkeypatch, "qwen3_5")
    args = merge_pipeline_deploy(OMNI_PIPELINES[_key("qwen3_5")], deploy)[0].yaml_engine_args
    assert args["limit_mm_per_prompt"] == {"audio": 0, "image": 0, "video": 0}
    sampling = deploy.stages[0].default_sampling_params
    # <|im_end|> and <|endoftext|>; no seed, so a retried turn is sampled anew.
    assert sampling["stop_token_ids"] == [248046, 248044]
    assert "seed" not in sampling


@pytest.mark.parametrize("family", FAMILIES)
def test_typed_config_matches(monkeypatch, family):
    _, deploy = _deploy(monkeypatch, family)
    config = VllmOmniConfig.from_pipeline_config(
        OMNI_PIPELINES[_key(family)], user_deploy_config=deploy, cli_overrides={"model": "/models/thinker"}
    )
    thinker, talker, code2wav = (config.stage_by_id(i) for i in range(3))
    assert thinker.model_config.model == "/models/thinker"
    assert thinker.model_config.hf_overrides is None
    for stage in (talker, code2wav):
        assert stage.model_config.model == TALKER
        assert stage.model_config.hf_overrides == {"async_chunk_prewarm_prompt_len": 9}
    assert all(stage.model_config.use_v2_model_runner for stage in (thinker, talker, code2wav))
    assert thinker.custom_process_next_stage_input_func.endswith(f".{family}_thinker2talker_async_chunk")


@pytest.mark.parametrize("family", FAMILIES)
def test_stage0_connector_names_the_talker_checkpoint(monkeypatch, family):
    path, _ = _deploy(monkeypatch, family)
    transfer = load_omni_transfer_config(config_dict=resolve_deploy_yaml(path))
    producer = get_stage_connector_spec(transfer, stage_id=0, async_chunk=True)
    assert producer["name"] == "SharedMemoryConnector"
    assert producer["extra"]["role"] == "sender"
    assert producer["extra"][TALKER_MODEL_KEY] == TALKER
    consumer = get_stage_connector_spec(transfer, stage_id=1, async_chunk=True)
    assert consumer["extra"]["codec_chunk_frames"] == 25


def test_overlay_moves_the_talker_checkpoint(monkeypatch, tmp_path):
    """A deployment overlay points stages 1-2 and the handoff at its own Talker."""
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    base = get_deploy_config_path(f"{_key('qwen2_5_omni')}.yaml")
    overlay = tmp_path / "arm.yaml"
    overlay.write_text(
        f"base_config: {base}\n"
        "connectors:\n"
        "  connector_of_shared_memory:\n"
        "    extra:\n"
        "      talker_model: /models/talker\n"
        "stages:\n"
        "  - stage_id: 1\n"
        "    model: /models/talker\n"
        "  - stage_id: 2\n"
        "    model: /models/talker\n"
    )
    deploy = _apply_platform_overrides(load_deploy_config(overlay), platform="cuda")
    args = [stage.yaml_engine_args for stage in merge_pipeline_deploy(OMNI_PIPELINES[_key("qwen2_5_omni")], deploy)]
    for stage_args in args[1:]:
        assert stage_args["model"] == "/models/talker"
        assert stage_args["hf_overrides"] == {"async_chunk_prewarm_prompt_len": 9}
    transfer = load_omni_transfer_config(config_dict=resolve_deploy_yaml(overlay))
    extra = get_stage_connector_spec(transfer, stage_id=0, async_chunk=True)["extra"]
    assert extra[TALKER_MODEL_KEY] == "/models/talker"
    assert extra["codec_chunk_frames"] == 25


# ----- Stage 0 thinking: a per-stage reasoning parser for thinking_token_budget


def _stage_engine_args(stage):
    from vllm_omni.engine import stage_init_utils

    return stage_init_utils.build_engine_args_dict_from_omni_stage_config(stage, model="/models/thinker")


def test_qwen3_5_deploy_sets_the_qwen3_reasoning_parser_on_stage0_only(monkeypatch):
    """thinking_token_budget needs a reasoning config on the stage that thinks."""
    from vllm_omni.engine import stage_init_utils

    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda engine_args: None)
    _, deploy = _deploy(monkeypatch, "qwen3_5")
    config = VllmOmniConfig.from_pipeline_config(
        OMNI_PIPELINES[_key("qwen3_5")], user_deploy_config=deploy, cli_overrides={"model": "/models/thinker"}
    )
    thinker, talker, code2wav = (config.stage_by_id(i) for i in range(3))
    assert thinker.reasoning_parser == "qwen3"
    # The budget's forced end: a transition sentence, then the closing marker.
    end = _stage_engine_args(thinker)["reasoning_config"]["reasoning_end_str"]
    assert end.startswith("\n\nConsidering the limited time") and end.endswith("</think>\n\n")
    assert talker.reasoning_parser is None and code2wav.reasoning_parser is None
    assert _stage_engine_args(thinker)["reasoning_parser"] == "qwen3"
    assert "reasoning_parser" not in _stage_engine_args(talker)


def test_stage_reasoning_config_reaches_the_engine_args_as_a_reasoning_config(monkeypatch, tmp_path):
    """A stage's reasoning_config (for example the text forced when the budget
    runs out) becomes vLLM's ReasoningConfig, which EngineArgs then completes
    with the stage's reasoning_parser."""
    from vllm.config.reasoning import ReasoningConfig
    from vllm.engine.arg_utils import EngineArgs

    from vllm_omni.engine import stage_init_utils

    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda engine_args: None)
    end = "\n\nTime to answer.\n</think>\n\n"
    deploy_path = tmp_path / "thinking.yaml"
    deploy_path.write_text(
        "pipeline: text_thinker_talker_qwen3_5\n"
        "stages:\n"
        "  - stage_id: 0\n"
        "    reasoning_parser: qwen3\n"
        "    reasoning_config:\n"
        f"      reasoning_end_str: {json.dumps(end)}\n"
    )
    config = VllmOmniConfig.from_pipeline_config(
        OMNI_PIPELINES[_key("qwen3_5")],
        deploy_config_path=str(deploy_path),
        cli_overrides={"model": "/models/thinker"},
    )

    args = _stage_engine_args(config.stage_by_id(0))

    # The engine args keep the mapping, as the legacy path does; the engine
    # builder turns it into vLLM's ReasoningConfig (coerce_reasoning_config).
    assert args["reasoning_config"] == {"reasoning_end_str": end}
    coerced = stage_init_utils.coerce_reasoning_config(dict(args))
    assert isinstance(coerced["reasoning_config"], ReasoningConfig)
    assert coerced["reasoning_config"].reasoning_end_str == end
    # EngineArgs' own step, on a plain object: constructing EngineArgs resolves
    # its default model from the hub.
    engine_args = SimpleNamespace(
        reasoning_parser=coerced["reasoning_parser"], reasoning_config=coerced["reasoning_config"]
    )
    EngineArgs._set_default_reasoning_config_args(engine_args)
    assert engine_args.reasoning_config.reasoning_parser == "qwen3"
    assert "reasoning_config" not in _stage_engine_args(config.stage_by_id(1))
