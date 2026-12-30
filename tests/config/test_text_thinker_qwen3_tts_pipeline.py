# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Text Thinker (Qwen3.5) -> Qwen3-TTS pipeline and its bundled deploy YAML."""

import pytest
import yaml

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config, merge_pipeline_deploy
from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_PIPELINE
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

KEY = "text_thinker_qwen3_tts_qwen3_5"
TTS = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


def _deploy(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    return _apply_platform_overrides(load_deploy_config(get_deploy_config_path(f"{KEY}.yaml")), platform="cuda")


def test_pipeline_is_registered_with_a_stage_named_talker():
    pipeline = OMNI_PIPELINES[KEY]
    assert pipeline.model_type == KEY
    assert pipeline.default_deploy_config_name == f"{KEY}.yaml"
    assert [s.model_stage for s in pipeline.stages] == ["text_thinker", "talker", "code2wav"]
    assert [s.stage_id for s in pipeline.stages] == [0, 1, 2]
    assert [s.input_sources for s in pipeline.stages] == [(), (0,), (1,)]
    thinker, talker, code2wav = pipeline.stages
    assert thinker.requires_multimodal_data is False
    assert thinker.async_chunk_process_next_stage_input_func.endswith(".qwen3_5_thinker2qwen3_tts_async_chunk")
    tts_talker, tts_code2wav = QWEN3_TTS_PIPELINE.stages
    assert talker.model_arch == QWEN3_TTS_PIPELINE.model_arch == "Qwen3TTSTalkerForConditionalGeneration"
    assert talker.async_chunk_process_next_stage_input_func == tts_talker.async_chunk_process_next_stage_input_func
    assert talker.recompute_preemption == "fail"
    assert talker.prompt_transform_func is None and talker.owns_tokenizer is False
    assert code2wav.model_arch == tts_code2wav.model_arch == "Qwen3TTSCode2Wav"
    # The stock Qwen3-TTS pipeline keeps its own stage names.
    assert [s.model_stage for s in QWEN3_TTS_PIPELINE.stages] == ["qwen3_tts", "code2wav"]


def test_deploy_yaml_contract(monkeypatch):
    deploy = _deploy(monkeypatch)
    assert deploy.pipeline == KEY
    assert deploy.async_chunk is True and deploy.model_runner == "v2"
    extra = deploy.connectors["connector_of_shared_memory"]["extra"]
    assert extra["talker_model"] == TTS
    assert extra["codec_streaming"] is True and extra["talker_first_audio"] is False
    assert (extra["codec_chunk_frames"], extra["codec_left_context_frames"], extra["initial_codec_chunk_frames"]) == (
        25,
        72,
        12,
    )
    args = [stage.yaml_engine_args for stage in merge_pipeline_deploy(OMNI_PIPELINES[KEY], deploy)]
    assert [a["use_v2_model_runner"] for a in args] == [True, True, True]
    assert args[0]["custom_process_next_stage_input_func"].endswith(".qwen3_5_thinker2qwen3_tts_async_chunk")
    assert "model" not in args[0]
    assert args[1]["model"] == args[2]["model"] == TTS
    assert args[1]["hf_overrides"] == {"async_chunk_prewarm_prompt_len": 10}
    with open(get_deploy_config_path(f"{KEY}.yaml")) as f:
        raw = yaml.safe_load(f)
    sampling = raw["stages"][1]["default_sampling_params"]
    assert (sampling["temperature"], sampling["top_k"], sampling["repetition_penalty"]) == (0.9, 50, 1.05)
    assert sampling["stop_token_ids"] == [2150]
