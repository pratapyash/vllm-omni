# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-0 LoRA on the Qwen2.5-Omni pipeline: configuration and request routing.

LoRA is enabled on the thinker stage's deploy entry only, and the top-level
lora_request reaches only the entry stage: without stage_lora_requests
(test_stage_lora_routing.py) the talker and code2wav stages get neither LoRA
engine arguments nor a lora_request.
"""

import asyncio
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import SamplingParams

from vllm_omni.config.omni_config import _LLM_LORA_ENGINE_FIELDS, OmniStageLoRAConfig, VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.engine import stage_init_utils
from vllm_omni.engine.orchestrator import Orchestrator

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_STAGE0_LORA_DEPLOY = """\
pipeline: qwen2_5_omni
stages:
  - stage_id: 0
    enable_lora: true
    max_lora_rank: 16
    max_loras: 4
    max_cpu_loras: 8
"""


def _config(tmp_path: Path, deploy_yaml: str | None = None, cli_overrides: dict | None = None) -> VllmOmniConfig:
    pipeline = resolve_pipeline_config("qwen2_5_omni", None)
    assert pipeline is not None
    deploy_path = None
    if deploy_yaml is not None:
        deploy_path = tmp_path / "qwen2_5_omni_lora.yaml"
        deploy_path.write_text(deploy_yaml)
    return VllmOmniConfig.from_pipeline_config(
        pipeline,
        deploy_config_path=str(deploy_path) if deploy_path else None,
        cli_overrides=cli_overrides,
    )


def test_stage0_lora_reaches_only_the_thinker_engine_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda engine_args: None)
    config = _config(tmp_path, _STAGE0_LORA_DEPLOY)

    lora_config = config.stage_by_id(0).lora_config
    assert isinstance(lora_config, OmniStageLoRAConfig)
    assert (lora_config.max_lora_rank, lora_config.max_loras, lora_config.max_cpu_loras) == (16, 4, 8)
    assert config.stage_by_id(1).lora_config is None
    assert config.stage_by_id(2).lora_config is None

    engine_args = {
        stage_id: stage_init_utils.build_engine_args_dict_from_omni_stage_config(
            config.stage_by_id(stage_id), model="Qwen/Qwen2.5-Omni-3B"
        )
        for stage_id in (0, 1, 2)
    }
    thinker_lora_args = {name: engine_args[0][name] for name in _LLM_LORA_ENGINE_FIELDS if name in engine_args[0]}
    assert thinker_lora_args == {"enable_lora": True, "max_lora_rank": 16, "max_loras": 4, "max_cpu_loras": 8}
    # These are vLLM EngineArgs fields: the stage builds its LoRAConfig from them.
    assert set(thinker_lora_args) <= {field.name for field in fields(EngineArgs)}
    assert engine_args[0]["model_stage"] == "thinker"
    for stage_id in (1, 2):
        assert _LLM_LORA_ENGINE_FIELDS.isdisjoint(engine_args[stage_id])


def test_default_deploy_keeps_lora_off(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert all(config.stage_by_id(stage_id).lora_config is None for stage_id in (0, 1, 2))


@pytest.mark.parametrize("cli_overrides", [{"enable_lora": True}, {"max_lora_rank": 16}, {"max_loras": 4}])
def test_global_lora_arguments_are_rejected(tmp_path: Path, cli_overrides: dict) -> None:
    with pytest.raises(ValueError, match=r"set vLLM LoRA argument\(s\).*LLM stages: \[0, 1, 2\]"):
        _config(tmp_path, cli_overrides=cli_overrides)


def _orchestrator_for_next_stage(captured: dict) -> Orchestrator:
    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = {1: SimpleNamespace(stage_vllm_config=SimpleNamespace(model_config=None))}

    async def process_stage_inputs(stage_id, **kwargs):
        captured.update(stage_id=stage_id, **kwargs)
        return SimpleNamespace(lora_request=kwargs.get("lora_request"))

    orchestrator._process_stage_inputs = process_stage_inputs
    orchestrator._upgrade_processed_stage_request = lambda request, raw_prompt: request
    return orchestrator


@pytest.mark.parametrize(
    ("next_input", "processed"),
    [({"prompt_token_ids": [1, 2, 3]}, False), ({"prompt": "talker input"}, True)],
    ids=["token-ids", "processed"],
)
def test_downstream_stage_requests_carry_no_lora_request(next_input: dict, processed: bool) -> None:
    captured: dict = {}
    orchestrator = _orchestrator_for_next_stage(captured)

    request = asyncio.run(orchestrator._build_next_stage_request("req-0", 1, next_input, SamplingParams(max_tokens=8)))

    assert request.lora_request is None
    assert bool(captured) is processed
    if processed:
        assert captured["stage_id"] == 1
        assert captured.get("lora_request") is None
