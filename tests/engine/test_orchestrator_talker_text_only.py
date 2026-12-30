# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Admission of Talker history settings on a pipeline whose talker takes only text."""

from types import SimpleNamespace

import pytest

from vllm_omni.engine.orchestrator import Orchestrator
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_PROC = "vllm_omni.model_executor.stage_input_processors.text_thinker_talker"


def _orchestrator(processor: str) -> Orchestrator:
    orchestrator = object.__new__(Orchestrator)
    entry = SimpleNamespace(model_config=SimpleNamespace(custom_process_next_stage_input_func=f"{_PROC}.{processor}"))
    talker = SimpleNamespace(model_config=SimpleNamespace(use_v2_model_runner=True))
    orchestrator.stage_pools = [SimpleNamespace(stage_vllm_config=entry), SimpleNamespace(stage_vllm_config=talker)]
    orchestrator.async_chunk = True
    return orchestrator


def _prompt(info):
    return SimpleNamespace(
        prompt_token_ids=[1], resumable=False, additional_information=serialize_additional_information(info)
    )


@pytest.mark.parametrize(
    "info",
    [
        {"talker_history_scope": ["current_turn"]},
        {"talker_history_scope": ["reply_only"]},
        {"talker_handoff_slice": [True]},
    ],
    ids=["current_turn", "reply_only", "slice"],
)
def test_qwen3_tts_pipeline_refuses_a_talker_history_scope(info):
    orchestrator = _orchestrator("qwen3_5_thinker2qwen3_tts_async_chunk")
    with pytest.raises(OmniClientError, match="takes only the reply's text") as excinfo:
        orchestrator._check_talker_history_scope(_prompt(info), 0, 2)
    assert excinfo.value.status_code == 400


def test_qwen3_tts_pipeline_admits_the_default_scope():
    """full, with no slice, is the default: nothing to act on, nothing to refuse."""
    orchestrator = _orchestrator("qwen3_5_thinker2qwen3_tts_async_chunk")
    orchestrator._check_talker_history_scope(_prompt({"talker_history_scope": ["full"]}), 0, 2)


def test_qwen3_tts_pipeline_admits_a_request_without_one():
    orchestrator = _orchestrator("qwen3_5_thinker2qwen3_tts_async_chunk")
    orchestrator._check_talker_history_scope(_prompt({}), 0, 2)


def test_omni_talker_pipeline_still_takes_a_full_scope():
    orchestrator = _orchestrator("qwen3_5_thinker2talker_async_chunk")
    orchestrator._check_talker_history_scope(_prompt({"talker_history_scope": ["full"]}), 0, 2)
