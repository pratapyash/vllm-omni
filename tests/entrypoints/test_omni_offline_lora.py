# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline Omni.generate takes LoRA requests the way vLLM's LLM.generate does.

lora_request is one adapter for every prompt or one per prompt; it is routed
to the stages it has weights for by the engine. stage_lora_requests names
adapters per stage for every prompt.
"""

from types import SimpleNamespace

import pytest
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams

from vllm_omni.entrypoints.omni import Omni

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_RL = LoRARequest("rl", 1, "/adapters/rl")
_VOICE = LoRARequest("voice", 2, "/adapters/voice")


class _StopError(Exception):
    pass


def _omni() -> tuple[Omni, list[dict]]:
    calls: list[dict] = []

    def add_request(**kwargs):
        calls.append(kwargs)

    def try_get_output():
        raise _StopError

    omni = object.__new__(Omni)
    omni.engine = SimpleNamespace(
        add_request=add_request, try_get_output=try_get_output, abort=lambda ids: None, num_stages=3
    )
    omni.log_stats = False
    omni.request_states = {}
    omni._maybe_force_final_only_for_llm_stages = lambda params: params
    omni._compute_final_stage_id = lambda modalities: 2
    omni._compute_final_output_stage_ids = lambda modalities: [2]
    omni._get_pd_separation_pair = lambda: None
    omni._record_request_failure_once = lambda *args, **kwargs: None
    return omni, calls


def _run(omni: Omni, prompts, **kwargs) -> None:
    params = [SamplingParams(max_tokens=4)] * 3
    with pytest.raises(_StopError):
        list(omni._run_generation(prompts, params, False, **kwargs))


def test_one_lora_request_for_every_prompt() -> None:
    omni, calls = _omni()

    _run(omni, ["a", "b"], lora_request=_RL, stage_lora_requests={1: _VOICE})

    assert [call["lora_request"] for call in calls] == [_RL, _RL]
    assert [call["stage_lora_requests"] for call in calls] == [{1: _VOICE}, {1: _VOICE}]


def test_one_lora_request_per_prompt() -> None:
    omni, calls = _omni()

    _run(omni, ["a", "b", "c"], lora_request=[_RL, None, _VOICE])

    assert [call["lora_request"] for call in calls] == [_RL, None, _VOICE]


def test_lora_request_list_must_match_the_prompts() -> None:
    omni, calls = _omni()

    with pytest.raises(ValueError, match="one lora_request per prompt"):
        list(omni._run_generation(["a", "b"], [SamplingParams()] * 3, False, lora_request=[_RL]))

    assert calls == []


def test_no_lora_by_default() -> None:
    omni, calls = _omni()

    _run(omni, ["a"])

    assert calls[0]["lora_request"] is None
    assert calls[0]["stage_lora_requests"] is None
