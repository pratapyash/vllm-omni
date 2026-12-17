# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Submission-time check of SamplingParams.extra_args["tts_local_seed"].

The seed is applied with torch.Generator.manual_seed inside the Talker's
engine step (Qwen3-Omni, Qwen3-TTS and the other MTP talkers), where a bad
value fails the step for every request in the batch. The engine rejects it
at submission with a 400 for that request only.
"""

import math
from types import SimpleNamespace

import pytest
import torch
from pytest_mock import MockerFixture
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest

from vllm_omni.engine.async_omni_engine import AsyncOmniEngine, StageRuntimeInfo
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration
from vllm_omni.worker.sampling_utils import MAX_TTS_LOCAL_SEED, validate_tts_local_seed

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_MODELS = [Qwen3OmniMoeForConditionalGeneration, Qwen3TTSTalkerForConditionalGeneration]
_GOOD_SEEDS = [0, 17, MAX_TTS_LOCAL_SEED]
_BAD_SEEDS = ["abc", "23", 2**64, MAX_TTS_LOCAL_SEED + 1, -1, math.nan, 1.5, 3.0, True, [1]]


def _params(seed: object) -> SamplingParams:
    # Set after construction, as the serving layers fill extra_args, so the
    # values SamplingParams itself would refuse reach the check too.
    params = SamplingParams(max_tokens=8)
    params.extra_args = {"tts_local_seed": seed}
    return params


def _engine(mocker: MockerFixture, stages: int) -> AsyncOmniEngine:
    engine = object.__new__(AsyncOmniEngine)
    engine.deploy_config = SimpleNamespace(strict_speaker=False)
    engine.default_sampling_params_list = [SamplingParams(max_tokens=8) for _ in range(stages)]
    engine.stage_metadata = [
        StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm") for _ in range(stages)
    ]
    engine.supported_tasks = ("generate",)
    engine.input_processor = mocker.Mock()
    engine.input_processor.process_inputs.return_value = EngineCoreRequest(
        request_id="req-1",
        prompt_token_ids=[1, 1, 1],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    engine.output_processors = [mocker.Mock() for _ in range(stages)]
    return engine


def _submit(engine: AsyncOmniEngine, sampling_params_list: list[SamplingParams]) -> object:
    return engine._build_add_request_message(
        request_id="req-1",
        prompt={"prompt_token_ids": [1, 1, 1]},
        sampling_params_list=sampling_params_list,
        final_stage_id=len(sampling_params_list) - 1,
        arrival_time=0.0,
    )


@pytest.mark.parametrize("params", [None, SamplingParams(), SamplingParams(extra_args={"tts_local_seed": None})])
def test_no_seed_passes(params: SamplingParams | None) -> None:
    validate_tts_local_seed(params)


@pytest.mark.parametrize("seed", _BAD_SEEDS, ids=repr)
def test_bad_seed_is_a_client_error(seed: object) -> None:
    with pytest.raises(OmniClientError, match="Invalid tts_local_seed") as exc_info:
        validate_tts_local_seed(_params(seed))
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize("model_cls", _MODELS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("seed", _GOOD_SEEDS)
def test_accepted_seed_seeds_the_talker_generator(model_cls: type, seed: int) -> None:
    # Every value the engine admits is one manual_seed accepts in the step.
    params = _params(seed)
    validate_tts_local_seed(params)

    mtp_seed = model_cls.get_mtp_seed(params)

    assert mtp_seed == seed
    torch.Generator().manual_seed(mtp_seed)


@pytest.mark.parametrize("model_cls", _MODELS, ids=lambda cls: cls.__name__)
def test_rejected_seed_would_fail_the_talker_step(model_cls: type) -> None:
    # The failure the submission check prevents.
    with pytest.raises((RuntimeError, ValueError), match="Overflow"):
        torch.Generator().manual_seed(model_cls.get_mtp_seed(_params(2**64)))
    # Accepted by SamplingParams, refused by the check: outside the signed
    # 64-bit range.
    with pytest.raises(OmniClientError):
        validate_tts_local_seed(SamplingParams(extra_args={"tts_local_seed": MAX_TTS_LOCAL_SEED + 1}))


@pytest.mark.parametrize("seed", ["abc", 2**64, math.nan], ids=repr)
def test_engine_rejects_a_bad_talker_seed_before_stage_zero(mocker: MockerFixture, seed: object) -> None:
    # Qwen3-Omni: the seed rides on the talker stage's params, not stage 0's.
    engine = _engine(mocker, stages=3)

    with pytest.raises(OmniClientError, match="Invalid tts_local_seed"):
        _submit(engine, [SamplingParams(max_tokens=8), _params(seed), SamplingParams(max_tokens=8)])
    engine.input_processor.process_inputs.assert_not_called()


def test_engine_rejects_a_bad_single_stage_seed(mocker: MockerFixture) -> None:
    # Qwen3-TTS: the talker is stage 0.
    engine = _engine(mocker, stages=1)

    with pytest.raises(OmniClientError, match="Invalid tts_local_seed"):
        _submit(engine, [_params("abc")])
    engine.input_processor.process_inputs.assert_not_called()


@pytest.mark.parametrize("stages", [1, 3])
def test_engine_admits_a_valid_seed(mocker: MockerFixture, stages: int) -> None:
    engine = _engine(mocker, stages=stages)
    params = [SamplingParams(max_tokens=8) for _ in range(stages)]
    params[-1] = _params(MAX_TTS_LOCAL_SEED)

    _submit(engine, params)

    engine.input_processor.process_inputs.assert_called_once()
