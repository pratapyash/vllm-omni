# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A text-only request to a text_thinker_talker pipeline ends at stage 0.

A caller can ask the text Thinker alone (output_modalities ["text"]), for
example for a tool decision. Its final stage is then 0, so the orchestrator
gives the Talker and Code2Wav no prewarmed placeholder, and the stage-0
request carries the stage-zero-final tag the AR scheduler reads to skip the
chunk put on the V1 chunk-transfer path.

The bundled deploys run stage 0 on model runner v2's native data plane,
where the runner sends chunks and the scheduler has no chunk-transfer
adapter. There the tag is not read: the handoff processor still runs for
the request, and the orchestrator's release reclaims what it put (see
tests/worker_v2/test_omni_data_plane.py).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from vllm.sampling_params import SamplingParams

from tests.config.test_text_thinker_talker_pipeline import FAMILIES, _deploy, _key
from tests.engine.test_orchestrator_async_chunk_prewarm import _TOKENS, _orchestrator, _prompt, _sampling_params
from tests.worker_v2.test_omni_data_plane import _make_plane, _new_request
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import merge_pipeline_deploy
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.engine.async_engine_utils import apply_omni_final_stage_metadata
from vllm_omni.engine.messages import StageSubmissionMessage
from vllm_omni.engine.orchestrator import OrchestratorRequestState, build_engine_core_request_from_tokens
from vllm_omni.engine.stage_runtime import StageRuntimeInfo
from vllm_omni.entrypoints.utils import get_final_stage_id_for_e2e
from vllm_omni.model_executor.stage_input_processors.text_thinker_talker import qwen3_5_thinker2talker_async_chunk

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _stage_metadata(monkeypatch, family: str) -> list[StageRuntimeInfo]:
    """The stage metadata AsyncOmni computes final stages from, for the bundled deploy."""
    _, deploy = _deploy(monkeypatch, family)
    return [
        StageRuntimeInfo(
            final_output=stage.final_output,
            final_output_type=stage.final_output_type,
            stage_type=str(stage.stage_type),
            model_stage=stage.model_stage,
        )
        for stage in merge_pipeline_deploy(OMNI_PIPELINES[_key(family)], deploy)
    ]


def _omits_chunk_transfer(additional_information) -> bool:
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler._omits_kv_transfer_cache = {}
    request = SimpleNamespace(request_id="req", additional_information=additional_information)
    return scheduler._request_omits_chunk_transfer_to_next_stage(request)


def _tagged_stage0_request(final_stage_id: int):
    """Stage 0's request as AsyncOmniEngine tags it before the orchestrator gets it."""
    request = build_engine_core_request_from_tokens(
        "req", {"prompt_token_ids": list(_TOKENS)}, SamplingParams(max_tokens=1), resumable=False
    )
    request.external_req_id = "req"
    return apply_omni_final_stage_metadata(request, final_stage_id)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    ("output_modalities", "final_stage_id"),
    [
        pytest.param(["text"], 0, id="text-only"),
        pytest.param(["audio"], 2, id="audio"),
        pytest.param(["text", "audio"], 2, id="text-and-audio"),
        pytest.param(None, 2, id="default"),
    ],
)
def test_requested_modalities_pick_the_final_stage(monkeypatch, family, output_modalities, final_stage_id):
    stages = _stage_metadata(monkeypatch, family)
    # OmniBase's default output_modalities: every stage's final_output_type.
    default_modalities = [stage.final_output_type for stage in stages]

    assert get_final_stage_id_for_e2e(output_modalities, default_modalities, stages) == final_stage_id


@pytest.mark.asyncio
@pytest.mark.parametrize(("final_stage_id", "downstream_submits"), [(0, 0), (2, 1)], ids=["text-only", "audio"])
async def test_text_only_add_request_submits_stage_0_only(final_stage_id, downstream_submits):
    orchestrator = _orchestrator()
    thinker, talker, code2wav = orchestrator.stage_pools

    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="req",
            prompt=_tagged_stage0_request(final_stage_id),
            original_prompt=_prompt(None),
            output_prompt_text=None,
            sampling_params_list=_sampling_params(),
            final_stage_id=final_stage_id,
            preprocess_ms=0.0,
            request_timestamp=time.time(),
            enqueue_ts=0.0,
        )
    )

    (stage0_request,) = thinker.submitted
    assert len(talker.submitted) == len(code2wav.submitted) == downstream_submits
    # The scheduler-side check on the request stage 0 actually received.
    assert _omits_chunk_transfer(stage0_request.additional_information) is (final_stage_id == 0)


@pytest.mark.asyncio
async def test_prewarm_skips_every_downstream_stage_for_a_text_only_request():
    orchestrator = _orchestrator()
    req_state = OrchestratorRequestState(
        request_id="req", prompt=_prompt(None), sampling_params_list=_sampling_params(), final_stage_id=0
    )

    assert await orchestrator._prewarm_async_chunk_stages("req", _tagged_stage0_request(0), req_state) is True

    assert [pool.submitted for pool in orchestrator.stage_pools] == [[], [], []]


@pytest.mark.parametrize("token_only", [True, False], ids=["handoff", "plain-processor"])
def test_native_data_plane_runs_the_handoff_for_a_text_only_request(token_only):
    plane = _make_plane(replace_send=True)
    plane._custom_process_func = qwen3_5_thinker2talker_async_chunk if token_only else (lambda *_args: None)
    request = _new_request()
    request.resumable = False
    request.additional_information = _tagged_stage0_request(0).additional_information
    assert _omits_chunk_transfer(request.additional_information)
    plane.register_request(request)
    plane._put_req_chunk["external"] = 1

    plane.emit_chunks(req_ids=["internal"], inter_stage_outputs=None, sampled_token_ids=[[21]], terminal_req_ids=set())

    # The data plane does not read the stage-zero-final tag: the handoff, a
    # token-only producer, gets the step anyway.
    if token_only:
        [(snapshot, payload)] = plane.record.batches[0]
        assert payload is None
        assert snapshot.all_token_ids == [10, 11, 21]
    else:
        assert plane.record.batches == []
