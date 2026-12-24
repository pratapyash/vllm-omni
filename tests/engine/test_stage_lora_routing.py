# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-stage LoRA requests: each LLM stage gets the adapter meant for it.

The top-level lora_request reaches every stage its adapter has weights for
(thinker.* keys the thinker, talker.* keys the talker) and the entry stage when
it has no stage-prefixed weights. stage_lora_requests maps a stage id to its own
LoRARequest and overrides the routed one (vllm_omni.lora.stage_routing). The
engine rejects a stage that runs before the entry stage, one that does not
exist, or one without LoRA enabled, before stage 0 runs. The orchestrator
attaches the request to a downstream
stage's EngineCoreRequest on every path that builds one: a token handoff, a
processed handoff and the async-chunk placeholder, whose LoRA is fixed for the
life of the request.
"""

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from pytest_mock import MockerFixture
from safetensors.torch import save_file
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest

from vllm_omni.engine.async_omni_engine import AsyncOmniEngine, StageRuntimeInfo
from vllm_omni.engine.messages import StageSubmissionMessage
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_TALKER_LORA = LoRARequest("talker-adapter", 7, "/adapters/talker")
_THINKER_LORA = LoRARequest("thinker-adapter", 3, "/adapters/thinker")
_TOKENS = [1, 2, 3]


# ---------------------------------------------------------------------------
# Engine: validation and the submission message
# ---------------------------------------------------------------------------


_STAGES = ("thinker", "talker", "code2wav")


def _stage_config(lora: bool, model_stage: str) -> SimpleNamespace:
    return SimpleNamespace(
        lora_config=SimpleNamespace(max_lora_rank=16) if lora else None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(talker_config=None), model_stage=model_stage),
    )


def _engine(mocker: MockerFixture, stage_lora: tuple[bool, ...] = (True, True, False)) -> AsyncOmniEngine:
    engine = object.__new__(AsyncOmniEngine)
    engine.stage_vllm_configs = [_stage_config(lora, name) for lora, name in zip(stage_lora, _STAGES)]
    engine.default_sampling_params_list = [SamplingParams(max_tokens=8) for _ in stage_lora]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)
    engine.input_processor = mocker.Mock()
    engine.input_processor.process_inputs.return_value = EngineCoreRequest(
        request_id="req-1",
        prompt_token_ids=list(_TOKENS),
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    engine.output_processors = [mocker.Mock()]
    return engine


def _submit(
    engine: AsyncOmniEngine,
    stage_lora_requests: Any,
    lora_request: Any = _THINKER_LORA,
    entry_stage_id: int = 0,
    final_stage_id: int = 0,
) -> StageSubmissionMessage:
    return engine._build_add_request_message(
        request_id="req-1",
        prompt={"prompt_token_ids": list(_TOKENS)},
        sampling_params_list=[SamplingParams(max_tokens=8)],
        final_stage_id=final_stage_id,
        arrival_time=0.0,
        lora_request=lora_request,
        stage_lora_requests=stage_lora_requests,
        entry_stage_id=entry_stage_id,
    )


def _adapter(tmp_path: Path, name: str, int_id: int, *prefixes: str) -> LoRARequest:
    adapter_dir = tmp_path / name
    adapter_dir.mkdir()
    save_file(
        {f"base_model.model.{p}.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(2, 2) for p in prefixes},
        adapter_dir / "adapter_model.safetensors",
    )
    return LoRARequest(name, int_id, str(adapter_dir))


def test_submission_message_carries_the_stage_lora_requests(mocker: MockerFixture) -> None:
    msg = _submit(_engine(mocker), {1: _TALKER_LORA})

    assert msg.stage_lora_requests == {1: _TALKER_LORA}
    # The entry stage keeps the top-level request.
    assert msg.lora_request is _THINKER_LORA


@pytest.mark.parametrize("stage_lora_requests", [None, {}])
def test_no_stage_lora_requests(mocker: MockerFixture, stage_lora_requests: Any) -> None:
    assert _submit(_engine(mocker), stage_lora_requests).stage_lora_requests is None


def test_stage_before_the_entry_stage_is_rejected(mocker: MockerFixture) -> None:
    engine = _engine(mocker)

    with pytest.raises(ValueError, match="runs before the entry stage 1"):
        _submit(engine, {0: _THINKER_LORA}, lora_request=None, entry_stage_id=1, final_stage_id=2)

    engine.input_processor.process_inputs.assert_not_called()


def test_talker_adapter_skips_the_entry_stage(mocker: MockerFixture, tmp_path: Path) -> None:
    """A voice adapter as the request's lora_request: the thinker serves without LoRA."""
    engine = _engine(mocker)
    voice = _adapter(tmp_path, "voice", 9, "talker")

    msg = _submit(engine, None, lora_request=voice, final_stage_id=2)

    assert msg.lora_request is None
    assert msg.stage_lora_requests == {1: voice}
    assert engine.input_processor.process_inputs.call_args.kwargs["lora_request"] is None


def test_full_model_adapter_reaches_thinker_and_talker(mocker: MockerFixture, tmp_path: Path) -> None:
    engine = _engine(mocker)
    full = _adapter(tmp_path, "full", 10, "thinker", "talker")

    msg = _submit(engine, None, lora_request=full, final_stage_id=2)

    assert msg.lora_request is full
    assert msg.stage_lora_requests == {1: full}
    assert engine.input_processor.process_inputs.call_args.kwargs["lora_request"] is full


def test_stage_entry_for_the_entry_stage_overrides_lora_request(mocker: MockerFixture, tmp_path: Path) -> None:
    engine = _engine(mocker)
    rl = _adapter(tmp_path, "rl", 11, "thinker")

    msg = _submit(engine, {0: rl, 1: _TALKER_LORA}, final_stage_id=2)

    assert msg.lora_request is rl
    assert msg.stage_lora_requests == {1: _TALKER_LORA}
    assert engine.input_processor.process_inputs.call_args.kwargs["lora_request"] is rl


@pytest.mark.parametrize(
    ("stage_lora_requests", "match"),
    [
        pytest.param({2: _TALKER_LORA}, "stage 2 does not have LoRA enabled", id="stage-without-lora"),
        pytest.param({3: _TALKER_LORA}, "no stage 3", id="unknown-stage"),
        pytest.param({1: "talker-adapter"}, "must be a LoRARequest", id="not-a-lora-request"),
    ],
)
def test_invalid_stage_lora_requests_are_rejected_before_stage_zero(
    mocker: MockerFixture, stage_lora_requests: dict, match: str
) -> None:
    engine = _engine(mocker)

    with pytest.raises(ValueError, match=match):
        _submit(engine, stage_lora_requests)

    engine.input_processor.process_inputs.assert_not_called()


# ---------------------------------------------------------------------------
# Orchestrator: every downstream request build site
# ---------------------------------------------------------------------------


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
    "next_input", [{"prompt_token_ids": [1, 2, 3]}, {"prompt": "talker input"}], ids=["token-ids", "processed"]
)
def test_handoff_request_carries_the_stage_lora_request(next_input: dict) -> None:
    captured: dict = {}
    orchestrator = _orchestrator_for_next_stage(captured)

    request = asyncio.run(
        orchestrator._build_next_stage_request(
            "req-0", 1, next_input, SamplingParams(max_tokens=8), lora_request=_TALKER_LORA
        )
    )

    assert request.lora_request is _TALKER_LORA


def test_stage_lora_request_lookup() -> None:
    req_state = OrchestratorRequestState(request_id="req", stage_lora_requests={1: _TALKER_LORA})

    assert req_state.stage_lora_request(1) is _TALKER_LORA
    assert req_state.stage_lora_request(2) is None
    assert OrchestratorRequestState(request_id="req").stage_lora_request(1) is None


class _FakePool:
    """Single-replica LLM pool that records the requests it is sent."""

    stage_type = "llm"

    def __init__(self, role: str) -> None:
        self.stage_client = SimpleNamespace()
        self.stage_vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=64, stage_connector_config={"extra": {"role": role}})
        )
        self.submitted: list[Any] = []

    def live_replica_ids(self) -> list[int]:
        return [0]

    async def submit_initial(
        self, request_id, _req_state, request, prompt_text=None, expected_replica_id=None, requested_replica_id=None
    ):
        self.submitted.append(request)
        return 0

    async def submit_update(self, request_id, _req_state, request, prompt_text=None):
        return 0

    def get_bound_replica_id(self, request_id):
        return 0

    def get_bound_client(self, request_id):
        return self.stage_client

    def get_payload_sender_info(self, request_id):
        return None


def _async_chunk_orchestrator() -> Orchestrator:
    """Thinker -> Talker -> Code2Wav with async_chunk: downstream requests are prewarmed at admission."""
    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = [_FakePool("sender"), _FakePool("receiver"), _FakePool("receiver")]
    orchestrator.async_chunk = True
    orchestrator.request_states = {}
    orchestrator._emit_tx_edge = lambda **_kwargs: None
    return orchestrator


def _message(stage_lora_requests: dict | None) -> StageSubmissionMessage:
    return StageSubmissionMessage(
        type="add_request",
        request_id="req",
        prompt=SimpleNamespace(prompt_token_ids=list(_TOKENS), resumable=False),
        original_prompt={"prompt_token_ids": list(_TOKENS), "additional_information": {"global_request_id": ["req"]}},
        output_prompt_text=None,
        sampling_params_list=[SamplingParams(max_tokens=1) for _ in range(3)],
        final_stage_id=2,
        preprocess_ms=0.0,
        request_timestamp=time.time(),
        enqueue_ts=0.0,
        lora_request=_THINKER_LORA,
        stage_lora_requests=stage_lora_requests,
    )


@pytest.mark.asyncio
async def test_async_chunk_placeholder_carries_its_stage_lora_request() -> None:
    orchestrator = _async_chunk_orchestrator()
    _, talker, code2wav = orchestrator.stage_pools

    await orchestrator._handle_add_request(_message({1: _TALKER_LORA}))

    assert orchestrator.request_states["req"].stage_lora_requests == {1: _TALKER_LORA}
    (talker_request,) = talker.submitted
    (code2wav_request,) = code2wav.submitted
    assert talker_request.lora_request is _TALKER_LORA
    assert code2wav_request.lora_request is None


@pytest.mark.asyncio
async def test_async_chunk_placeholders_without_stage_lora_requests() -> None:
    orchestrator = _async_chunk_orchestrator()

    await orchestrator._handle_add_request(_message(None))

    assert all(pool.submitted[0].lora_request is None for pool in orchestrator.stage_pools[1:])


# ---------------------------------------------------------------------------
# AsyncOmni.generate: the public argument
# ---------------------------------------------------------------------------


def test_generate_forwards_stage_lora_requests_to_the_engine() -> None:
    from tests.entrypoints.test_async_omni_pause_sleep_routing import _make_omni

    async def run() -> dict:
        omni = _make_omni(stage_types=["llm", "llm"])
        omni._pending_submits = {}
        omni.request_states = {}
        omni.engine.num_stages = 2
        omni.log_stats = False
        omni._record_request_failure_once = lambda *args, **kwargs: None
        omni._maybe_expand_sampling_params = lambda spl: spl
        omni.resolve_sampling_params_list = lambda spl, **_: spl
        omni._compute_final_stage_id = lambda output_modalities: 1
        omni._compute_final_output_stage_ids = lambda output_modalities: [1]
        omni._get_pd_separation_pair = lambda: None
        omni._publish_request_gauges = lambda total: None
        omni._log_summary_and_cleanup = lambda request_id, reason="stage_error": None
        captured: dict = {}

        async def add_request_async(**kwargs):
            captured.update(kwargs)
            raise RuntimeError("captured")

        omni.engine.add_request_async = add_request_async
        with pytest.raises(RuntimeError, match="captured"):
            async for _ in omni.generate(
                "hi",
                sampling_params_list=[SamplingParams(max_tokens=1), SamplingParams(max_tokens=1)],
                lora_request=_THINKER_LORA,
                stage_lora_requests={1: _TALKER_LORA},
            ):
                pass
        return captured

    captured = asyncio.run(run())

    assert captured["lora_request"] is _THINKER_LORA
    assert captured["stage_lora_requests"] == {1: _TALKER_LORA}


# ---------------------------------------------------------------------------
# Deploy config: LoRA on the talker stage of each pipeline with a talker
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pipeline_name",
    [
        "qwen3_omni_moe",
        "qwen2_5_omni",
        "text_thinker_talker_qwen2_5_omni",
        "text_thinker_talker_qwen3_5",
        "text_thinker_talker_voxtral",
        "text_thinker_talker_gemma4",
    ],
)
def test_talker_stage_lora_reaches_only_the_talker_engine_args(
    tmp_path, monkeypatch: pytest.MonkeyPatch, pipeline_name: str
) -> None:
    from vllm_omni.config.omni_config import _LLM_LORA_ENGINE_FIELDS, VllmOmniConfig
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config
    from vllm_omni.engine import stage_init_utils

    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda engine_args: None)
    # The Qwen3-Omni registry entry picks its variant from the HF config.
    pipeline = resolve_pipeline_config(pipeline_name, Qwen3OmniMoeConfig(enable_audio_output=True))
    assert pipeline is not None
    deploy_path = tmp_path / "talker_lora.yaml"
    deploy_path.write_text(
        f"pipeline: {pipeline_name}\n"
        "stages:\n"
        "  - stage_id: 1\n"
        "    enable_lora: true\n"
        "    max_lora_rank: 16\n"
        "    max_loras: 2\n"
    )
    config = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(deploy_path))

    assert config.stage_by_id(0).lora_config is None
    assert config.stage_by_id(1).lora_config.max_lora_rank == 16
    assert config.stage_by_id(2).lora_config is None
    talker_args = stage_init_utils.build_engine_args_dict_from_omni_stage_config(config.stage_by_id(1), model="unused")
    assert talker_args["enable_lora"] is True
    assert talker_args["model_stage"] == "talker"
    thinker_args = stage_init_utils.build_engine_args_dict_from_omni_stage_config(config.stage_by_id(0), model="unused")
    assert _LLM_LORA_ENGINE_FIELDS.isdisjoint(thinker_args)


@pytest.mark.parametrize(
    ("pipeline_name", "thinker_stage"),
    [
        ("text_thinker_talker_qwen3_5", "text_thinker"),
        ("text_thinker_talker_voxtral", "text_thinker"),
        ("text_thinker_talker_gemma4", "text_thinker"),
        ("text_thinker_talker_qwen2_5_omni", "thinker"),
    ],
)
def test_text_thinker_and_talker_stages_each_get_their_own_lora_config(
    tmp_path, monkeypatch: pytest.MonkeyPatch, pipeline_name: str, thinker_stage: str
) -> None:
    """Stage 0 (a plain vLLM model class) and the Qwen3-Omni talker each take LoRA options of their own."""
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config
    from vllm_omni.engine import stage_init_utils

    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda engine_args: None)
    pipeline = resolve_pipeline_config(pipeline_name, None)
    assert pipeline is not None
    deploy_path = tmp_path / "both_lora.yaml"
    deploy_path.write_text(
        f"pipeline: {pipeline_name}\n"
        "stages:\n"
        "  - stage_id: 0\n"
        "    enable_lora: true\n"
        "    max_lora_rank: 32\n"
        "    max_loras: 2\n"
        "  - stage_id: 1\n"
        "    enable_lora: true\n"
        "    max_lora_rank: 8\n"
        "    max_loras: 1\n"
    )
    config = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(deploy_path))

    assert config.stage_by_id(0).lora_config.max_lora_rank == 32
    assert config.stage_by_id(1).lora_config.max_lora_rank == 8
    assert config.stage_by_id(2).lora_config is None
    thinker_args = stage_init_utils.build_engine_args_dict_from_omni_stage_config(config.stage_by_id(0), model="unused")
    talker_args = stage_init_utils.build_engine_args_dict_from_omni_stage_config(config.stage_by_id(1), model="unused")
    assert (thinker_args["enable_lora"], thinker_args["max_loras"]) == (True, 2)
    assert (talker_args["enable_lora"], talker_args["max_loras"]) == (True, 1)
    assert thinker_args["model_stage"] == thinker_stage
    assert talker_args["model_stage"] == "talker"


def test_stage_lora_info_carries_each_stage_checkpoint_names(mocker: MockerFixture, tmp_path: Path) -> None:
    """A Qwen3-Omni thinker adapter on a text-thinker pipeline is rejected at submission."""
    talker_ckpt = tmp_path / "qwen3_omni"
    talker_ckpt.mkdir()
    save_file({"thinker.a": torch.zeros(1), "talker.b": torch.zeros(1)}, talker_ckpt / "model.safetensors")
    thinker_ckpt = tmp_path / "qwen3_5"
    thinker_ckpt.mkdir()
    save_file({"model.a": torch.zeros(1), "lm_head.weight": torch.zeros(1)}, thinker_ckpt / "model.safetensors")
    engine = _engine(mocker)
    for config, (name, ckpt) in zip(
        engine.stage_vllm_configs, [("text_thinker", thinker_ckpt), ("talker", talker_ckpt), ("code2wav", talker_ckpt)]
    ):
        config.model_config.model_stage, config.model_config.model, config.model_config.revision = name, str(ckpt), None

    info = engine._stage_lora_info()

    assert info[0].checkpoint_names == frozenset({"model", "lm_head"})
    assert info[1].checkpoint_names == frozenset({"thinker", "talker"})
    with pytest.raises(ValueError, match="no stage of this pipeline serves"):
        _submit(engine, None, lora_request=_adapter(tmp_path, "omni-thinker", 9, "thinker"))


def test_streaming_updates_are_not_routed(mocker: MockerFixture) -> None:
    """An update's adapter is dropped by vLLM's StreamingUpdate; admission state decides the stages.

    The update must not send the unrouted adapter through stage 0's input
    validation either: with LoRA off on stage 0, a talker adapter would fail
    every update after the first chunk.
    """
    engine = _engine(mocker)
    route = mocker.patch("vllm_omni.engine.async_omni_engine.route_stage_lora_requests")

    msg = engine._build_add_request_message(
        request_id="req-1",
        prompt={"prompt_token_ids": list(_TOKENS)},
        sampling_params_list=[SamplingParams(max_tokens=8)],
        arrival_time=0.0,
        lora_request=_THINKER_LORA,
        message_type="streaming_update",
    )

    route.assert_not_called()
    assert engine.input_processor.process_inputs.call_args.kwargs["lora_request"] is None
    assert msg.lora_request is None
    assert msg.stage_lora_requests is None
