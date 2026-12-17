# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in strict speaker check at request submission.

Without it, a request naming a speaker the checkpoint does not have reaches
the Qwen3-Omni talker, which speaks it in the default voice. With
strict_speaker set to true in the deploy config the engine rejects that request
before stage 0, so only the caller's request fails.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from pytest_mock import MockerFixture
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest

from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.engine import OmniEngineCoreRequest
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine, StageRuntimeInfo
from vllm_omni.engine.omni_engine_base import OmniEngineBase
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.errors import OmniClientError
from vllm_omni.utils.speakers import check_prompt_speakers

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# Order as shipped in Qwen/Qwen3-Omni-30B-A3B-Instruct config.json.
_QWEN3_OMNI_SPEAKERS = {"Chelsie": 2301, "Ethan": 2302, "Aiden": 2303}
_DEPLOY_DIR = Path(__file__).resolve().parents[2] / "vllm_omni" / "deploy"


def _stage_config(speaker_id: dict[str, int] | None) -> SimpleNamespace:
    talker_config = SimpleNamespace(speaker_id=speaker_id) if speaker_id is not None else None
    return SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(talker_config=talker_config)))


def _engine(mocker: MockerFixture, *, strict: bool | None, stage_speakers: list[dict | None]) -> AsyncOmniEngine:
    engine = object.__new__(AsyncOmniEngine)
    if strict is not None:
        engine.deploy_config = SimpleNamespace(strict_speaker=strict)
    engine.stage_vllm_configs = [_stage_config(speakers) for speakers in stage_speakers]
    engine.default_sampling_params_list = [SamplingParams(max_tokens=8)]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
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
    engine.output_processors = [mocker.Mock()]
    return engine


def _submit(engine: AsyncOmniEngine, speaker: object) -> object:
    prompt = {"prompt_token_ids": [1, 1, 1], "additional_information": {"speaker": speaker}}
    return engine._build_add_request_message(
        request_id="req-1",
        prompt=prompt,
        sampling_params_list=[SamplingParams(max_tokens=8)],
        final_stage_id=0,
        arrival_time=0.0,
    )


# ---------------------------------------------------------------------------
# Deploy key
# ---------------------------------------------------------------------------


def test_strict_speaker_deploy_key(tmp_path: Path) -> None:
    deploy = tmp_path / "strict.yaml"
    deploy.write_text("strict_speaker: true\n")
    assert load_deploy_config(deploy).strict_speaker is True

    deploy.write_text("strict_speaker: false\n")
    assert load_deploy_config(deploy).strict_speaker is False

    deploy.write_text("strict_speaker: 'yes'\n")
    with pytest.raises(ValueError, match="strict_speaker must be a boolean"):
        load_deploy_config(deploy)


@pytest.mark.parametrize("deploy_name", ["qwen3_omni_moe.yaml", "qwen2_5_omni.yaml"])
def test_shipped_deploys_keep_the_default_fallback(deploy_name: str) -> None:
    assert load_deploy_config(_DEPLOY_DIR / deploy_name).strict_speaker is False


# ---------------------------------------------------------------------------
# Prompt check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        {"additional_information": {"speaker": ["chelsie"]}},
        {"additional_information": {"speaker": " Ethan "}},
        {"additional_information": {"speaker": ["  "]}},
        {"additional_information": {"text": ["no speaker"]}},
        {"prompt": "no additional information"},
        [{"additional_information": {"speaker": ["aiden"]}}, {"additional_information": {}}],
    ],
)
def test_known_or_missing_speakers_pass(prompt: object) -> None:
    check_prompt_speakers(prompt, {"chelsie", "ethan", "aiden"})


@pytest.mark.parametrize(
    "prompt",
    [
        {"additional_information": {"speaker": ["vivian"]}},
        [{"additional_information": {"speaker": ["ethan"]}}, {"additional_information": {"speaker": "vivian"}}],
    ],
)
def test_unknown_speaker_is_rejected_with_the_supported_list(prompt: object) -> None:
    with pytest.raises(ValueError, match=r"Invalid speaker 'vivian'\. Supported: aiden, chelsie, ethan"):
        check_prompt_speakers(prompt, {"chelsie", "ethan", "aiden"})


def test_non_string_speaker_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected a string"):
        check_prompt_speakers({"additional_information": {"speaker": [7]}}, {"ethan"})


# ---------------------------------------------------------------------------
# Engine submission
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strict", [None, False])
def test_default_engine_forwards_an_unknown_speaker(mocker: MockerFixture, strict: bool | None) -> None:
    engine = _engine(mocker, strict=strict, stage_speakers=[_QWEN3_OMNI_SPEAKERS])

    msg = _submit(engine, ["vivian"])

    assert msg.prompt.additional_information.entries["speaker"].list_data == ["vivian"]
    engine.input_processor.process_inputs.assert_called_once()


def test_strict_engine_rejects_an_unknown_speaker_before_stage_zero(mocker: MockerFixture) -> None:
    engine = _engine(mocker, strict=True, stage_speakers=[_QWEN3_OMNI_SPEAKERS])

    with pytest.raises(ValueError, match="Invalid speaker 'vivian'"):
        _submit(engine, ["vivian"])

    engine.input_processor.process_inputs.assert_not_called()


@pytest.mark.parametrize("speaker", [["Chelsie"], ["aiden"], None])
def test_strict_engine_admits_known_or_missing_speakers(mocker: MockerFixture, speaker: object) -> None:
    engine = _engine(mocker, strict=True, stage_speakers=[_QWEN3_OMNI_SPEAKERS])

    _submit(engine, speaker)

    engine.input_processor.process_inputs.assert_called_once()


def test_strict_table_spans_every_stage(mocker: MockerFixture) -> None:
    # A stage-0 thinker from another checkpoint has no speaker table; the
    # talker stage's table still applies.
    engine = _engine(mocker, strict=True, stage_speakers=[None, _QWEN3_OMNI_SPEAKERS, None])

    _submit(engine, ["ethan"])
    with pytest.raises(ValueError, match="Invalid speaker 'vivian'"):
        _submit(engine, ["vivian"])
    assert engine._strict_speaker_table() == {"chelsie", "ethan", "aiden"}


def _assign_stages(mocker: MockerFixture, engine: AsyncOmniEngine) -> None:
    # The base class wires the stage clients; only the strict table built
    # after it is under test.
    mocker.patch.object(OmniEngineBase, "_assign_stage_runtime_fields")
    engine._assign_stage_runtime_fields()


def test_strict_engine_without_a_speaker_table_fails_at_startup(mocker: MockerFixture) -> None:
    engine = _engine(mocker, strict=True, stage_speakers=[None, {}])

    with pytest.raises(ValueError, match="no stage of this pipeline has a speaker table"):
        _assign_stages(mocker, engine)


@pytest.mark.parametrize("strict", [None, False])
def test_default_engine_without_a_speaker_table_starts(mocker: MockerFixture, strict: bool | None) -> None:
    engine = _engine(mocker, strict=strict, stage_speakers=[None])

    _assign_stages(mocker, engine)

    assert engine._strict_speaker_table() is None


def test_strict_table_is_built_at_startup(mocker: MockerFixture) -> None:
    engine = _engine(mocker, strict=True, stage_speakers=[_QWEN3_OMNI_SPEAKERS])

    _assign_stages(mocker, engine)

    assert engine._strict_speakers == {"chelsie", "ethan", "aiden"}


def test_strict_rejection_is_a_client_error(mocker: MockerFixture) -> None:
    engine = _engine(mocker, strict=True, stage_speakers=[_QWEN3_OMNI_SPEAKERS])

    with pytest.raises(OmniClientError) as exc_info:
        _submit(engine, ["vivian"])
    assert exc_info.value.status_code == 400


def test_strict_check_reads_a_serialized_payload(mocker: MockerFixture) -> None:
    engine = _engine(mocker, strict=True, stage_speakers=[_QWEN3_OMNI_SPEAKERS])
    payload = serialize_additional_information({"speaker": ["vivian"]})

    with pytest.raises(OmniClientError, match="Invalid speaker 'vivian'"):
        _submit_prompt(engine, {"prompt_token_ids": [1, 1, 1], "additional_information": payload})
    engine.input_processor.process_inputs.assert_not_called()


def test_strict_check_reads_a_prebuilt_engine_core_request(mocker: MockerFixture) -> None:
    engine = _engine(mocker, strict=True, stage_speakers=[_QWEN3_OMNI_SPEAKERS])

    with pytest.raises(OmniClientError, match="Invalid speaker 'vivian'"):
        _submit_prompt(engine, _engine_core_request({"speaker": ["vivian"]}))
    _submit_prompt(engine, _engine_core_request({"speaker": ["ethan"]}))
    _submit_prompt(engine, _engine_core_request(None))


def _engine_core_request(info: dict | None) -> OmniEngineCoreRequest:
    return OmniEngineCoreRequest(
        request_id="req-1",
        prompt_token_ids=[1, 1, 1],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        additional_information=serialize_additional_information(info),
    )


def _submit_prompt(engine: AsyncOmniEngine, prompt: object) -> object:
    return engine._build_add_request_message(
        request_id="req-1",
        prompt=prompt,
        sampling_params_list=[SamplingParams(max_tokens=8)],
        final_stage_id=0,
        arrival_time=0.0,
    )
