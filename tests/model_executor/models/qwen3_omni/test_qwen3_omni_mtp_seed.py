# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in per-request seed for the Qwen3-Omni residual-codebook predictor on MRv2.

A Talker-stage request whose SamplingParams carry
extra_args["tts_local_seed"] gets its own generator for the residual
codebooks; a request without the key keeps the shared stream exactly as
before.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.sampling_params import SamplingParams

from vllm_omni.model_executor.models.common.qwen3_code_predictor import CodePredictorWrapper
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.worker_v2.model_states.mtp_model_state import MTPState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_H = 4
_Q = 3
_VOCAB = 2048


def _talker_model() -> Qwen3OmniMoeForConditionalGeneration:
    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    nn.Module.__init__(model)
    model.talker_mtp_accepts_per_row_generators = True
    return model


def _mtp_state(model: Qwen3OmniMoeForConditionalGeneration) -> MTPState:
    # Only the generator cache of the MRv2 MTP state is exercised.
    state = object.__new__(MTPState)
    state.owner = SimpleNamespace(model=model)
    state._mtp_generators = {}
    state._mtp_seeded = set()
    return state


@pytest.mark.parametrize(
    ("params", "seed"),
    [
        (SamplingParams(extra_args={"tts_local_seed": 17}), 17),
        (SamplingParams(extra_args={"tts_local_seed": "23"}), 23),
        # The Talker sampler's own seed seeds codebook 0 only.
        (SamplingParams(seed=99), None),
        (SamplingParams(extra_args={"other": 1}), None),
        (None, None),
    ],
)
def test_mtp_seed_comes_from_the_talker_stage_extra_args(params: SamplingParams | None, seed: int | None) -> None:
    assert Qwen3OmniMoeForConditionalGeneration.get_mtp_seed(params) == seed


def test_mrv2_sees_per_row_generator_support_only_on_the_talker() -> None:
    assert _talker_model().mtp_accepts_per_row_generators is True
    assert object.__new__(Qwen3OmniMoeForConditionalGeneration).mtp_accepts_per_row_generators is False


def test_mrv2_resolves_a_generator_only_for_seeded_requests() -> None:
    state = _mtp_state(_talker_model())
    device = torch.device("cpu")

    seeded = state._get_mtp_generator("seeded", SamplingParams(extra_args={"tts_local_seed": 17}), device)
    unseeded = state._get_mtp_generator("unseeded", SamplingParams(seed=99), device)

    assert isinstance(seeded, torch.Generator) and seeded.initial_seed() == 17
    assert unseeded is None
    assert state._mtp_seeded == {"seeded"}
    # A seeded request keeps one generator for its lifetime.
    assert state._get_mtp_generator("seeded", None, device) is seeded


def test_talker_mtp_forwards_per_row_generators_to_the_predictor() -> None:
    model = _talker_model()
    recorded: dict = {}

    class _Predictor:
        def code_predictor_forward(self, input_ids, inputs_embeds, *, last_talker_hidden=None, **kwargs):
            recorded.update(kwargs)
            codes = torch.zeros(input_ids.shape[0], _Q, input_ids.shape[-1], dtype=torch.long)
            return codes, torch.zeros(input_ids.shape[0], input_ids.shape[-1], _H)

    model.talker = _Predictor()
    model.talker_config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=_H))
    generators = [torch.Generator().manual_seed(1), None]

    model.talker_mtp(
        torch.zeros(2, 1, dtype=torch.long),
        torch.zeros(2, _H),
        torch.zeros(2, 1, _H),
        torch.zeros(2, _H),
        generators=generators,
    )

    assert recorded["generators"] is generators
    assert recorded["sample_uniforms"] is None


def _draw(generators: list[torch.Generator | None], logits: torch.Tensor) -> torch.Tensor:
    return CodePredictorWrapper._sample_codes_gumbel(logits, generator=generators)


def test_seeded_rows_draw_the_same_codes_regardless_of_batch_neighbours() -> None:
    logits = torch.zeros(2, _VOCAB)

    alone = _draw([torch.Generator().manual_seed(17)], logits[:1])
    torch.manual_seed(0)
    first = _draw([torch.Generator().manual_seed(17), None], logits)
    torch.manual_seed(1)
    second = _draw([None, torch.Generator().manual_seed(17)], logits)
    other_seed = _draw([torch.Generator().manual_seed(18)], logits[:1])

    assert first[0].item() == second[1].item() == alone.item()
    assert other_seed.item() != alone.item()
