# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Thinker -> Talker chunk 0 under a per-request Talker history scope.

A scope relabels the user segments the Talker should not read, and the
optional handoff slice drops the rows the Talker never reads. Either way the
Talker must build the same prefill as for the full history minus the dropped
user turns, and the chunk must declare a prompt length equal to those rows.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from vllm import SamplingParams
from vllm.v1.request import Request

import vllm_omni.model_executor.stage_input_processors.qwen3_omni as q3
from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
from vllm_omni.data_entry_keys import to_dict
from vllm_omni.distributed.omni_connectors.adapter import compute_talker_prompt_ids_length
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_omni.talker_history_scope import (
    TALKER_HANDOFF_SLICE_KEY,
    TALKER_HISTORY_SCOPE_KEY,
)
from vllm_omni.worker.scheduling_metadata_adapter import DefaultSchedulingMetadataAdapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ACCEPT = 24
THINKER_HIDDEN = 16
TALKER_HIDDEN = 8
IM_START, IM_END, NL = 151644, 151645, 198
SYSTEM, USER, ASSISTANT = 8948, 872, 77091
AUDIO, IMAGE, VIDEO = 151675, 151655, 151656
FIRST_TOKEN, SECOND_TOKEN = 1000, 1001

# System (7 rows), an earlier audio turn (11) and its answer (8), the current
# camera turn (13) and the open reply (3).
PROMPT = [
    *(IM_START, SYSTEM, NL, 11, 12, IM_END, NL),
    *(IM_START, USER, NL, *[AUDIO] * 5, 13, IM_END, NL),
    *(IM_START, ASSISTANT, NL, 14, 15, 16, IM_END, NL),
    *(IM_START, USER, NL, *[IMAGE] * 4, *[VIDEO] * 2, 17, 18, IM_END, NL),
    *(IM_START, ASSISTANT, NL),
]
USER_1, ASSISTANT_1, USER_2, REPLY = 7, 18, 26, 39
# Talker prefill rows: both user turns and the 9-row assistant bootstrap.
FULL_ROWS = (ASSISTANT_1 - USER_1) + (REPLY - USER_2) + 9
# Where each scope's Talker prefill starts inside the full one.
SCOPE_OFFSET = {"full": 0, "current_turn": ASSISTANT_1 - USER_1, "reply_only": FULL_ROWS - 9}
# Handoff rows the Talker reads with the first token appended.
SLICED_ROWS = {
    "full": (ASSISTANT_1 - USER_1) + (len(PROMPT) + 1 - USER_2),
    "current_turn": len(PROMPT) + 1 - USER_2,
    "reply_only": len(PROMPT) + 1 - REPLY,
}
SCOPES = ("full", "current_turn", "reply_only")


def _info(scope: str | None = None, handoff_slice: bool | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {}
    if scope is not None:
        info[TALKER_HISTORY_SCOPE_KEY] = [scope]
    if handoff_slice is not None:
        info[TALKER_HANDOFF_SLICE_KEY] = [handoff_slice]
    return info


class _Manager:
    def __init__(self) -> None:
        self.put_req_chunk: defaultdict[str, int] = defaultdict(int)
        self.request_payload: dict[str, dict] = {}
        self._pending_streaming_prefills: dict[str, dict] = {}
        self.config = SimpleNamespace(
            hf_config=SimpleNamespace(
                im_start_token_id=IM_START,
                system_token_id=SYSTEM,
                user_token_id=USER,
                assistant_token_id=ASSISTANT,
                talker_config=SimpleNamespace(accept_hidden_layer=ACCEPT),
                thinker_config=SimpleNamespace(audio_token_id=AUDIO, image_token_id=IMAGE, video_token_id=VIDEO),
            )
        )

    def process(self, output, request, **kwargs):
        payload = q3.thinker2talker_async_chunk(self, output, request, **kwargs)
        if payload is not None:
            self.put_req_chunk[request.external_req_id] += 1
        return payload


def _request(output_token_ids, info=None, *, resumable=False):
    return SimpleNamespace(
        external_req_id="r",
        prompt_token_ids=list(PROMPT),
        output_token_ids=list(output_token_ids),
        all_token_ids=[*PROMPT, *output_token_ids],
        output_token_count=len(output_token_ids),
        last_output_token_id=output_token_ids[-1] if output_token_ids else None,
        resumable=resumable,
        # The engine carries additional_information in its serialized form.
        additional_information=serialize_additional_information(info) if info else None,
        sampling_params=SimpleNamespace(all_stop_token_ids={IM_END}, max_tokens=64),
    )


def _thinker_rows():
    generator = torch.Generator().manual_seed(0)
    embed = torch.randn(len(PROMPT), THINKER_HIDDEN, generator=generator).to(torch.bfloat16)
    hidden = torch.randn(len(PROMPT), THINKER_HIDDEN, generator=generator).to(torch.bfloat16)
    tokens = {
        token: torch.randn(1, THINKER_HIDDEN, generator=generator).to(torch.bfloat16)
        for token in (FIRST_TOKEN, SECOND_TOKEN)
    }
    tts = {
        name: torch.randn(1, 1, THINKER_HIDDEN, generator=generator).to(torch.bfloat16)
        for name in ("tts_bos", "tts_eos", "tts_pad")
    }
    return embed, hidden, tokens, tts


ROWS = _thinker_rows()


def _prefill_output(start: int, end: int, *, sampled: torch.Tensor | None) -> dict:
    embed, hidden, _tokens, tts = ROWS
    output: dict = {
        "hidden_states": {"layers": {0: embed[start:end], ACCEPT: hidden[start:end]}},
        "embed": dict(tts),
    }
    if sampled is not None:
        output["embed"]["sampled"] = sampled
    return output


def _chunk0(info=None, prefill_chunks=(len(PROMPT),), *, manager=None):
    """Chunk 0 when the producer publishes the first token's embedding."""
    manager = _Manager() if manager is None else manager
    _embed, _hidden, tokens, _tts = ROWS
    start = 0
    for i, size in enumerate(prefill_chunks):
        last = i == len(prefill_chunks) - 1
        sampled = tokens[FIRST_TOKEN] if last else torch.empty(0, dtype=torch.bfloat16)
        output = _prefill_output(start, start + size, sampled=sampled)
        payload = manager.process(output, _request([FIRST_TOKEN] if last else [], info))
        start += size
        if not last:
            assert payload is None, "a partial prefill is held"
    assert payload is not None
    return payload


def _held_chunk0(info=None):
    """Chunk 0 held at the prefill step and released by the first decode step."""
    manager = _Manager()
    _embed, _hidden, tokens, tts = ROWS
    assert manager.process(_prefill_output(0, len(PROMPT), sampled=None), _request([FIRST_TOKEN], info)) is None
    step = {"hidden_states": {"layers": {0: tokens[FIRST_TOKEN], ACCEPT: tokens[FIRST_TOKEN]}}, "embed": dict(tts)}
    payload = manager.process(step, _request([FIRST_TOKEN, SECOND_TOKEN], info))
    assert payload is not None
    return payload


def _decode_span_chunk0(info=None, *, resumable=False):
    """A held chunk 0 released by a committed decode span (speculative decode)."""
    manager = _Manager()
    _embed, _hidden, tokens, _tts = ROWS
    first = _request([FIRST_TOKEN], info, resumable=resumable)
    assert manager.process(_prefill_output(0, len(PROMPT), sampled=None), first) is None
    span = [FIRST_TOKEN, SECOND_TOKEN]
    output = {
        "hidden_states": {"layers": {0: torch.cat([tokens[t] for t in span])}},
        "ids": {"output": span},
        "meta": {"decode_span": True, "committed_token_count": len(span)},
    }
    payload = manager.process(output, _request(span, info, resumable=resumable), new_token_ids=span[1:])
    assert payload is not None and payload.meta.decode_span
    return payload


class _Talker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.text_projection = nn.Linear(THINKER_HIDDEN, TALKER_HIDDEN).to(torch.bfloat16)
        self.hidden_projection = nn.Linear(THINKER_HIDDEN, TALKER_HIDDEN).to(torch.bfloat16)
        self.codec_embedding = nn.Embedding(4300, TALKER_HIDDEN).to(torch.bfloat16)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.codec_embedding(input_ids)


def _model() -> Qwen3OmniMoeForConditionalGeneration:
    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    nn.Module.__init__(model)
    model.talker = _Talker()
    model.config = SimpleNamespace(
        im_start_token_id=IM_START,
        system_token_id=SYSTEM,
        user_token_id=USER,
        assistant_token_id=ASSISTANT,
        tts_pad_token_id=151671,
        talker_config=SimpleNamespace(
            codec_nothink_id=4203,
            codec_think_bos_id=4204,
            codec_think_eos_id=4205,
            codec_pad_id=4196,
            codec_bos_id=4197,
            text_config=SimpleNamespace(hidden_size=TALKER_HIDDEN),
        ),
    )
    model.thinker_config = SimpleNamespace(audio_token_id=AUDIO, image_token_id=IMAGE, video_token_id=VIDEO)
    model.tts_text_spk_token_ids = {"ethan": 2302}
    model.default_tts_text_spk_type = "ethan"
    return model


MODEL = _model()


def _talker_prompt_len(payload) -> int:
    """The Talker prompt length the stage is scheduled with.

    With a scope the chunk declares it and the native data plane resizes the
    placeholder to it; without one the prewarm size stands.
    """
    declared = payload.meta.next_stage_prompt_len
    return declared if declared is not None else compute_talker_prompt_ids_length(PROMPT)


def _talker_prefill(payload):
    span = torch.zeros(_talker_prompt_len(payload), TALKER_HIDDEN, dtype=torch.bfloat16)
    with torch.no_grad():
        return MODEL.talker_preprocess_prefill(None, span, to_dict(payload))


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and torch.equal(a, b)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _roles(prompt: list[int]) -> list[int]:
    return [prompt[i + 1] for i, token in enumerate(prompt) if token == IM_START]


# --------------------------------------------------------------------------
# No scope: the upstream payload
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "info",
    [
        {},
        {"unrelated": ["x"]},
        _info("full"),
        _info("full", False),
        _info(handoff_slice=False),
    ],
    ids=["absent", "unrelated-key", "full", "full-no-slice", "no-slice"],
)
@pytest.mark.parametrize("prefill_chunks", [(len(PROMPT),), (9, len(PROMPT) - 9)])
def test_without_a_scope_chunk0_is_unchanged(info, prefill_chunks):
    baseline = to_dict(_chunk0(None, prefill_chunks))
    payload = to_dict(_chunk0(info, prefill_chunks))
    assert _same(payload, baseline)
    assert "next_stage_prompt_len" not in payload["meta"]
    assert "talker_history_scope" not in payload["meta"]


@pytest.mark.parametrize("build", [_held_chunk0, _decode_span_chunk0], ids=["held", "decode-span"])
def test_without_a_scope_released_chunk0_is_unchanged(build):
    baseline = to_dict(build(None))
    payload = to_dict(build(_info("full", False)))
    assert _same(payload, baseline)
    assert "next_stage_prompt_len" not in payload["meta"]


def _resumable_chunk0(info):
    manager = _Manager()
    _embed, _hidden, tokens, tts = ROWS
    first = _prefill_output(0, len(PROMPT), sampled=tokens[FIRST_TOKEN])
    assert manager.process(first, _request([FIRST_TOKEN], info, resumable=True)) is None
    step = {"hidden_states": {"layers": {0: tokens[FIRST_TOKEN], ACCEPT: tokens[FIRST_TOKEN]}}, "embed": dict(tts)}
    return manager.process(step, _request([FIRST_TOKEN, SECOND_TOKEN], info, resumable=True))


def test_resumable_chunk0_keeps_the_upstream_layout():
    # The normal resumable chunk 0 never reaches the scope code.
    baseline = to_dict(_resumable_chunk0(None))
    payload = to_dict(_resumable_chunk0(_info("reply_only", True)))
    assert _same(payload, baseline)
    assert "next_stage_prompt_len" not in payload["meta"]


def test_resumable_decode_span_release_is_never_scoped(mocker):
    # The decode-span release applies the scope whatever the request kind, so
    # only the resumable check keeps a scoped resumable request (refused by
    # the orchestrator; here it reached the Thinker anyway) unscoped.
    error = mocker.patch.object(q3.logger, "error")
    scoped = _info("reply_only", True)
    assert _decode_span_chunk0(scoped).meta.talker_history_scope == "reply_only"
    baseline = to_dict(_decode_span_chunk0(None, resumable=True))
    payload = to_dict(_decode_span_chunk0(scoped, resumable=True))
    assert _same(payload, baseline)
    assert "next_stage_prompt_len" not in payload["meta"]
    error.assert_called_once()
    assert "resumable" in str(error.call_args.args[-1])


# --------------------------------------------------------------------------
# Relabel
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scope", "roles", "prompt_len"),
    [
        ("current_turn", [SYSTEM, SYSTEM, ASSISTANT, USER, ASSISTANT], (REPLY - USER_2) + 9),
        ("reply_only", [SYSTEM, SYSTEM, ASSISTANT, SYSTEM, ASSISTANT], 9),
    ],
)
def test_scope_relabels_the_talker_prompt(scope, roles, prompt_len):
    baseline = _chunk0()
    payload = _chunk0(_info(scope))
    assert _roles(payload.ids.prompt) == roles
    # Only role tokens change; ids.all and every tensor row are untouched.
    assert len(payload.ids.prompt) == len(PROMPT)
    assert payload.ids.all == baseline.ids.all == [*PROMPT, FIRST_TOKEN]
    assert torch.equal(payload.embed.prefill, baseline.embed.prefill)
    assert payload.hidden_states is None and payload.meta.prefill_holds_accept_hidden
    assert payload.meta.next_stage_prompt_len == prompt_len
    assert payload.meta.talker_history_scope == scope


@pytest.mark.parametrize("handoff_slice", [False, True])
@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("build", [_chunk0, _held_chunk0, _decode_span_chunk0], ids=["chunk0", "held", "decode-span"])
def test_scoped_talker_prefill_is_the_tail_of_the_full_one(build, scope, handoff_slice):
    full_ids, full_embeds, full_update = _talker_prefill(build(None))
    assert full_embeds.shape[0] == FULL_ROWS

    payload = build(_info(scope, handoff_slice))
    ids, embeds, update = _talker_prefill(payload)

    # Prompt length and Talker rows agree, so no row is cut or left unfilled.
    assert embeds.shape[0] == ids.shape[0] == _talker_prompt_len(payload)
    assert (payload.meta.next_stage_prompt_len is None) == (scope == "full" and not handoff_slice)
    offset = SCOPE_OFFSET[scope]
    assert torch.equal(ids, full_ids[offset:])
    assert torch.equal(embeds, full_embeds[offset:])
    assert torch.equal(update["hidden_states"]["trailing_text"], full_update["hidden_states"]["trailing_text"])


# --------------------------------------------------------------------------
# Handoff slice
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("prefill_chunks", [(len(PROMPT),), (9, len(PROMPT) - 9)])
def test_slice_sends_only_the_rows_the_talker_reads(scope, prefill_chunks):
    unsliced = _chunk0(_info(scope), prefill_chunks)
    payload = _chunk0(_info(scope, True), prefill_chunks)

    rows = SLICED_ROWS[scope]
    assert payload.embed.prefill.shape[0] == len(payload.ids.all) == rows
    assert len(payload.ids.prompt) == rows - 1
    assert payload.ids.all[-1] == FIRST_TOKEN
    assert _roles(payload.ids.prompt) == [r for r in _roles(unsliced.ids.prompt)[:-1] if r == USER] + [ASSISTANT]
    # Kept rows are copied, not recomputed.
    first_kept = {"full": USER_2, "current_turn": USER_2, "reply_only": REPLY}[scope]
    kept = [*range(first_kept, len(PROMPT) + 1)]
    if scope == "full":
        kept = [*range(USER_1, ASSISTANT_1), *kept]
    assert torch.equal(payload.embed.prefill, unsliced.embed.prefill[kept])
    assert payload.ids.all == [unsliced.ids.all[i] for i in kept]
    assert payload.meta.next_stage_prompt_len == _talker_prompt_len(unsliced)

    ids_a, embeds_a, update_a = _talker_prefill(unsliced)
    ids_b, embeds_b, update_b = _talker_prefill(payload)
    assert torch.equal(ids_a, ids_b)
    assert torch.equal(embeds_a, embeds_b)
    assert torch.equal(update_a["hidden_states"]["trailing_text"], update_b["hidden_states"]["trailing_text"])


def test_slice_also_cuts_the_unmerged_hidden_rows():
    # The decode-span release keeps both tensors.
    payload = _decode_span_chunk0(_info("current_turn", True))
    assert payload.hidden_states.output.shape[0] == len(payload.ids.prompt) == len(PROMPT) - USER_2
    assert payload.embed.prefill.shape[0] == len(payload.ids.all) == len(PROMPT) - USER_2 + 1
    # Decode rows are not prompt rows.
    assert payload.embed.decode.shape[0] == 1


def test_slice_skips_a_prefill_cut_short():
    # A request that ends during its prefill sends fewer rows than prompt ids.
    # The relabel still applies; the rows go out as they are.
    manager = _Manager()
    info = _info("reply_only", True)
    payload = manager.process(_prefill_output(0, 9, sampled=None), _request([], info), is_finished=True)
    assert payload is not None
    assert payload.embed.prefill.shape[0] == 9
    assert payload.ids.all == PROMPT and len(payload.ids.prompt) == len(PROMPT)
    assert _roles(payload.ids.prompt)[3] == SYSTEM
    assert payload.meta.next_stage_prompt_len == 9


# --------------------------------------------------------------------------
# Talker sizing on the native data plane
# --------------------------------------------------------------------------


def _prewarmed_talker() -> Request:
    # _prewarm_async_chunk_stages sizes the Talker from the full prompt.
    size = max(1, compute_talker_prompt_ids_length(PROMPT))
    return Request("r", [0] * size, SamplingParams(max_tokens=8), pooling_params=None)


@pytest.mark.parametrize("handoff_slice", [False, True])
@pytest.mark.parametrize("scope", SCOPES)
def test_native_resize_sizes_the_talker_to_its_prefill_rows(scope, handoff_slice):
    payload = _chunk0(_info(scope, handoff_slice))
    talker = _prewarmed_talker()
    update = DefaultSchedulingMetadataAdapter().extract(to_dict(payload), model_mode="ar")
    # Full history without the slice is the upstream request: nothing to resize.
    assert (update is None) == (scope == "full" and not handoff_slice)
    if update is not None:
        coordinator = OmniSchedulingCoordinator(stage_id=1, scheduler_max_num_seqs=1, async_chunk=True)
        coordinator._apply_scheduling_update(talker, update)
    _ids, embeds, _update = _talker_prefill(payload)
    assert talker.num_prompt_tokens == len(talker.prompt_token_ids) == embeds.shape[0]
    assert talker.num_prompt_tokens == FULL_ROWS - SCOPE_OFFSET[scope]


def test_without_a_scope_the_prewarm_size_stands():
    payload = _chunk0()
    assert DefaultSchedulingMetadataAdapter().extract(to_dict(payload), model_mode="ar") is None
    _ids, embeds, _update = _talker_prefill(payload)
    assert _prewarmed_talker().num_prompt_tokens == embeds.shape[0] == FULL_ROWS


# --------------------------------------------------------------------------
# Invalid settings
# --------------------------------------------------------------------------


def test_invalid_setting_at_the_thinker_is_logged_and_served_unscoped(mocker):
    error = mocker.patch.object(q3.logger, "error")
    baseline = to_dict(_chunk0())
    payload = to_dict(_chunk0({TALKER_HISTORY_SCOPE_KEY: ["everything"]}))
    assert _same(payload, baseline)
    error.assert_called_once()
    assert "everything" in str(error.call_args.args[-1])


@pytest.mark.parametrize(
    "info",
    [_info("reply_only"), _info(handoff_slice=True), {TALKER_HISTORY_SCOPE_KEY: "bogus"}],
    ids=["scope", "slice", "invalid"],
)
def test_token_only_handoff_refuses_a_scope(info):
    thinker_output = SimpleNamespace(
        request_id="r",
        prompt_token_ids=list(PROMPT),
        outputs=[SimpleNamespace(cumulative_token_ids=[FIRST_TOKEN])],
    )
    with pytest.raises(OmniClientError, match="async_chunk|must be one of"):
        q3.thinker2talker_token_only([thinker_output], prompt={"additional_information": info})


def test_token_only_handoff_without_a_scope_is_unchanged():
    thinker_output = SimpleNamespace(
        request_id="r",
        prompt_token_ids=list(PROMPT),
        outputs=[SimpleNamespace(cumulative_token_ids=[FIRST_TOKEN])],
    )
    plain = q3.thinker2talker_token_only([thinker_output], prompt={})
    full = q3.thinker2talker_token_only([thinker_output], prompt={"additional_information": _info("full", False)})
    assert [p["prompt_token_ids"] for p in plain] == [p["prompt_token_ids"] for p in full]
