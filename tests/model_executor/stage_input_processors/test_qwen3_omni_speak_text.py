# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""speak_text on the Qwen3-Omni Thinker -> Talker handoff.

A speak_text request's chunk 0 must be the chunk 0 of a reply whose tokens
are the given text: the Thinker's own prompt rows, then the text's rows of
the Thinker word-embedding table, q0 in the prefill and the rest as decode
rows in the same chunk.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

import vllm_omni.model_executor.stage_input_processors.qwen3_omni as q3
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.models.qwen3_omni.talker_history_scope import (
    TALKER_HANDOFF_SLICE_KEY,
    TALKER_HISTORY_SCOPE_KEY,
)
from vllm_omni.model_executor.stage_input_processors.text_thinker_talker import TalkerResources

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ACCEPT = 24
HIDDEN = 16
VOCAB = 2048
IM_START, IM_END, NL = 151644, 151645, 198
SYSTEM, USER, ASSISTANT = 8948, 872, 77091
AUDIO = 151675
TTS_IDS = (VOCAB - 3, VOCAB - 2, VOCAB - 1)
TEXT_IDS = [101, 102, 103, 104]

PROMPT = [
    *(IM_START, SYSTEM, NL, 11, 12, IM_END, NL),
    *(IM_START, USER, NL, *[AUDIO] * 5, IM_END, NL),
    *(IM_START, ASSISTANT, NL),
]
PLACEHOLDER = torch.tensor([token == AUDIO for token in PROMPT])
TABLE = torch.randn(VOCAB, HIDDEN, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)


class _Stream:
    def __init__(self, encoded: dict[str, list[int]]) -> None:
        self.encoded = encoded

    def _encode_text(self, text: str, final: bool) -> list[int]:
        assert final
        return list(self.encoded[text])


def _resources(encoded: dict[str, list[int]]) -> TalkerResources:
    return TalkerResources(
        spec=SimpleNamespace(create_stream=lambda: _Stream(encoded)),
        prompt_ids=(IM_START, ASSISTANT, NL),
        tts_ids=TTS_IDS,
        embed_table=TABLE,
    )


@pytest.fixture
def loaded(monkeypatch):
    calls = []

    def load(model, revision=None):
        calls.append((model, revision))
        return _resources({"Say this.": TEXT_IDS, "G": TEXT_IDS[:1]})

    monkeypatch.setattr(q3, "load_talker_resources", load)
    return calls


class _Manager:
    def __init__(self) -> None:
        self.put_req_chunk: defaultdict[str, int] = defaultdict(int)
        self.request_payload: dict[str, dict] = {}
        self._pending_streaming_prefills: dict[str, dict] = {}
        self.model_config = SimpleNamespace(
            model="org/thinker",
            revision="abc123",
            hf_config=SimpleNamespace(
                im_start_token_id=IM_START,
                user_token_id=USER,
                system_token_id=SYSTEM,
                assistant_token_id=ASSISTANT,
                talker_config=SimpleNamespace(accept_hidden_layer=ACCEPT),
                thinker_config=SimpleNamespace(audio_token_id=AUDIO, image_token_id=-1, video_token_id=-2),
            ),
        )

    def _get_model_config(self):
        return self.model_config


def _request(output_token_ids, info, max_tokens=1):
    return SimpleNamespace(
        external_req_id="r",
        prompt_token_ids=list(PROMPT),
        output_token_ids=list(output_token_ids),
        all_token_ids=[*PROMPT, *output_token_ids],
        output_token_count=len(output_token_ids),
        last_output_token_id=output_token_ids[-1] if output_token_ids else None,
        resumable=False,
        num_computed_tokens=len(PROMPT),
        additional_information=serialize_additional_information(info),
        # A speak_text request runs the Thinker for one token (the orchestrator sets max_tokens=1).
        sampling_params=SimpleNamespace(all_stop_token_ids={IM_END}, max_tokens=max_tokens),
    )


def _rows():
    generator = torch.Generator().manual_seed(0)
    embed = torch.randn(len(PROMPT), HIDDEN, generator=generator).to(torch.bfloat16)
    hidden = torch.randn(len(PROMPT), HIDDEN, generator=generator).to(torch.bfloat16)
    return embed, hidden


def _output(embed, hidden, *, sampled=None):
    thinker_embed = {} if sampled is None else {"sampled": sampled}
    return {"hidden_states": {"layers": {0: embed, ACCEPT: hidden}}, "embed": thinker_embed}


def _speak(manager, info, chunks, finished_last=True):
    """Run the prefill in the given row chunks; return the last call's payload."""
    embed, hidden = _rows()
    start, payload = 0, None
    for i, size in enumerate(chunks):
        last = i == len(chunks) - 1
        output = _output(embed[start : start + size], hidden[start : start + size])
        payload = q3.thinker2talker_async_chunk(
            manager, output, _request([7] if last else [], info), is_finished=last and finished_last
        )
        start += size
        if not last:
            assert payload is None
    return payload, embed, hidden


SPEAK = {"speak_text": ["Say this."], "speaker": ["hope-v2"]}


@pytest.mark.parametrize("chunks", [(len(PROMPT),), (6, len(PROMPT) - 6)], ids=["one", "chunked"])
def test_chunk0_is_the_prompt_then_the_given_text(loaded, chunks):
    payload, embed, hidden = _speak(_Manager(), SPEAK, chunks)

    assert loaded == [("org/thinker", "abc123")]
    assert payload.ids.prompt == PROMPT
    assert payload.ids.all == [*PROMPT, TEXT_IDS[0]]
    assert payload.hidden_states is None
    assert payload.meta.prefill_holds_accept_hidden is True
    assert payload.meta.finished.item() is True
    assert payload.speaker == "hope-v2"
    prefill = payload.embed.prefill
    assert prefill.shape == (len(PROMPT) + 1, HIDDEN)
    assert torch.equal(prefill[: len(PROMPT)][PLACEHOLDER], hidden[PLACEHOLDER])
    assert torch.equal(prefill[: len(PROMPT)][~PLACEHOLDER], embed[~PLACEHOLDER])
    assert torch.equal(prefill[len(PROMPT)], TABLE[TEXT_IDS[0]])
    assert torch.equal(payload.embed.decode, TABLE[TEXT_IDS[1:]])
    for name, token in zip(("tts_bos", "tts_eos", "tts_pad"), TTS_IDS):
        assert torch.equal(getattr(payload.embed, name), TABLE[token].view(1, 1, HIDDEN))


def test_chunk0_matches_the_prefill_of_a_reply_that_starts_with_the_text(loaded):
    """The stock path, given the text's first token as the Thinker's sample, builds the same prefill."""
    speak, embed, hidden = _speak(_Manager(), SPEAK, (len(PROMPT),))
    reply_info = {"speaker": ["hope-v2"]}
    reply = q3.thinker2talker_async_chunk(
        _Manager(),
        _output(embed, hidden, sampled=TABLE[TEXT_IDS[:1]]),
        _request([TEXT_IDS[0]], reply_info, max_tokens=64),
        is_finished=False,
    )
    assert reply.ids.all == speak.ids.all
    assert torch.equal(reply.embed.prefill, speak.embed.prefill)


def test_one_token_text_sends_no_decode_rows(loaded):
    payload, _, _ = _speak(_Manager(), {"speak_text": "G"}, (len(PROMPT),))
    assert payload.embed.decode is None
    assert payload.ids.all == [*PROMPT, TEXT_IDS[0]]


def test_later_steps_send_only_the_finish(loaded):
    manager = _Manager()
    _speak(manager, SPEAK, (len(PROMPT),), finished_last=False)
    manager.put_req_chunk["r"] = 1
    embed, hidden = _rows()
    step = _output(embed[:1], hidden[:1])
    assert q3.thinker2talker_async_chunk(manager, step, _request([7, 8], SPEAK), is_finished=False) is None
    last = q3.thinker2talker_async_chunk(manager, step, _request([7, 8], SPEAK), is_finished=True)
    assert last.embed is None
    assert last.meta.finished.item() is True


def test_reply_only_scope_with_handoff_slice_applies_to_the_given_text(loaded):
    info = {**SPEAK, TALKER_HISTORY_SCOPE_KEY: "reply_only", TALKER_HANDOFF_SLICE_KEY: True}
    payload, _, _ = _speak(_Manager(), info, (len(PROMPT),))
    assert payload.meta.talker_history_scope == "reply_only"
    assert payload.ids.all[-1] == TEXT_IDS[0]
    assert payload.embed.prefill.shape[0] == len(payload.ids.all)
    assert torch.equal(payload.embed.prefill[-1], TABLE[TEXT_IDS[0]])
    assert torch.equal(payload.embed.decode, TABLE[TEXT_IDS[1:]])


def test_a_failure_falls_back_to_the_stock_path_without_raising(monkeypatch):
    def broken(*args):
        raise OSError("checkpoint unreadable")

    monkeypatch.setattr(q3, "load_talker_resources", broken)
    payload, _, _ = _speak(_Manager(), SPEAK, (len(PROMPT),))
    # The stock path's finished chunk 0: the prompt alone, an empty reply.
    assert payload.ids.prompt == PROMPT
    assert payload.embed.decode is None


def test_the_processor_reads_speak_text_and_prepares_its_table(loaded):
    assert q3.thinker2talker_async_chunk.supports_speak_text is True
    assert not getattr(q3.thinker2talker_full_payload, "supports_speak_text", False)
    q3.thinker2talker_async_chunk_prepare(model_config=SimpleNamespace(model="org/thinker", revision=None))
    assert loaded == [("org/thinker", None)]
