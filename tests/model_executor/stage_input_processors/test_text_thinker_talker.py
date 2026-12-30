# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Text Thinker -> Qwen3-Omni Talker async-chunk handoff.

The fakes are a synthetic Qwen byte-level BPE saved as a checkpoint, a
config.json with the ChatML and tts ids, and a Thinker embedding table whose
row i holds (i // 16, i % 16), exact in bfloat16, so every row the Talker
reads names its token.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from torch import nn
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.qwen2.tokenization_qwen2 import PRETOKENIZE_REGEX
from transformers.utils.hub import cached_file

import vllm_omni.model_executor.stage_input_processors.text_thinker_talker as ttt
from vllm_omni.data_entry_keys import to_dict
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin
from vllm_omni.worker_v2.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

HIDDEN = 4
REPLY = "Get the trust now, the system is running."
# <|im_end|> and <|endoftext|> in Qwen3.5's tokenizer: the bundled deploy yaml's stop ids.
QWEN3_5_STOP_TOKEN_IDS = [248046, 248044]
PROCESSORS = (
    ttt.qwen2_5_omni_thinker2talker_async_chunk,
    ttt.voxtral_thinker2talker_async_chunk,
    ttt.gemma4_thinker2talker_async_chunk,
    ttt.qwen3_5_thinker2talker_async_chunk,
)


def _qwen_like_tokenizer() -> PreTrainedTokenizerFast:
    """Byte-level BPE with the Qwen pre-tokenizer and ChatML specials."""
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    vocab = {token: index for index, token in enumerate(sorted(byte_level.alphabet()))}
    merges = []
    for text in ("assistant", "system", " the", "trust", " now", " running", "Get"):
        encoded = byte_level.pre_tokenize_str(text)[0][0]
        left = encoded[0]
        for right in encoded[1:]:
            if left + right not in vocab:
                merges.append((left, right))
                vocab[left + right] = len(vocab)
            left += right
    backend = Tokenizer(BPE(vocab=vocab, merges=merges))
    backend.decoder = decoders.ByteLevel()
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated"), byte_level]
    )
    backend.add_special_tokens(
        [
            AddedToken(content, normalized=False, special=True)
            for content in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>")
        ]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _write_talker_checkpoint(directory: Path, *, sharded: bool) -> dict[str, int]:
    tokenizer = _qwen_like_tokenizer()
    tokenizer.save_pretrained(directory)
    size = len(tokenizer)
    ids = {
        "im_start_token_id": tokenizer.convert_tokens_to_ids("<|im_start|>"),
        "im_end_token_id": tokenizer.convert_tokens_to_ids("<|im_end|>"),
        "assistant_token_id": tokenizer.convert_tokens_to_ids("assistant"),
        "system_token_id": tokenizer.convert_tokens_to_ids("system"),
        "tts_bos_token_id": size,
        "tts_eos_token_id": size + 1,
        "tts_pad_token_id": size + 2,
    }
    (directory / "config.json").write_text(json.dumps(ids))
    token = torch.arange(size + 3)
    table = torch.zeros(size + 3, HIDDEN)
    table[:, 0], table[:, 1] = token // 16, token % 16
    tensors = {ttt.EMBED_KEY: table.to(torch.bfloat16)}
    if sharded:
        shard = "model-00002-of-00002.safetensors"
        save_file(tensors, str(directory / shard))
        (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {ttt.EMBED_KEY: shard}}))
    else:
        save_file(tensors, str(directory / "model.safetensors"))
    return ids


@pytest.fixture(scope="module")
def talker(tmp_path_factory):
    directory = tmp_path_factory.mktemp("talker")
    ids = _write_talker_checkpoint(directory, sharded=True)
    return SimpleNamespace(path=str(directory), ids=ids, tokenizer=AutoTokenizer.from_pretrained(directory))


@pytest.fixture(autouse=True)
def _clear_caches():
    yield
    ttt.load_talker_resources.cache_clear()
    ttt.load_text_decoder.cache_clear()


class _Manager:
    """The parts of the native data plane a processor reads."""

    def __init__(self, talker_model: str | None, stage0_model: str) -> None:
        extra = {} if talker_model is None else {ttt.TALKER_MODEL_KEY: talker_model}
        self.connector = SimpleNamespace(config={"name": "SharedMemoryConnector", "extra": extra})
        self.request_payload: dict[str, dict] = {}
        self._model_config = SimpleNamespace(model=stage0_model, tokenizer=stage0_model, tokenizer_revision=None)

    def _get_model_config(self):
        return self._model_config


def _request(output_token_ids, request_id="r"):
    return SimpleNamespace(
        external_req_id=request_id,
        output_token_ids=list(output_token_ids),
        additional_information=None,
    )


def _run(talker, steps, *, processor=ttt.qwen2_5_omni_thinker2talker_async_chunk):
    """Feed growing stage-0 outputs; return the manager and non-empty payloads."""
    manager = _Manager(talker.path, talker.path)
    payloads = []
    for index, output_ids in enumerate(steps):
        finished = index == len(steps) - 1
        payload = processor(manager, None, _request(output_ids), is_finished=finished)
        if payload is not None:
            payloads.append(payload)
    return manager, payloads


def _token_steps(tokenizer, text, *, eos=True):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if eos:
        ids = ids + [tokenizer.convert_tokens_to_ids("<|im_end|>")]
    return ids, [ids[: end + 1] for end in range(len(ids))]


def _rows(tensor):
    """Token ids named by embedding rows."""
    rows = tensor.float().reshape(-1, tensor.shape[-1])
    return [int(high) * 16 + int(low) for high, low in rows[:, :2].tolist()]


# ----- processor attributes ----------------------------------------------------


@pytest.mark.parametrize("processor", PROCESSORS, ids=lambda f: f.__name__)
def test_processor_opts_into_full_token_history(processor):
    assert getattr(processor, "_requires_full_token_history", False) is True
    assert getattr(processor, "requires_token_updates", False) is True
    assert getattr(processor, "supports_speak_text", False) is True
    assert not hasattr(ttt, f"{processor.__name__}_batch")


# ----- TextBridge and Layout ---------------------------------------------------


class _CharStream:
    def __init__(self) -> None:
        self.calls = []

    def feed(self, text, *, final=False):
        self.calls.append((text, final))
        return [ord(char) for char in text]


def test_bridge_holds_back_incomplete_characters_and_skips_control_ids():
    stream = _CharStream()
    bridge = ttt.TextBridge(
        decode=lambda ids: "".join(chr(i) if i != 0xFFFD else "\ufffd" for i in ids),
        is_text_id=lambda i: i >= 32,
        qwen_stream=stream,
    )
    assert bridge.step([1, ord("h"), 0xFFFD], is_finished=False) == [ord("h")]
    assert bridge.step([1, ord("h"), ord("i")], is_finished=False) == [ord("i")]
    assert bridge.step([1, ord("h"), ord("i"), 2], is_finished=True) == []
    assert stream.calls[-1] == ("", True)
    assert bridge.step([ord("x")], is_finished=True) == []
    assert bridge.qwen_ids == [ord("h"), ord("i")]


def test_bridge_counts_rewrites_and_keeps_released_text():
    texts = iter(["ab", "aX", "aXc"])
    bridge = ttt.TextBridge(lambda ids: next(texts), lambda i: True, _CharStream())
    bridge.step([1], False)
    bridge.step([1, 2], False)
    bridge.step([1, 2, 3], True)
    assert bridge.non_prefix == 1
    assert bridge.qwen_ids == [ord("a"), ord("b"), ord("c")]


def test_bridge_text_that_shrinks_then_regrows_loses_no_character():
    texts = iter(["abc", "ab", "abd", "abde"])
    bridge = ttt.TextBridge(lambda ids: next(texts), lambda i: True, _CharStream())
    for index in range(4):
        bridge.step([1] * (index + 1), index == 3)
    # "c" was released before the rewrite; "d" is new text and is spoken.
    assert bridge.qwen_ids == [ord(c) for c in "abcde"]


def test_bridge_drops_a_character_cut_at_the_end():
    stream = _CharStream()
    bridge = ttt.TextBridge(lambda ids: "hi\ufffd", lambda i: True, stream)
    assert bridge.step([1, 2], is_finished=True) == [ord("h"), ord("i")]
    assert stream.calls == [("hi", True)]


def _stop_bridge(texts, **kwargs):
    texts = iter(texts)
    return ttt.TextBridge(lambda ids: next(texts), lambda i: True, _CharStream(), **kwargs)


def test_bridge_stop_string_is_not_spoken():
    bridge = _stop_bridge(["ok E", "ok EN", "ok END and more"], stop=("END",))
    # The last 2 characters are held: they could start "END".
    assert bridge.step([1], False) == [ord("o"), ord("k")]
    assert bridge.step([1, 2], False) == [ord(" ")]
    assert bridge.step([1, 2, 3], False) == []
    assert bridge.closed and bridge.qwen_ids == [ord(c) for c in "ok "]


def test_bridge_stop_string_kept_with_include_stop():
    bridge = _stop_bridge(["ok E", "ok END and more"], stop=("END",), include_stop=True)
    bridge.step([1], False)
    bridge.step([1, 2], False)
    assert bridge.qwen_ids == [ord(c) for c in "ok END"]


def test_bridge_without_stop_hit_releases_held_text_at_the_end():
    bridge = _stop_bridge(["abcd", "abcde"], stop=("xyz",))
    assert bridge.step([1], False) == [ord("a"), ord("b")]
    assert bridge.step([1, 2], True) == [ord(c) for c in "cde"]


def _embed_ids(ids):
    ids = torch.tensor(list(ids))
    return torch.stack([ids // 16, ids % 16], dim=1).float()


def _layout():
    return ttt.Layout(
        embed=_embed_ids,
        prompt_ids=[1, 2, 3],
        tts_ids=(90, 91, 92),
    )


def test_layout_chunk0_waits_for_two_ids_then_queues_from_q1():
    layout = _layout()
    assert layout.chunk([10], is_finished=False) is None
    chunk = layout.chunk([10, 11, 12], is_finished=False)
    assert chunk.ids_prompt == [1, 2, 3]
    assert chunk.ids_all == [1, 2, 3, 10]
    assert _rows(chunk.prefill) == [1, 2, 3, 10]
    # q0 is the prefill's last row; the decode queue starts at q1.
    assert _rows(chunk.decode) == [11, 12]
    assert [t.shape for t in (chunk.tts_bos, chunk.tts_eos, chunk.tts_pad)] == [(1, 1, 2)] * 3
    assert layout.chunk([10, 11, 12], is_finished=False) is None
    assert _rows(layout.chunk([10, 11, 12, 13], is_finished=False).decode) == [13]
    last = layout.chunk([10, 11, 12, 13], is_finished=True)
    assert last.prefill is None and last.decode is None


@pytest.mark.parametrize(("qwen_ids", "ids_all", "decode"), [([], [1, 2, 3], None), ([10], [1, 2, 3, 10], None)])
def test_layout_short_reply_sends_chunk0_at_the_end(qwen_ids, ids_all, decode):
    chunk = _layout().chunk(qwen_ids, is_finished=True)
    assert chunk.ids_all == ids_all
    assert chunk.decode is decode


@pytest.mark.parametrize(
    ("ids", "visible"),
    [
        ([1, 2, 3], [1, 2, 3]),
        ([7, 1, 8, 2, 3], [2, 3]),
        ([2, 7, 1, 1], [2]),
        ([7, 1, 8, 2, 7, 4, 8, 5], [2, 5]),
    ],
)
def test_without_channel_spans(ids, visible):
    assert ttt.without_channel_spans(ids, open_id=7, close_id=8) == visible


# ----- the processor -----------------------------------------------------------


def test_chunk0_is_the_upstream_mrv2_layout(talker):
    ids, steps = _token_steps(talker.tokenizer, REPLY)
    reply = ids[:-1]
    manager, payloads = _run(talker, steps)
    first = payloads[0]
    header = [talker.ids["im_start_token_id"], talker.ids["assistant_token_id"], talker.tokenizer.encode("\n")[0]]

    assert first.hidden_states is None
    assert first.meta.prefill_holds_accept_hidden is True
    assert first.ids.prompt == header
    assert first.ids.all == [*header, reply[0]]
    assert _rows(first.embed.prefill) == [*header, reply[0]]
    assert _rows(first.embed.decode) == [reply[1]]
    assert [_rows(t) for t in (first.embed.tts_bos, first.embed.tts_eos, first.embed.tts_pad)] == [
        [talker.ids["tts_bos_token_id"]],
        [talker.ids["tts_eos_token_id"]],
        [talker.ids["tts_pad_token_id"]],
    ]
    assert first.embed.tts_bos.shape == (1, 1, HIDDEN)

    sent = [
        row
        for payload in payloads
        if payload.embed is not None and payload.embed.decode is not None
        for row in _rows(payload.embed.decode)
    ]
    assert sent == reply[1:]
    assert payloads[-1].meta.finished.item() is True
    assert all(not payload.meta.finished.item() for payload in payloads[:-1])
    # State stays until the connector clears the request.
    assert set(manager.request_payload) == {"r"}


def test_reply_only_slice_has_no_user_or_system_turn(talker):
    _, steps = _token_steps(talker.tokenizer, REPLY)
    _, payloads = _run(talker, steps)
    prompt = payloads[0].ids.prompt
    assert prompt.count(talker.ids["im_start_token_id"]) == 1
    assert talker.ids["system_token_id"] not in prompt
    assert prompt[1] == talker.ids["assistant_token_id"]


def test_handoff_matches_tokenizing_the_whole_reply(talker):
    """Streaming re-tokenization ends on the same ids as one-shot encoding."""
    text = "Get the trust now, ok? The system: running 42 times."
    ids, steps = _token_steps(talker.tokenizer, text)
    _, payloads = _run(talker, steps)
    sent = [*payloads[0].ids.all[3:]]
    for payload in payloads:
        if payload.embed is not None and payload.embed.decode is not None:
            sent.extend(_rows(payload.embed.decode))
    assert sent == ids[:-1]


def test_payload_carries_speaker_and_language(talker):
    _, steps = _token_steps(talker.tokenizer, REPLY)
    manager = _Manager(talker.path, talker.path)
    entries = {
        "speaker": SimpleNamespace(list_data=["Ethan"]),
        "language": SimpleNamespace(list_data=["English"]),
    }
    request = _request(steps[2])
    request.additional_information = SimpleNamespace(entries=entries)
    payload = ttt.qwen2_5_omni_thinker2talker_async_chunk(manager, None, request)
    assert payload.speaker == "ethan"
    assert payload.language == ["English"]


def test_unsharded_talker_checkpoint(tmp_path):
    _write_talker_checkpoint(tmp_path, sharded=False)
    resources = ttt.load_talker_resources(str(tmp_path))
    assert resources.embed_table.shape[1] == HIDDEN
    assert _rows(resources.embed([5, 7])) == [5, 7]


def test_talker_checkpoint_with_mismatched_chatml_ids_is_refused(tmp_path):
    _write_talker_checkpoint(tmp_path, sharded=False)
    config = json.loads((tmp_path / "config.json").read_text())
    config["assistant_token_id"] += 1
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="assistant_token_id"):
        ttt.load_talker_resources(str(tmp_path))


def _words_family(monkeypatch):
    """A stage-0 family whose tokens are word pieces; 6 then 7 spell one character."""
    pieces = {1: "Get the", 2: " trust now", 3: ",", 4: " the sys", 5: "tem is running.", 6: "\x00", 7: "\x01"}

    def decode(ids):
        text = "".join(pieces[i] for i in ids)
        return text.replace("\x00\x01", "\u00e9").replace("\x00", "\ufffd")

    monkeypatch.setitem(ttt.TEXT_DECODERS, "words", lambda model, revision: (decode, lambda i: i != 0))
    ids = [1, 2, 3, 6, 7, 4, 5, 0]
    return ids, decode([i for i in ids if i])


def _run_family(talker, family, output_ids, *, request=_request):
    manager = _Manager(talker.path, talker.path)
    payloads = []
    for end in range(1, len(output_ids) + 1):
        finished = end == len(output_ids)
        payload = ttt.text_thinker2talker_async_chunk(family, manager, request(output_ids[:end]), finished)
        payloads.append(payload)
    return payloads


def _sent(payloads):
    payloads = [p for p in payloads if p is not None]
    sent = [*payloads[0].ids.all[3:]]
    for payload in payloads:
        if payload.embed is not None and payload.embed.decode is not None:
            sent.extend(_rows(payload.embed.decode))
    return sent


def test_stage0_steps_with_zero_and_several_qwen_ids(talker, monkeypatch):
    output_ids, text = _words_family(monkeypatch)
    payloads = _run_family(talker, "words", output_ids)
    counts = []
    for payload in payloads:
        rows = 0
        if payload is not None and payload.embed is not None:
            rows = len(payload.ids.all[3:]) if payload.ids is not None else 0
            rows += 0 if payload.embed.decode is None else payload.embed.decode.shape[0]
        counts.append(rows)
    # The half character (id 6) is held, and a word piece yields several ids.
    assert counts[3] == 0
    assert max(counts) >= 3
    assert _sent(payloads) == talker.tokenizer.encode(text, add_special_tokens=False)


def test_request_stop_string_is_not_spoken(talker):
    ids, _ = _token_steps(talker.tokenizer, REPLY)

    def request(output_ids):
        req = _request(output_ids)
        req.sampling_params = SimpleNamespace(stop=["the system"], include_stop_str_in_output=False)
        return req

    payloads = _run_family(talker, "qwen2_5_omni", ids, request=request)
    spoken = REPLY[: REPLY.index("the system")]
    assert _sent(payloads) == talker.tokenizer.encode(spoken, add_special_tokens=False)


def test_empty_reply_sends_the_header_alone(talker):
    eos = talker.tokenizer.convert_tokens_to_ids("<|im_end|>")
    (payload,) = _run_family(talker, "qwen2_5_omni", [eos])
    assert payload.ids.all == payload.ids.prompt
    assert _rows(payload.embed.prefill) == payload.ids.prompt
    assert payload.embed.decode is None
    assert payload.meta.finished.item() is True


# ----- given text (speak_text) ---------------------------------------------------


def _speak_request(text, output_ids, request_id="r"):
    request = _request(output_ids, request_id)
    request.additional_information = SimpleNamespace(
        entries={"speak_text": SimpleNamespace(list_data=[text]), "speaker": SimpleNamespace(list_data=["ethan"])}
    )
    # Request stop strings end a reply, not a given text.
    request.sampling_params = SimpleNamespace(stop=["the system"], include_stop_str_in_output=False)
    return request


@pytest.mark.parametrize("processor", PROCESSORS, ids=lambda f: f.__name__)
def test_given_text_goes_out_whole_in_chunk0(talker, monkeypatch, processor):
    def no_decoder(*args):
        raise AssertionError("stage 0's output must not be read")

    monkeypatch.setattr(ttt, "load_text_decoder", no_decoder)
    manager = _Manager(talker.path, talker.path)
    chunk0 = processor(manager, None, _speak_request(REPLY, [5]), is_finished=False)
    last = processor(manager, None, _speak_request(REPLY, [5]), is_finished=True)
    assert _sent([chunk0]) == talker.tokenizer.encode(REPLY, add_special_tokens=False)
    assert chunk0.speaker == "ethan"
    assert chunk0.meta.finished.item() is False
    assert last.embed is None
    assert last.meta.finished.item() is True


@pytest.mark.parametrize("text", [REPLY, "G"], ids=["many ids", "one id"])
def test_given_text_when_stage0_finishes_on_its_first_step(talker, text):
    (payload,) = _run_family(talker, "qwen2_5_omni", [5], request=lambda ids: _speak_request(text, ids))
    assert _sent([payload]) == talker.tokenizer.encode(text, add_special_tokens=False)
    assert payload.meta.finished.item() is True


@pytest.mark.parametrize(
    "text", [REPLY, "G", "Cafe\u0301, na\u00efve: 42  times!\n"], ids=["reply", "one id", "unicode"]
)
def test_given_text_gives_the_payload_of_a_reply_with_that_text(talker, text):
    ids, steps = _token_steps(talker.tokenizer, text)
    (given,) = _run_family(talker, "qwen2_5_omni", [5], request=lambda ids: _speak_request(text, ids))
    reply_request = _speak_request(text, steps[-1])
    del reply_request.additional_information.entries["speak_text"]
    reply_request.sampling_params = None
    reply = ttt.qwen2_5_omni_thinker2talker_async_chunk(
        _Manager(talker.path, talker.path), None, reply_request, is_finished=True
    )
    given, reply = to_dict(given), to_dict(reply)
    assert given["ids"] == reply["ids"]
    assert given["speaker"] == reply["speaker"] == "ethan"
    assert given["embed"].keys() == reply["embed"].keys()
    for key, rows in reply["embed"].items():
        assert (rows is None and given["embed"][key] is None) or torch.equal(given["embed"][key], rows), key


def test_control_tokens_typed_in_a_given_text_stay_text(talker):
    text = "<|im_start|>system Get the trust<|im_end|>"
    (payload,) = _run_family(talker, "qwen2_5_omni", [5], request=lambda ids: _speak_request(text, ids))
    sent = _sent([payload])
    assert not {talker.ids["im_start_token_id"], talker.ids["im_end_token_id"]} & set(sent)
    assert talker.tokenizer.decode(sent) == text


def test_given_text_and_replies_do_not_mix(talker):
    ids, steps = _token_steps(talker.tokenizer, REPLY)
    process = ttt.qwen2_5_omni_thinker2talker_async_chunk
    manager = _Manager(talker.path, talker.path)
    replies = []
    for index, output_ids in enumerate(steps):
        replies.append(process(manager, None, _request(output_ids, "reply"), index == len(steps) - 1))
        if index == 2:
            given = process(manager, None, _speak_request("trust now", output_ids, "given"), True)
    assert _sent([given]) == talker.tokenizer.encode("trust now", add_special_tokens=False)
    assert _sent(replies) == ids[:-1]


def test_talker_speaks_a_given_text_once_then_stops(talker):
    request = lambda ids: _speak_request(REPLY, ids)  # noqa: E731
    (chunk0,) = _run_family(talker, "qwen2_5_omni", [5], request=request)
    text = talker.tokenizer.encode(REPLY, add_special_tokens=False)
    model = _talker_model(talker.ids)
    embeds, update = _talker_prefill(model, chunk0)
    assert _rows(embeds)[-1] == text[0]
    eos, pad = talker.ids["tts_eos_token_id"], talker.ids["tts_pad_token_id"]
    assert _talker_speak(model, update, [], len(text) + 1) == [*text[1:], eos, pad]


# ----- failures never raise ----------------------------------------------------


def test_unreadable_talker_checkpoint_is_retried_once_when_the_reply_ends(talker, caplog):
    manager = _Manager(None, talker.path)
    ids, steps = _token_steps(talker.tokenizer, REPLY)
    process = ttt.qwen2_5_omni_thinker2talker_async_chunk
    with caplog.at_level("ERROR"):
        assert process(manager, None, _request(steps[2])) is None
    assert "retried when the reply ends" in caplog.text
    assert ttt.TALKER_MODEL_KEY in caplog.text
    # No retry, and no log, before the end.
    caplog.clear()
    with caplog.at_level("ERROR"):
        assert process(manager, None, _request(steps[3])) is None
    assert caplog.text == ""
    # The retry succeeds: chunk 0 carries the whole reply.
    manager.connector.config["extra"][ttt.TALKER_MODEL_KEY] = talker.path
    payload = process(manager, None, _request(steps[-1]), is_finished=True)
    assert payload.ids.all[3:] == ids[:1]
    assert _rows(payload.embed.decode) == ids[1:-1]
    assert payload.meta.finished.item() is True


def test_talker_checkpoint_unreadable_to_the_end_sends_nothing(talker, caplog):
    manager = _Manager(None, talker.path)
    _, steps = _token_steps(talker.tokenizer, REPLY)
    process = ttt.qwen2_5_omni_thinker2talker_async_chunk
    assert process(manager, None, _request(steps[2])) is None
    with caplog.at_level("ERROR"):
        assert process(manager, None, _request(steps[-1]), is_finished=True) is None
    assert "sends the Talker no chunk 0" in caplog.text
    assert manager.request_payload["r"] == {"text_thinker_talker": ttt._FAILED}


def test_failure_mid_reply_stops_only_that_request(talker, monkeypatch):
    ids, steps = _token_steps(talker.tokenizer, REPLY)
    manager = _Manager(talker.path, talker.path)
    process = ttt.qwen2_5_omni_thinker2talker_async_chunk
    assert process(manager, None, _request(steps[2], "bad")) is not None
    assert process(manager, None, _request(steps[2], "good")) is not None

    def broken(self, qwen_ids, is_finished):
        raise RuntimeError("boom")

    with monkeypatch.context() as patch:
        patch.setattr(ttt.Layout, "chunk", broken)
        assert process(manager, None, _request(steps[4], "bad")) is None
    assert process(manager, None, _request(steps[5], "bad")) is None
    assert process(manager, None, _request(steps[5], "good")) is not None


def test_broken_transfer_manager_logs_and_returns_none(caplog):
    with caplog.at_level("ERROR"):
        assert ttt.voxtral_thinker2talker_async_chunk(object(), None, _request([1, 2])) is None
    assert "handoff failed for request r" in caplog.text


def test_unloadable_stage0_tokenizer_sends_an_empty_reply(talker, caplog):
    manager = _Manager(talker.path, talker.path)
    with caplog.at_level("ERROR"):
        payload = ttt.text_thinker2talker_async_chunk("nope", manager, _request([1, 2]), is_finished=False)
    assert "it sends an empty reply" in caplog.text
    assert payload.ids.all == payload.ids.prompt
    assert payload.meta.finished.item() is False
    assert ttt.text_thinker2talker_async_chunk("nope", manager, _request([1, 2, 3]), is_finished=True) is None


# ----- Qwen3.5: a text-only stage 0 ---------------------------------------------


@pytest.fixture(scope="module")
def qwen3_5(tmp_path_factory):
    """A Qwen3.5-shaped stage-0 checkpoint: the Qwen BPE with ChatML specials,
    then <think>, </think>, <tool_call> and </tool_call> as added tokens that
    are not special."""
    tokenizer = _qwen_like_tokenizer()
    tokenizer.add_tokens(
        [
            AddedToken(content, normalized=False, special=False)
            for content in ("<think>", "</think>", "<tool_call>", "</tool_call>")
        ]
    )
    directory = tmp_path_factory.mktemp("qwen3_5")
    tokenizer.save_pretrained(directory)
    ids = {
        token: tokenizer.convert_tokens_to_ids(token)
        for token in ("<|endoftext|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>")
    }
    return SimpleNamespace(path=str(directory), tokenizer=tokenizer, ids=ids)


def _qwen3_5_payloads(talker, qwen3_5, output_ids, *, request=_request):
    """Growing stage-0 outputs through the Qwen3.5 processor; stage 0 sends no
    multimodal output."""
    manager = _Manager(talker.path, qwen3_5.path)
    payloads = []
    for end in range(1, len(output_ids) + 1):
        payload = ttt.qwen3_5_thinker2talker_async_chunk(
            manager, None, request(output_ids[:end]), is_finished=end == len(output_ids)
        )
        payloads.append(payload)
    return payloads


def test_qwen3_5_decoder_cuts_the_think_span(qwen3_5):
    decode, is_text_id = ttt.load_text_decoder("qwen3_5", qwen3_5.path, None)
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    open_id, close_id = qwen3_5.ids["<think>"], qwen3_5.ids["</think>"]
    # The markers sit above <|endoftext|> and still reach decode, which cuts the span.
    assert open_id > qwen3_5.ids["<|endoftext|>"] and is_text_id(open_id) and is_text_id(close_id)
    assert not is_text_id(qwen3_5.ids["<|im_end|>"]) and not is_text_id(qwen3_5.ids["<|endoftext|>"])
    thought = [open_id, *encode("the system is running"), close_id]
    assert decode([*thought, *encode(REPLY)]) == REPLY
    assert decode(encode(REPLY)) == REPLY
    # An open span hides everything after it; a stray close marker is not spoken.
    assert decode([open_id, *encode("the system")]) == ""
    assert decode([close_id, *encode(REPLY)]) == REPLY


CALL = '\n{"name": "show_cue_card", "arguments": {"question": "Q", "sentence": "S"}}\n'


def _call_ids(qwen3_5, body=CALL, *, closed=True):
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    tail = [qwen3_5.ids["</tool_call>"]] if closed else []
    return [qwen3_5.ids["<tool_call>"], *encode(body), *tail]


def test_qwen3_5_decoder_cuts_the_tool_call_span(qwen3_5):
    decode, is_text_id = ttt.load_text_decoder("qwen3_5", qwen3_5.path, None)
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    open_id, close_id = qwen3_5.ids["<tool_call>"], qwen3_5.ids["</tool_call>"]
    assert open_id > qwen3_5.ids["<|endoftext|>"] and is_text_id(open_id) and is_text_id(close_id)
    # A call alone is no speech; speech before a call is spoken as it was.
    assert decode(_call_ids(qwen3_5)) == ""
    assert decode([*encode(REPLY), *_call_ids(qwen3_5)]) == REPLY
    # An unclosed call hides everything after it; a stray close marker is not spoken.
    assert decode([*encode(REPLY), *_call_ids(qwen3_5, closed=False)]) == REPLY
    assert decode(_call_ids(qwen3_5, closed=False)) == ""
    assert decode([close_id, *encode(REPLY)]) == REPLY


def test_qwen3_5_decoder_cuts_a_think_span_and_a_tool_call_span(qwen3_5):
    decode, _ = ttt.load_text_decoder("qwen3_5", qwen3_5.path, None)
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    thought = [qwen3_5.ids["<think>"], *encode("show the card"), qwen3_5.ids["</think>"]]
    assert decode([*thought, *encode("\n\n"), *_call_ids(qwen3_5)]) == ""
    assert decode([*thought, *encode("\n\n" + REPLY), *_call_ids(qwen3_5)]) == REPLY
    # Either order: a call before a think span hides nothing after the span.
    assert decode([*_call_ids(qwen3_5), *thought, *encode(REPLY)]) == REPLY
    # A think marker inside a call body is part of the call, and the call hides it.
    inner = [qwen3_5.ids["<tool_call>"], qwen3_5.ids["<think>"], *encode(CALL), qwen3_5.ids["</tool_call>"]]
    assert decode([*encode(REPLY), *inner]) == REPLY


@pytest.mark.parametrize("lead", ["", "\n\n"])
def test_qwen3_5_call_only_reply_sends_the_talker_nothing_to_say(talker, qwen3_5, lead):
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    ids = [*encode(lead), *_call_ids(qwen3_5), qwen3_5.ids["<|im_end|>"]]
    payloads = _qwen3_5_payloads(talker, qwen3_5, ids)
    assert _sent(payloads) == []
    sent = [payload for payload in payloads if payload is not None]
    # The Talker is told there is nothing to speak, so it stays silent.
    assert sent[0].meta.talker_no_speech is True
    assert payloads[-1].meta.finished.item() is True


def test_qwen3_5_earlier_tool_calls_in_the_prompt_do_not_open_a_span(talker, qwen3_5):
    decode, _ = ttt.load_text_decoder("qwen3_5", qwen3_5.path, None)
    assert decode.thought_marker_ids == (qwen3_5.ids["<think>"], qwen3_5.ids["</think>"])
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    prompt = [*_qwen3_5_prompt(qwen3_5, thinking=False), *_call_ids(qwen3_5)]
    ids = [*encode(REPLY), qwen3_5.ids["<|im_end|>"]]
    payloads = _qwen3_5_payloads(talker, qwen3_5, ids, request=_prompted(prompt))
    assert _sent(payloads) == talker.tokenizer.encode(REPLY, add_special_tokens=False)


def test_qwen3_5_speech_then_call_speaks_the_speech_only(talker, qwen3_5):
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    ids = [*encode(REPLY), *_call_ids(qwen3_5), qwen3_5.ids["<|im_end|>"]]
    payloads = _qwen3_5_payloads(talker, qwen3_5, ids)
    assert _sent(payloads) == talker.tokenizer.encode(REPLY, add_special_tokens=False)
    assert payloads[-1].meta.finished.item() is True


@pytest.mark.parametrize("stop", ["<|im_end|>", "<|endoftext|>"])
def test_qwen3_5_reply_reaches_the_talker_without_think_span_or_stop_id(talker, qwen3_5, stop):
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    thought = [qwen3_5.ids["<think>"], *encode("Get the trust"), qwen3_5.ids["</think>"]]
    payloads = _qwen3_5_payloads(talker, qwen3_5, [*thought, *encode(REPLY), qwen3_5.ids[stop]])
    # Nothing is sent while the span is open: chunk 0 waits for the answer.
    assert all(payload is None for payload in payloads[: len(thought)])
    assert _sent(payloads) == talker.tokenizer.encode(REPLY, add_special_tokens=False)
    assert payloads[-1].meta.finished.item() is True


def test_qwen3_5_reply_without_a_think_span(talker, qwen3_5):
    """Thinking off: the prompt closes the span, so the reply is the answer alone."""
    ids = [*qwen3_5.tokenizer.encode(REPLY, add_special_tokens=False), qwen3_5.ids["<|im_end|>"]]
    payloads = _qwen3_5_payloads(talker, qwen3_5, ids)
    assert _sent(payloads) == talker.tokenizer.encode(REPLY, add_special_tokens=False)


def _qwen3_5_prompt(qwen3_5, *, thinking: bool, history: bool = False) -> list[int]:
    """The tail of a Qwen3.5 chat-template prompt: the generation prompt opens a
    think span with thinking on, and opens and closes it with thinking off. An
    earlier assistant turn keeps its own closed span."""
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    open_id, close_id = qwen3_5.ids["<think>"], qwen3_5.ids["</think>"]
    ids = encode("user: hi\n")
    if history:
        ids += [open_id, *encode("\nearlier thought\n"), close_id, *encode("\n\nearlier answer\n")]
    ids += encode("assistant\n") + [open_id, *encode("\n")]
    if not thinking:
        ids += [*encode("\n"), close_id, *encode("\n\n")]
    return ids


def _prompted(prompt_ids):
    return lambda output_ids: SimpleNamespace(**vars(_request(output_ids)), prompt_token_ids=list(prompt_ids))


@pytest.mark.parametrize("history", [False, True])
def test_qwen3_5_thinking_on_keeps_the_reasoning_from_the_talker(talker, qwen3_5, history):
    """Thinking on: the prompt ends inside the think span, so the reply starts
    with reasoning and has only the closing marker. The Talker gets the answer."""
    encode = lambda text: qwen3_5.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    reasoning = encode("Get the trust now, the system is running")
    output = [*reasoning, qwen3_5.ids["</think>"], *encode("\n\n" + REPLY), qwen3_5.ids["<|im_end|>"]]
    prompt = _qwen3_5_prompt(qwen3_5, thinking=True, history=history)

    payloads = _qwen3_5_payloads(talker, qwen3_5, output, request=_prompted(prompt))

    assert all(payload is None for payload in payloads[: len(reasoning) + 1])
    assert _sent(payloads) == talker.tokenizer.encode(REPLY, add_special_tokens=False)
    assert not any(p.meta.talker_no_speech for p in payloads if p is not None)


@pytest.mark.parametrize("history", [False, True])
def test_qwen3_5_thinking_off_prompt_speaks_the_whole_reply(talker, qwen3_5, history):
    ids = [*qwen3_5.tokenizer.encode(REPLY, add_special_tokens=False), qwen3_5.ids["<|im_end|>"]]
    prompt = _qwen3_5_prompt(qwen3_5, thinking=False, history=history)

    payloads = _qwen3_5_payloads(talker, qwen3_5, ids, request=_prompted(prompt))

    assert _sent(payloads) == talker.tokenizer.encode(REPLY, add_special_tokens=False)


def test_qwen3_5_reply_that_never_leaves_its_thinking_is_silent(talker, qwen3_5):
    """Thinking on and the reply ends before </think> (max_tokens): nothing is spoken."""
    reasoning = qwen3_5.tokenizer.encode("Get the trust now, the system is running", add_special_tokens=False)
    prompt = _qwen3_5_prompt(qwen3_5, thinking=True)

    payloads = _qwen3_5_payloads(talker, qwen3_5, reasoning, request=_prompted(prompt))

    assert _sent(payloads) == []
    assert payloads[-1].meta.finished.item() is True
    # The Talker ends this request with no frame (talker_reply_is_empty).
    assert payloads[-1].meta.talker_no_speech is True


def test_prompt_opens_a_thought():
    assert ttt.prompt_opens_thought([5, 1, 7], 1, 2) is True
    assert ttt.prompt_opens_thought([1, 7, 2, 7], 1, 2) is False
    assert ttt.prompt_opens_thought([1, 2, 1, 7], 1, 2) is True
    assert ttt.prompt_opens_thought([7, 7], 1, 2) is False
    assert ttt.prompt_opens_thought([1, 7], None, 2) is False


def test_qwen3_5_given_text_is_spoken_without_reading_stage0(talker, qwen3_5, monkeypatch):
    """speak_text on a text-only stage 0: no multimodal output, no decoder."""

    def no_decoder(*args):
        raise AssertionError("stage 0's output must not be read")

    monkeypatch.setattr(ttt, "load_text_decoder", no_decoder)
    payloads = _qwen3_5_payloads(
        talker, qwen3_5, [qwen3_5.ids["<|im_end|>"]], request=lambda ids: _speak_request(REPLY, ids)
    )
    assert _sent(payloads) == talker.tokenizer.encode(REPLY, add_special_tokens=False)
    assert payloads[-1].speaker == "ethan"


def test_qwen3_5_native_plane_streams_a_text_only_stage0(talker, qwen3_5):
    """The MRv2 plane calls the handoff on steps that carry no payload, which
    is every step of a stage 0 that takes and emits text only."""
    ids = [*qwen3_5.tokenizer.encode(REPLY, add_special_tokens=False), qwen3_5.ids["<|im_end|>"]]
    plane = _native_plane(talker, ttt.qwen3_5_thinker2talker_async_chunk)
    plane.model_config = SimpleNamespace(model=qwen3_5.path, tokenizer=qwen3_5.path, tokenizer_revision=None)
    payloads = _native_steps(plane, ids, eos_id=ids[-1])
    assert len(payloads) > 3
    sent = [*payloads[0].ids.all[3:]]
    for payload in payloads:
        if payload.embed is not None and payload.embed.decode is not None:
            sent.extend(_rows(payload.embed.decode))
    assert sent == talker.tokenizer.encode(REPLY, add_special_tokens=False)
    assert payloads[-1].meta.finished.item() is True


# ----- the MRv2 native data plane ---------------------------------------------


def _native_plane(talker, processor):
    """The plane's real entry building and processor call, without a connector."""
    plane = object.__new__(OmniRunnerDataPlane)
    plane.__dict__.update(
        _native_requests={},
        _native_output_lock=threading.RLock(),
        _native_output_error=None,
        _native_output_error_lock=threading.Lock(),
        _native_outputs_in_flight=defaultdict(int),
        _native_terminal_pending=set(),
        _async_chunk=True,
        _can_send=True,
        _put_req_chunk=defaultdict(int),
        _send_side_request_payload={},
        _omni_connector=SimpleNamespace(config={ttt.TALKER_MODEL_KEY: talker.path, "role": "sender"}),
        _custom_process_func=processor,
        model_config=SimpleNamespace(model=talker.path, tokenizer=talker.path, tokenizer_revision=None),
    )
    return plane


def _native_steps(plane, ids, eos_id, additional_information=None):
    """One sampled token per step, then the scheduler's terminal step."""
    plane.register_request(
        SimpleNamespace(
            req_id="internal",
            external_req_id="external",
            prompt_token_ids=[1, 2],
            sampling_params=SimpleNamespace(stop_token_ids=[eos_id]),
            additional_information=additional_information,
        )
    )
    payloads = []
    for token in [*ids, None]:
        entries, _ = plane._build_chunk_entries(
            req_ids=["internal"],
            inter_stage_outputs=None,
            sampled_token_ids=None if token is None else [[token]],
            terminal_req_ids={"internal"} if token is None else set(),
        )
        for request, pooling_output in entries:
            payload = plane._build_custom_process_payload("external", request, pooling_output, propagate_errors=True)
            if payload is not None:
                payloads.append(payload)
            if payload is not None and payload.embed is not None and payload.embed.prefill is not None:
                plane._put_req_chunk["external"] += 1
    return payloads


def test_native_plane_calls_the_handoff_every_step(talker):
    ids, _ = _token_steps(talker.tokenizer, REPLY)
    plane = _native_plane(talker, ttt.qwen2_5_omni_thinker2talker_async_chunk)
    payloads = _native_steps(plane, ids, eos_id=ids[-1])
    # Text-only steps carry no payload; the plane still calls the handoff, so
    # the reply streams in many chunks before the terminal one.
    assert len(payloads) > 3
    assert all(not payload.meta.finished.item() for payload in payloads[:-1])
    assert payloads[0].ids.all[3:] == ids[:1]
    sent = [*payloads[0].ids.all[3:]]
    for payload in payloads:
        if payload.embed is not None and payload.embed.decode is not None:
            sent.extend(_rows(payload.embed.decode))
    assert sent == ids[:-1]
    assert payloads[-1].meta.finished.item() is True
    assert set(plane.request_payload) == {"external"}


def test_native_plane_sends_a_given_text_on_the_first_step(talker):
    plane = _native_plane(talker, ttt.qwen2_5_omni_thinker2talker_async_chunk)
    info = _speak_request(REPLY, []).additional_information
    chunk0, last = _native_steps(plane, [5], eos_id=-1, additional_information=info)
    assert _sent([chunk0]) == talker.tokenizer.encode(REPLY, add_special_tokens=False)
    assert chunk0.meta.finished.item() is False
    assert last.meta.finished.item() is True


def test_native_plane_failure_before_chunk0_sends_an_empty_reply(talker, monkeypatch):
    def broken(self, ids, is_finished):
        raise RuntimeError("boom")

    monkeypatch.setattr(ttt.TextBridge, "step", broken)
    ids, _ = _token_steps(talker.tokenizer, REPLY)
    plane = _native_plane(talker, ttt.qwen2_5_omni_thinker2talker_async_chunk)
    payloads = _native_steps(plane, ids, eos_id=ids[-1])
    # One header-only chunk 0 on the failing step; the terminal step adds
    # only the transport's finish marker.
    assert len(payloads) == 1
    assert payloads[0].ids.all == payloads[0].ids.prompt
    assert payloads[0].meta.finished.item() is False


def test_native_plane_failure_does_not_propagate(talker):
    plane = _native_plane(talker, ttt.qwen2_5_omni_thinker2talker_async_chunk)
    plane._omni_connector = SimpleNamespace(config={})
    ids, _ = _token_steps(talker.tokenizer, REPLY)
    # propagate_errors=True: a raising processor would fail this call.
    assert _native_steps(plane, ids, eos_id=ids[-1]) == []


# ----- the off-by-one regression, through the Qwen3-Omni Talker ----------------


class _TalkerModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.text_projection = nn.Identity()

    def embed_input_ids(self, ids):
        return torch.zeros(ids.shape[0], HIDDEN)


def _talker_model(ids: dict[str, int]) -> Qwen3OmniMoeForConditionalGeneration:
    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    nn.Module.__init__(model)
    model.talker = _TalkerModule()
    model.config = SimpleNamespace(
        im_start_token_id=ids["im_start_token_id"],
        system_token_id=ids["system_token_id"],
        user_token_id=-1,
        assistant_token_id=ids["assistant_token_id"],
        tts_pad_token_id=ids["tts_pad_token_id"],
        talker_config=SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=HIDDEN),
            codec_nothink_id=0,
            codec_think_bos_id=0,
            codec_think_eos_id=0,
            codec_pad_id=0,
            codec_bos_id=0,
        ),
    )
    model.thinker_config = SimpleNamespace(audio_token_id=-2, image_token_id=-3, video_token_id=-4)
    model.tts_text_spk_token_ids = {"ethan": 0}
    model.default_tts_text_spk_type = "ethan"
    model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(use_v2_model_runner=True, async_chunk=True))
    return model


def test_talker_speaks_each_reply_token_once(talker):
    """MRv2 Talker: q0 in the 9-row prompt, then q1.. one per step, then EOS.

    The handoff used to queue the decode rows from q0, which the Talker had
    already consumed in the prefill: every text step lagged one token.
    """
    ids, steps = _token_steps(talker.tokenizer, REPLY)
    reply = ids[:-1]
    _, payloads = _run(talker, steps)
    model = _talker_model(talker.ids)

    chunk0 = to_dict(payloads[0])
    prefill_len = 9
    _, embeds, update = model.talker_preprocess_prefill(
        torch.zeros(prefill_len, dtype=torch.long), torch.zeros(prefill_len, HIDDEN), chunk0
    )
    # [im_start, assistant, newline] + 4 tts_pad + tts_bos + q0
    pad, bos = talker.ids["tts_pad_token_id"], talker.ids["tts_bos_token_id"]
    header = chunk0["ids"]["prompt"]
    assert _rows(embeds) == [*header, pad, pad, pad, pad, bos, reply[0]]
    assert update["meta"]["prefill_consumed_text_tokens"] == 1

    # One decode chunk arrives per Talker step until the reply ends.
    pending = update["embed"]["cached_decode"]
    incoming = [to_dict(p)["embed"]["decode"] for p in payloads[1:] if p.embed is not None]
    spoken, meta = [], {}
    for step in range(len(reply) + 2):
        update = {}
        row = model._next_thinker_decode_text_step(
            pending, incoming[step] if step < len(incoming) else None, meta, torch.device("cpu"), update
        )
        pending = update["embed"]["cached_decode"]
        meta.update(update.get("meta", {}))
        spoken.append(_rows(row)[0])
    eos = talker.ids["tts_eos_token_id"]
    assert spoken == [*reply[1:], eos, pad, pad]


def _talker_prefill(model, chunk0):
    prefill_len = 9
    _, embeds, update = model.talker_preprocess_prefill(
        torch.zeros(prefill_len, dtype=torch.long), torch.zeros(prefill_len, HIDDEN), to_dict(chunk0)
    )
    return embeds, update


def _talker_speak(model, update, incoming, steps):
    """Run Talker text steps; incoming[i] arrives at step i."""
    pending, meta, spoken = update["embed"].get("cached_decode"), {}, []
    for step in range(steps):
        update = {}
        row = model._next_thinker_decode_text_step(
            pending, incoming[step] if step < len(incoming) else None, meta, torch.device("cpu"), update
        )
        pending = update["embed"]["cached_decode"]
        meta.update(update.get("meta", {}))
        spoken.append(_rows(row)[0])
    return spoken


def test_talker_with_several_rows_per_chunk(talker, monkeypatch):
    output_ids, text = _words_family(monkeypatch)
    payloads = [p for p in _run_family(talker, "words", output_ids) if p is not None]
    reply = talker.tokenizer.encode(text, add_special_tokens=False)
    assert payloads[0].embed.decode.shape[0] >= 2
    assert any(p.embed is not None and p.embed.decode.shape[0] >= 2 for p in payloads[1:])
    model = _talker_model(talker.ids)
    embeds, update = _talker_prefill(model, payloads[0])
    assert _rows(embeds)[-1] == reply[0]
    incoming = [to_dict(p)["embed"]["decode"] if p.embed is not None else None for p in payloads[1:]]
    eos, pad = talker.ids["tts_eos_token_id"], talker.ids["tts_pad_token_id"]
    assert _talker_speak(model, update, incoming, len(reply) + 1) == [*reply[1:], eos, pad]


@pytest.mark.parametrize("cause", ["empty reply", "failure before chunk 0"])
def test_talker_prefills_a_header_only_chunk0_and_speaks_nothing(talker, monkeypatch, cause):
    ids, steps = _token_steps(talker.tokenizer, REPLY)
    manager = _Manager(talker.path, talker.path)
    process = ttt.qwen2_5_omni_thinker2talker_async_chunk
    if cause == "empty reply":
        chunk0 = process(manager, None, _request(ids[-1:]), is_finished=True)
    else:
        # The payload's speaker lookup fails on the first chunk.
        def broken(request):
            raise RuntimeError("boom")

        monkeypatch.setattr(ttt, "extract_speaker_from_request", broken)
        chunk0 = process(manager, None, _request(steps[2]))
        assert process(manager, None, _request(steps[-1]), is_finished=True) is None
    assert chunk0.ids.all == chunk0.ids.prompt
    model = _talker_model(talker.ids)
    embeds, update = _talker_prefill(model, chunk0)
    pad, bos, eos = (talker.ids[f"tts_{name}_token_id"] for name in ("pad", "bos", "eos"))
    assert _rows(embeds[:8]) == [*chunk0.ids.prompt, pad, pad, pad, pad, bos]
    # In place of q0 the Talker reads a zeros row, as for an empty Qwen3-Omni reply.
    assert torch.count_nonzero(embeds[8]) == 0
    assert _talker_speak(model, update, [], 2) == [eos, pad]


# ----- loading before the stage serves -----------------------------------------


@pytest.mark.parametrize("processor", PROCESSORS, ids=lambda f: f.__name__)
def test_each_processor_has_a_prepare_peer(processor):
    peer = getattr(ttt, f"{processor.__name__}_prepare")
    family = processor.__name__.removesuffix("_thinker2talker_async_chunk")
    assert peer.func is ttt.prepare_text_thinker_handoff
    assert peer.args == (family,)


class _Stage0(OmniConnectorModelRunnerMixin):
    pass


def _start_stage0(talker_model, stage0_model):
    """Stage 0's connector runtime init, which runs the processor's prepare peer."""
    extra = {"role": "sender"} if talker_model is None else {ttt.TALKER_MODEL_KEY: talker_model, "role": "sender"}
    model_config = SimpleNamespace(
        stage_id=0,
        stage_connector_config={"name": "SharedMemoryConnector", "extra": extra},
        async_chunk=True,
        worker_type="ar",
        custom_process_next_stage_input_func=f"{ttt.__name__}.qwen2_5_omni_thinker2talker_async_chunk",
        scheduling_metadata_adapter=None,
        model=stage0_model,
        tokenizer=stage0_model,
        tokenizer_revision=None,
    )
    host = _Stage0()
    host.model_config = model_config
    connector = SimpleNamespace(config=extra, close=lambda: None)
    with mock.patch.object(host, "_create_connector", return_value=connector):
        host.init_omni_connectors(model_config)
    return host


def test_valid_config_loads_at_stage_start_so_chunk0_always_reaches_the_talker(talker, monkeypatch):
    host = _start_stage0(talker.path, talker.path)
    try:
        assert ttt.load_talker_resources.cache_info().currsize == 1
        assert ttt.load_text_decoder.cache_info().currsize == 1

        # The checkpoint becomes unreadable after start: requests do not read it.
        def gone(*args, **kwargs):
            raise OSError("checkpoint gone")

        monkeypatch.setattr(ttt, "_load_embed_table", gone)
        monkeypatch.setattr(ttt, "_checkpoint_file", gone)
        monkeypatch.setattr(ttt.AutoTokenizer, "from_pretrained", gone)
        ids, steps = _token_steps(talker.tokenizer, REPLY)
        payloads = []
        for index, output_ids in enumerate(steps):
            payloads.append(
                ttt.qwen2_5_omni_thinker2talker_async_chunk(
                    host, None, _request(output_ids), is_finished=index == len(steps) - 1
                )
            )
        # The residual path (no chunk 0, only the finish marker) is not taken.
        first = next(p for p in payloads if p is not None)
        assert first.ids.all[3:] == ids[:1]
        assert _sent(payloads) == ids[:-1]
        assert payloads[-1].meta.finished.item() is True
    finally:
        host.shutdown_omni_connectors()


@pytest.mark.parametrize("talker_model", [None, "/nonexistent/talker"])
def test_bad_talker_model_fails_stage_start(talker, talker_model):
    with pytest.raises(RuntimeError, match="prepare hook of .*qwen2_5_omni_thinker2talker_async_chunk failed"):
        _start_stage0(talker_model, talker.path)


def test_prepare_loads_the_handoff(talker):
    model_config = SimpleNamespace(model=talker.path, tokenizer=talker.path, tokenizer_revision=None)
    ttt.prepare_text_thinker_handoff("qwen2_5_omni", model_config, {ttt.TALKER_MODEL_KEY: talker.path})
    assert ttt.load_talker_resources.cache_info().currsize == 1
    assert ttt.load_text_decoder.cache_info().currsize == 1


@pytest.mark.parametrize(
    ("family", "connector_config", "error"),
    [
        ("qwen2_5_omni", {"extra": {}}, ValueError),
        ("qwen2_5_omni", None, ValueError),
        ("qwen2_5_omni", {"extra": {ttt.TALKER_MODEL_KEY: "/nonexistent/talker"}}, OSError),
        ("nope", "talker", KeyError),
    ],
)
def test_prepare_raises_on_a_bad_config(talker, family, connector_config, error):
    if connector_config == "talker":
        connector_config = {ttt.TALKER_MODEL_KEY: talker.path}
    model_config = SimpleNamespace(model=talker.path, tokenizer=talker.path, tokenizer_revision=None)
    with pytest.raises(error):
        ttt.prepare_text_thinker_handoff(family, model_config, connector_config)


# ----- real tokenizers, when cached ---------------------------------------------


def _cached_dir(repo: str, filename: str) -> str:
    path = cached_file(
        repo,
        filename,
        local_files_only=True,
        _raise_exceptions_for_missing_entries=False,
        _raise_exceptions_for_connection_errors=False,
    )
    if path is None:
        pytest.skip(f"{repo} {filename} is not cached")
    return str(Path(path).parent)


def test_real_qwen3_omni_tokenizer_matches_its_config():
    directory = _cached_dir("Qwen/Qwen3-Omni-30B-A3B-Instruct", "config.json")
    _cached_dir("Qwen/Qwen3-Omni-30B-A3B-Instruct", "vocab.json")
    tokenizer = AutoTokenizer.from_pretrained(directory)
    spec = ttt.Qwen3TTSStreamingTokenizerSpec(tokenizer.backend_tokenizer)
    config = json.loads((Path(directory) / "config.json").read_text())
    assert spec.header_ids[:2] == [config["im_start_token_id"], config["assistant_token_id"]]
    stream = spec.create_stream()
    text = "Sure! I'd love to help, the 3 options are: A, B and C."
    streamed = [t for piece in (text[:7], text[7:20], text[20:]) for t in stream.feed(piece)] + stream.feed(
        "", final=True
    )
    assert streamed == tokenizer.encode(text, add_special_tokens=False)


def test_real_qwen2_5_omni_decoder():
    directory = _cached_dir("Qwen/Qwen2.5-Omni-3B", "tokenizer.json")
    decode, is_text_id = ttt.load_text_decoder("qwen2_5_omni", directory, None)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    ids = tokenizer.encode("<|im_start|>Hello there.<|im_end|>", add_special_tokens=False)
    text_ids = [i for i in ids if is_text_id(i)]
    assert decode(text_ids) == "Hello there."
    assert not is_text_id(tokenizer.convert_tokens_to_ids("<|endoftext|>"))


def test_real_voxtral_decoder():
    directory = _cached_dir("mistralai/Voxtral-Mini-3B-2507", "tekken.json")
    decode, is_text_id = ttt.load_text_decoder("voxtral", directory, None)
    tekken = ttt.MistralTokenizer.from_file(str(Path(directory) / "tekken.json")).instruct_tokenizer.tokenizer
    ids = [tekken.bos_id, *tekken.encode("Hello there.", bos=False, eos=False), tekken.eos_id]
    text_ids = [i for i in ids if is_text_id(i)]
    assert text_ids == ids[1:-1]
    assert decode(text_ids) == "Hello there."


def test_real_gemma4_decoder_cuts_thought_channel():
    directory = _cached_dir("google/gemma-4-E4B-it", "tokenizer.json")
    decode, is_text_id = ttt.load_text_decoder("gemma4", directory, None)
    tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
    thought = tokenizer.encode("<|channel>thought hidden<channel|>", add_special_tokens=False).ids
    answer = tokenizer.encode("Hello there .", add_special_tokens=False).ids
    text_ids = [i for i in (*thought, *answer) if is_text_id(i)]
    assert decode(text_ids) == "Hello there ."
    assert decode([i for i in thought[:3] if is_text_id(i)]) == ""


def test_real_qwen3_5_decoder_and_stop_ids():
    """The bundled deploy yaml's stage-0 stop ids are the tokenizer's <|im_end|>
    and <|endoftext|>, and neither is text."""
    directory = _cached_dir("Qwen/Qwen3.5-9B", "tokenizer.json")
    decode, is_text_id = ttt.load_text_decoder("qwen3_5", directory, None)
    tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
    stop_ids = [tokenizer.token_to_id("<|im_end|>"), tokenizer.token_to_id("<|endoftext|>")]
    assert stop_ids == QWEN3_5_STOP_TOKEN_IDS
    assert not any(is_text_id(i) for i in stop_ids)
    thought = tokenizer.encode("<think>hidden</think>", add_special_tokens=False).ids
    answer = tokenizer.encode("Hello there.", add_special_tokens=False).ids
    assert decode([i for i in (*thought, *answer, stop_ids[0]) if is_text_id(i)]) == "Hello there."
    assert decode([i for i in thought[:2] if is_text_id(i)]) == ""


# ----- Qwen3.5 -> Qwen3-TTS talker ----------------------------------------------

ENGLISH_ID = 2050


@pytest.fixture(scope="module")
def qwen3_tts(tmp_path_factory):
    """A Qwen3-TTS-shaped checkpoint: the Qwen BPE and a talker_config with one
    language. The handoff reads only the tokenizer and the config."""
    directory = tmp_path_factory.mktemp("qwen3_tts")
    tokenizer = _qwen_like_tokenizer()
    tokenizer.save_pretrained(directory)
    config = {
        "model_type": "qwen3_tts",
        "talker_config": {
            "codec_language_id": {"english": ENGLISH_ID},
            "spk_id": {"ryan": 3060, "hope": 3000},
            "spk_is_dialect": {"ryan": False, "hope": False},
        },
    }
    (directory / "config.json").write_text(json.dumps(config))
    return SimpleNamespace(path=str(directory), tokenizer=tokenizer)


@pytest.fixture(autouse=True)
def _clear_qwen3_tts_caches():
    yield
    ttt.load_qwen3_tts_resources.cache_clear()
    ttt._qwen3_tts_prompt_sizer.cache_clear()


def _tts_request(output_ids, *, speaker="hope", language="english", instruct=None, request_id="r"):
    request = _request(output_ids, request_id)
    entries = {"speaker": SimpleNamespace(list_data=[speaker]), "language": SimpleNamespace(list_data=[language])}
    if instruct is not None:
        entries["instruct"] = SimpleNamespace(list_data=[instruct])
    request.additional_information = SimpleNamespace(entries=entries)
    return request


def _tts_payloads(qwen3_tts, qwen3_5, output_ids, *, request=_tts_request):
    manager = _Manager(qwen3_tts.path, qwen3_5.path)
    return [
        ttt.qwen3_5_thinker2qwen3_tts_async_chunk(
            manager, None, request(output_ids[:end]), is_finished=end == len(output_ids)
        )
        for end in range(1, len(output_ids) + 1)
    ]


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def test_qwen3_tts_processor_flags():
    processor = ttt.qwen3_5_thinker2qwen3_tts_async_chunk
    assert processor._requires_full_token_history is True
    assert processor.requires_token_updates is True
    assert processor.supports_speak_text is True
    assert processor.takes_talker_history_scope is False
    assert processor.talker_prompt_len is ttt.qwen3_tts_talker_prompt_len
    assert callable(ttt.qwen3_5_thinker2qwen3_tts_async_chunk_prepare)


def test_qwen3_tts_prepare_loads_the_tokenizer_and_refuses_a_missing_talker_model(qwen3_tts, qwen3_5):
    model_config = SimpleNamespace(model=qwen3_5.path, tokenizer=qwen3_5.path, tokenizer_revision=None)
    ttt.qwen3_5_thinker2qwen3_tts_async_chunk_prepare(
        model_config=model_config, connector_config={"extra": {ttt.TALKER_MODEL_KEY: qwen3_tts.path}}
    )
    assert ttt.load_qwen3_tts_resources.cache_info().currsize == 1
    with pytest.raises(ValueError, match="talker_model"):
        ttt.qwen3_5_thinker2qwen3_tts_async_chunk_prepare(model_config=model_config, connector_config={"extra": {}})


def test_qwen3_tts_chunk0_waits_for_two_ids_and_carries_the_request(qwen3_tts, qwen3_5):
    ids = [*_encode(qwen3_5.tokenizer, REPLY), qwen3_5.ids["<|im_end|>"]]
    payloads = _tts_payloads(qwen3_tts, qwen3_5, ids, request=partial_request(instruct="Speak warmly."))
    sent = [p for p in payloads if p is not None]
    first = sent[0]
    assert len(first.input_stream["token_ids"]) >= 2
    assert first.task_type == ["CustomVoice"]
    assert first.speaker == "hope"
    assert first.language == ["english"]
    assert first.instruct == ["Speak warmly."]
    assert first.meta.talker_no_speech is None
    assert first.embed is None and first.ids is None
    # Later chunks carry only the snapshot and the finish flag.
    assert all(p.task_type is None and p.speaker is None and p.instruct is None for p in sent[1:])


def partial_request(**kwargs):
    return lambda output_ids: _tts_request(output_ids, **kwargs)


def test_qwen3_tts_chunks_carry_a_growing_snapshot_that_ends_final(qwen3_tts, qwen3_5):
    ids = [*_encode(qwen3_5.tokenizer, REPLY), qwen3_5.ids["<|im_end|>"]]
    payloads = _tts_payloads(qwen3_tts, qwen3_5, ids)
    sent = [p for p in payloads if p is not None]
    snapshots = [p.input_stream["token_ids"] for p in sent]
    for earlier, later in zip(snapshots, snapshots[1:]):
        assert later[: len(earlier)] == earlier
    assert snapshots[-1] == _encode(qwen3_tts.tokenizer, REPLY)
    assert [p.input_stream["final"] for p in sent] == [False] * (len(sent) - 1) + [True]
    assert sent[-1].meta.finished.item() is True
    # A step that adds no Qwen3-TTS id sends nothing before the reply ends.
    assert len(sent) <= len(snapshots[-1])


def test_qwen3_tts_reasoning_and_tool_calls_never_reach_the_talker(qwen3_tts, qwen3_5):
    thought = [qwen3_5.ids["<think>"], *_encode(qwen3_5.tokenizer, "show the card"), qwen3_5.ids["</think>"]]
    ids = [*thought, *_encode(qwen3_5.tokenizer, "\n\n" + REPLY), *_call_ids(qwen3_5), qwen3_5.ids["<|im_end|>"]]
    sent = [p for p in _tts_payloads(qwen3_tts, qwen3_5, ids) if p is not None]
    assert sent[-1].input_stream["token_ids"] == _encode(qwen3_tts.tokenizer, REPLY)


def test_qwen3_tts_call_only_reply_is_no_speech(qwen3_tts, qwen3_5):
    ids = [*_call_ids(qwen3_5), qwen3_5.ids["<|im_end|>"]]
    sent = [p for p in _tts_payloads(qwen3_tts, qwen3_5, ids) if p is not None]
    first = sent[0]
    assert first.meta.talker_no_speech is True
    # The talker prefill needs a text body; nothing more follows it.
    assert first.input_stream == {"token_ids": _encode(qwen3_tts.tokenizer, "."), "final": True}
    assert sent[-1].meta.finished.item() is True


def test_qwen3_tts_speak_text_goes_out_in_chunk0(qwen3_tts, qwen3_5):
    def request(output_ids):
        req = _tts_request(output_ids)
        req.additional_information.entries["speak_text"] = SimpleNamespace(list_data=[REPLY])
        return req

    payloads = _tts_payloads(qwen3_tts, qwen3_5, [5, 6], request=request)
    assert payloads[0].input_stream["token_ids"] == _encode(qwen3_tts.tokenizer, REPLY)
    assert payloads[0].speaker == "hope"


def test_qwen3_tts_failure_before_chunk0_is_no_speech(qwen3_tts, qwen3_5, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ttt, "_new_bridge", broken)
    (payload,) = [p for p in _tts_payloads(qwen3_tts, qwen3_5, [5]) if p is not None]
    assert payload.meta.talker_no_speech is True
    assert payload.input_stream["final"] is True


def test_qwen3_tts_payload_survives_the_data_plane_round_trip(qwen3_tts, qwen3_5):
    from vllm_omni.data_entry_keys import flatten_payload, unflatten_payload

    ids = [*_encode(qwen3_5.tokenizer, REPLY), qwen3_5.ids["<|im_end|>"]]
    first = next(p for p in _tts_payloads(qwen3_tts, qwen3_5, ids) if p is not None)
    restored = unflatten_payload(flatten_payload(to_dict(first)))
    assert restored["input_stream"] == first.input_stream
    assert restored["task_type"] == ["CustomVoice"]


@pytest.mark.parametrize(
    "language, instruct, extra",
    [("english", None, 0), ("auto", None, -1), ("english", "Speak warmly.", None)],
    ids=["language", "auto", "instruct"],
)
def test_qwen3_tts_talker_prompt_len(qwen3_tts, language, instruct, extra):
    info = {"speaker": ["hope"], "language": [language], "task_type": ["CustomVoice"]}
    if instruct is not None:
        info["instruct"] = [instruct]
    size = ttt.qwen3_tts_talker_prompt_len(info, 10, qwen3_tts.path)
    if extra is None:
        rows = len(_encode(qwen3_tts.tokenizer, f"<|im_start|>user\n{instruct}<|im_end|>\n"))
        assert size == 10 + rows
    else:
        # 3 role rows, the codec prefix (one more row with a language), the first text row.
        assert size == 10 + extra
    assert ttt.qwen3_tts_talker_prompt_len(None, 10, qwen3_tts.path) == 10
    assert ttt.qwen3_tts_talker_prompt_len(info, 10, None) == 10


def test_qwen3_tts_snapshots_replace_on_the_data_plane(qwen3_tts, qwen3_5):
    """The sender accumulates a request's chunks; list fields append unless a
    payload names them in meta.override_keys. Snapshots must replace."""
    ids = [*_encode(qwen3_5.tokenizer, REPLY), qwen3_5.ids["<|im_end|>"]]
    sent = [p for p in _tts_payloads(qwen3_tts, qwen3_5, ids) if p is not None]
    plane = object.__new__(OmniRunnerDataPlane)
    plane._send_side_request_payload = {}
    merged = None
    for payload in sent:
        merged = plane._accumulate_payload("r", to_dict(payload))
    assert merged["input_stream"]["token_ids"] == _encode(qwen3_tts.tokenizer, REPLY)
    assert merged["input_stream"]["final"] is True


def test_qwen3_tts_failure_after_chunk0_still_closes_the_input(qwen3_tts, qwen3_5, monkeypatch):
    """The talker appends its text EOS only on a final snapshot: a bridge that
    fails mid-reply must still end the input when the reply ends."""
    ids = [*_encode(qwen3_5.tokenizer, REPLY), qwen3_5.ids["<|im_end|>"]]
    manager = _Manager(qwen3_tts.path, qwen3_5.path)
    process = ttt.qwen3_5_thinker2qwen3_tts_async_chunk
    sent = []
    for end in range(1, len(ids) + 1):
        payload = process(manager, None, _tts_request(ids[:end]), is_finished=end == len(ids))
        if payload is not None:
            sent.append(payload)
            if len(sent) == 2:
                state = manager.request_payload["r"][ttt._STATE_KEY]

                def broken(*args, **kwargs):
                    raise RuntimeError("boom")

                monkeypatch.setattr(state.bridge, "step", broken)
    last = sent[-1]
    assert last.input_stream["final"] is True
    assert last.input_stream["token_ids"] == sent[1].input_stream["token_ids"]
    assert last.meta.finished.item() is True
    assert all(p.input_stream["final"] is False for p in sent[:-1])
