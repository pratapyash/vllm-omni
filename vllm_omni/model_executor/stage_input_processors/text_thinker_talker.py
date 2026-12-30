# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Text Thinker -> Qwen3-Omni Talker async-chunk handoff.

Stage 0 of the text_thinker_talker pipelines is a Thinker from another model
family that answers in text. For the final assistant turn the Qwen3-Omni
Talker reads only Thinker word embeddings, text_projection(embed_tokens(id))
per token (_get_talker_assistant_parts in qwen3_omni.py), plus the tts
bos/eos/pad rows of the same table. A prompt with no user turn therefore
needs no Qwen3-Omni Thinker forward: this module re-tokenizes the stage-0
reply with the Qwen BPE and sends rows of the Qwen3-Omni Thinker's
word-embedding table.

Chunk 0 follows the layout thinker2talker_async_chunk sends under Model
Runner V2:

  ids.prompt      <|im_start|> assistant newline, the reply's header
  ids.all         ids.prompt + [q0], or ids.prompt alone for an empty reply
  embed.prefill   E[ids.all]; the Talker builds its 9-row prompt from it
                  (3 header rows, 4 tts_pad, tts_bos, q0 or, with no q0, a
                  zeros row as for an empty Qwen3-Omni reply)
  embed.decode    E[q1 .. q(n-1)], every Qwen id known after q0
  embed.tts_*     E[tts_bos / tts_eos / tts_pad], shaped [1, 1, H]
  meta.prefill_holds_accept_hidden is set: no row is a hidden state

Later chunks carry embed.decode = E[new Qwen ids]. The Talker queues decode
rows and takes one per step (_next_thinker_decode_text_step), so q0, which
the prefill already consumed, must not be queued again. A stage-0 token can
map to zero, one or several Qwen ids, so chunk 0 waits for two Qwen ids (or
the end of the reply) to start the queue ahead of the Talker.

Re-tokenizing: the stage-0 text is released incrementally, held back on an
incomplete UTF-8 character, into Qwen3TTSStreamingTokenizer. Ids it returns
never change, and at the end they equal tokenizing the whole reply at once.
The spoken text is the request's output text: control ids are dropped, and
a request-level stop string ends it (and is spoken only with
include_stop_str_in_output). While stop strings are set, the last
len(longest stop string) - 1 characters wait until they cannot start one.
If detokenizing more ids rewrites text already released, the released text
stays as sent and the reply continues from the length of the new text.

Given text (speak_text.py): a request can carry the text to speak. All of its
Qwen ids are then known at once and go out in chunk 0, whatever stage 0 writes.

Checkpoints: the stage-0 tokenizer is the stage's own. The Talker checkpoint
(its tokenizer, config.json and the Thinker embedding table) is the
talker_model entry of the connector extra; stages 1 and 2 must load the same
checkpoint. Both load when stage 0 starts, through each processor's _prepare
peer (prepare_text_thinker_handoff, called by the connector runtime before
the stage serves), and stay cached: a missing or unreadable talker_model or
stage-0 tokenizer fails stage start, and no request loads them.

The processor never raises: on the MRv2 native data plane an exception
poisons the stage's output worker for every request. A failure is logged
once and affects only its request:

  before chunk 0  the Talker gets an empty reply (header only) so its
                  prefill still has a prompt; it speaks nothing
  after chunk 0   no more text is sent; speech ends with the text sent so far
  Talker checkpoint unreadable
                  only when the processor runs without its _prepare peer,
                  which loads and caches the checkpoint at stage start.
                  Retried once when the reply ends; if it still fails, no
                  chunk 0 can be built and the Talker gets only the finish
                  marker, which its prefill cannot serve.

Neither the payload nor its meta carries an error to the request's output,
so the client sees the full text with short or no audio; the stage log has
the cause.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial
from typing import Any

import torch
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from transformers.utils import cached_file
from vllm.logger import init_logger

from vllm_omni.data_entry_keys import EmbeddingsStruct, IdsStruct, MetaStruct, OmniPayloadStruct
from vllm_omni.model_executor.models.qwen3_tts.streaming_tokenizer import Qwen3TTSStreamingTokenizerSpec
from vllm_omni.model_executor.stage_input_processors.speak_text import read_speak_text
from vllm_omni.model_executor.stage_input_processors.tts_utils import (
    extract_language_from_request,
    extract_speaker_from_request,
)

logger = init_logger(__name__)

# Connector extra entry naming the Talker checkpoint (local path or HF repo id).
TALKER_MODEL_KEY = "talker_model"
# The Qwen3-Omni Thinker's word-embedding table inside the Talker checkpoint.
EMBED_KEY = "thinker.model.embed_tokens.weight"
_REPLACEMENT_CHAR = "\ufffd"
_STATE_KEY = "text_thinker_talker"
_FAILED = object()
_DEFERRED = object()

TextDecoder = tuple[Callable[[list[int]], str], Callable[[int], bool]]


class TextBridge:
    """One request's stage-0 ids -> Qwen ids.

    decode(ids) -> str          stage-0 detokenizer over text ids
    is_text_id(id) -> bool      False for stage-0 control and special ids
    qwen_stream                 incremental Qwen BPE encoder,
                                feed(text, final=bool) -> list[int]
    stop, include_stop          the request's stop strings and
                                include_stop_str_in_output
    """

    def __init__(
        self,
        decode: Callable[[list[int]], str],
        is_text_id: Callable[[int], bool],
        qwen_stream: Any,
        stop: Sequence[str] = (),
        include_stop: bool = False,
        prefix: Sequence[int] = (),
    ) -> None:
        self.decode = decode
        # Stage-0 ids the reply continues from: the open thought marker when
        # the prompt ends inside a think span.
        self.prefix = [int(t) for t in prefix]
        self.is_text_id = is_text_id
        self.qwen = qwen_stream
        self.stop = tuple(s for s in stop if s)
        self.include_stop = include_stop
        self.released = ""
        self.qwen_ids: list[int] = []
        self.closed = False
        self.non_prefix = 0

    def _spoken(self, text: str, is_finished: bool) -> tuple[str, bool]:
        """The text that can be released now, and whether the reply ended.

        A trailing incomplete character is never released, also at the end:
        a reply cut by max_tokens can stop inside one.
        """
        text = text.rstrip(_REPLACEMENT_CHAR)
        hits = [(index, stop) for stop in self.stop if (index := text.find(stop)) >= 0]
        if hits:
            index, stop = min(hits)
            return text[: index + len(stop)] if self.include_stop else text[:index], True
        if self.stop and not self.include_stop and not is_finished:
            hold = max(len(stop) for stop in self.stop) - 1
            text = text[: max(0, len(text) - hold)]
        return text, is_finished

    def step(self, stage0_output_ids: Sequence[int], is_finished: bool) -> list[int]:
        """Feed the request's full output ids so far; return the new Qwen ids."""
        if self.closed:
            return []
        text = self.decode([*self.prefix, *(int(t) for t in stage0_output_ids if self.is_text_id(int(t)))])
        spoken, ended = self._spoken(text, is_finished)
        if not spoken.startswith(self.released):
            # Detokenizing a longer id list rewrote text already released.
            # Released ids never change, so the rewritten part stays as sent
            # and the reply continues from the length of the new text, which
            # is the reference for later steps even when it is shorter.
            self.non_prefix += 1
        delta = spoken[len(self.released) :]
        self.released = spoken
        new = [int(t) for t in self.qwen.feed(delta, final=ended)]
        if ended:
            self.closed = True
        self.qwen_ids.extend(new)
        return new


class GivenText:
    """In place of TextBridge for a speak_text request: every Qwen id is known
    from the start, and stage 0's output and stop strings add or cut nothing."""

    non_prefix = 0

    def __init__(self, qwen_ids: list[int]) -> None:
        self.qwen_ids = qwen_ids

    def step(self, stage0_output_ids: Sequence[int], is_finished: bool) -> list[int]:
        return []


@dataclass
class TalkerChunk:
    """Fields of one Talker payload. Chunk 0 sets every field."""

    decode: torch.Tensor | None
    prefill: torch.Tensor | None = None
    ids_all: list[int] | None = None
    ids_prompt: list[int] | None = None
    tts_bos: torch.Tensor | None = None
    tts_eos: torch.Tensor | None = None
    tts_pad: torch.Tensor | None = None
    # Chunk 0 of a reply with no text: the Talker speaks nothing.
    no_speech: bool = False


class Layout:
    """Lays one request's Qwen ids out as Talker chunks.

    embed(ids) -> Tensor[len(ids), H] is the embedding lookup. A reply with
    no text at all (a Thinker that emits only its stop token) sends the
    header alone; the Talker puts a zeros row in place of q0, as it does for
    an empty Qwen3-Omni reply (_get_talker_assistant_parts).
    """

    def __init__(
        self,
        embed: Callable[[Sequence[int]], torch.Tensor],
        prompt_ids: Sequence[int],
        tts_ids: tuple[int, int, int],
    ) -> None:
        self.embed = embed
        self.prompt_ids = list(prompt_ids)
        self.tts_ids = tts_ids
        self.sent = 0
        self.started = False

    def first_chunk(self, qwen_ids: Sequence[int]) -> TalkerChunk:
        """Chunk 0 for the Qwen ids known so far; it does not advance the layout."""
        ids_all = self.prompt_ids + list(qwen_ids[:1])
        # [1, 1, H], the Thinker's own shape: _get_tts_embed reads a 2-D
        # tensor as a stack of rows.
        tts_bos, tts_eos, tts_pad = (self.embed([t]).unsqueeze(0) for t in self.tts_ids)
        rest = list(qwen_ids[1:])
        return TalkerChunk(
            decode=self.embed(rest) if rest else None,
            prefill=self.embed(ids_all),
            ids_all=ids_all,
            ids_prompt=list(self.prompt_ids),
            tts_bos=tts_bos,
            tts_eos=tts_eos,
            tts_pad=tts_pad,
            no_speech=not qwen_ids,
        )

    def chunk(self, qwen_ids: Sequence[int], is_finished: bool) -> TalkerChunk | None:
        """The next chunk, or None when there is nothing to send yet."""
        if not self.started:
            if len(qwen_ids) < 2 and not is_finished:
                return None
            chunk = self.first_chunk(qwen_ids)
            self.started = True
        else:
            new = list(qwen_ids[self.sent :])
            if not new and not is_finished:
                return None
            chunk = TalkerChunk(decode=self.embed(new) if new else None)
        self.sent = len(qwen_ids)
        return chunk


def _checkpoint_file(model: str, filename: str, revision: str | None = None) -> str:
    """A checkpoint file from a local directory or the Hugging Face cache."""
    path = cached_file(model, filename, revision=revision)
    if path is None:
        raise FileNotFoundError(f"{model} has no {filename}")
    return path


# ----- stage-0 text decoders, one per Thinker family --------------------------


def _qwen2_5_omni_text_decoder(model: str, revision: str | None) -> TextDecoder:
    """Qwen2.5-Omni: the checkpoint's Qwen BPE.

    Text ids below <|endoftext|> are the Qwen3-Omni Talker's text ids too;
    every id from there up (ChatML, audio and vision placeholders) is control.
    """
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    first_control_id = int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=True)

    def is_text_id(token_id: int) -> bool:
        return 0 <= token_id < first_control_id

    return decode, is_text_id


def _voxtral_text_decoder(model: str, revision: str | None) -> TextDecoder:
    """Voxtral: the tekken tokenizer; ids below num_special_tokens are control."""
    tekken = MistralTokenizer.from_file(_checkpoint_file(model, "tekken.json", revision)).instruct_tokenizer.tokenizer
    num_special_tokens = int(tekken.num_special_tokens)

    def decode(ids: list[int]) -> str:
        return tekken.decode(ids, special_token_policy=SpecialTokenPolicy.IGNORE)

    def is_text_id(token_id: int) -> bool:
        return token_id >= num_special_tokens

    return decode, is_text_id


GEMMA4_CHANNEL_OPEN = "<|channel>"
GEMMA4_CHANNEL_CLOSE = "<channel|>"


def without_channel_spans(ids: Sequence[int], open_id: int | None, close_id: int | None) -> list[int]:
    """ids without any thought-channel span.

    An open channel with no close yet hides everything after it: nothing is
    spoken until the answer starts.
    """
    ids = list(ids)
    if open_id is None or open_id not in ids:
        return ids
    visible: list[int] = []
    index = 0
    while index < len(ids):
        if ids[index] == open_id:
            if close_id is None or close_id not in ids[index + 1 :]:
                break
            index = ids.index(close_id, index + 1) + 1
            continue
        visible.append(ids[index])
        index += 1
    return visible


def prompt_opens_thought(prompt_ids: Sequence[int], open_id: int | None, close_id: int | None) -> bool:
    """Whether a prompt ends inside a thought span, so the reply starts in one.

    Qwen3.5's chat template with thinking on ends the generation prompt with
    an open <think>: the reply holds the reasoning and only the closing
    marker. With thinking off the prompt closes the span itself. Spans of
    earlier turns are closed, so the last marker decides.
    """
    if open_id is None:
        return False
    last_open = last_close = -1
    for index, token_id in enumerate(prompt_ids):
        if token_id == open_id:
            last_open = index
        elif token_id == close_id:
            last_close = index
    return last_open > last_close


def _gemma4_text_decoder(model: str, revision: str | None) -> TextDecoder:
    """Gemma 4: the raw tokenizers decoder, thought channels cut.

    transformers' decode runs a clean-up pass that rewrites released text
    (" ." to "."), which breaks the prefix property TextBridge relies on.
    The channel markers pass is_text_id so decode can cut the span.
    """
    tokenizer = Tokenizer.from_file(_checkpoint_file(model, "tokenizer.json", revision))
    special = {token_id for token_id, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    open_id = tokenizer.token_to_id(GEMMA4_CHANNEL_OPEN)
    close_id = tokenizer.token_to_id(GEMMA4_CHANNEL_CLOSE)
    markers = {token_id for token_id in (open_id, close_id) if token_id is not None}

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(without_channel_spans(ids, open_id, close_id), skip_special_tokens=True)

    def is_text_id(token_id: int) -> bool:
        return token_id not in special or token_id in markers

    return decode, is_text_id


QWEN3_5_THINK_OPEN = "<think>"
QWEN3_5_THINK_CLOSE = "</think>"
QWEN3_5_TOOL_CALL_OPEN = "<tool_call>"
QWEN3_5_TOOL_CALL_CLOSE = "</tool_call>"


def _qwen3_5_text_decoder(model: str, revision: str | None) -> TextDecoder:
    """Qwen3.5: the raw tokenizers decoder, any think span and tool call cut.

    Every id from <|endoftext|> up is control (ChatML, tool and vision
    markers). <think>, </think>, <tool_call> and </tool_call> are added
    tokens that are not special, so they pass is_text_id for decode to cut
    their spans. A prompt rendered with thinking off closes the think span
    itself and the reply holds none; with thinking on the prompt opens it and
    the reply holds the reasoning and the closing marker only
    (prompt_opens_thought). A tool call is never spoken: an open call hides
    everything after it, and a reply that is only a call has nothing to say.
    Stage 0's own text output keeps the call; only the Talker loses it.
    """
    tokenizer = Tokenizer.from_file(_checkpoint_file(model, "tokenizer.json", revision))
    first_control_id = tokenizer.token_to_id("<|endoftext|>")
    if first_control_id is None:
        raise ValueError(f"{model}: tokenizer has no <|endoftext|>")
    open_id = tokenizer.token_to_id(QWEN3_5_THINK_OPEN)
    close_id = tokenizer.token_to_id(QWEN3_5_THINK_CLOSE)
    call_open_id = tokenizer.token_to_id(QWEN3_5_TOOL_CALL_OPEN)
    call_close_id = tokenizer.token_to_id(QWEN3_5_TOOL_CALL_CLOSE)
    markers = {token_id for token_id in (open_id, close_id, call_open_id, call_close_id) if token_id is not None}

    def decode(ids: list[int]) -> str:
        visible = without_channel_spans(ids, open_id, close_id)
        visible = without_channel_spans(visible, call_open_id, call_close_id)
        text = tokenizer.decode([i for i in visible if i not in markers], skip_special_tokens=True)
        # The answer after a think span starts with the template's blank line,
        # and a call-only reply may hold only blank lines: neither is speech.
        return text.lstrip()

    def is_text_id(token_id: int) -> bool:
        return 0 <= token_id < first_control_id or token_id in markers

    # Read by _new_bridge: a prompt that ends inside a think span (thinking on)
    # starts the reply inside it. Only the think markers: tool calls and
    # results of earlier turns do not open a span.
    decode.thought_marker_ids = (open_id, close_id)  # type: ignore[attr-defined]
    return decode, is_text_id


TEXT_DECODERS: dict[str, Callable[[str, str | None], TextDecoder]] = {
    "gemma4": _gemma4_text_decoder,
    "qwen3_5": _qwen3_5_text_decoder,
    "qwen2_5_omni": _qwen2_5_omni_text_decoder,
    "voxtral": _voxtral_text_decoder,
}


@cache
def load_text_decoder(family: str, model: str, revision: str | None) -> TextDecoder:
    return TEXT_DECODERS[family](model, revision)


# ----- Talker checkpoint resources --------------------------------------------


@dataclass(frozen=True)
class TalkerResources:
    spec: Qwen3TTSStreamingTokenizerSpec
    prompt_ids: tuple[int, ...]
    tts_ids: tuple[int, int, int]
    embed_table: torch.Tensor

    def embed(self, ids: Sequence[int]) -> torch.Tensor:
        return self.embed_table.index_select(0, torch.as_tensor(list(ids), dtype=torch.long))


def _load_embed_table(model: str, revision: str | None = None) -> torch.Tensor:
    index_path = cached_file(
        model,
        "model.safetensors.index.json",
        revision=revision,
        _raise_exceptions_for_missing_entries=False,
    )
    if index_path is None:
        shard = "model.safetensors"
    else:
        with open(index_path) as f:
            shard = json.load(f)["weight_map"][EMBED_KEY]
    with safe_open(_checkpoint_file(model, shard, revision), framework="pt") as f:
        return f.get_tensor(EMBED_KEY).contiguous()


@cache
def load_talker_resources(model: str, revision: str | None = None) -> TalkerResources:
    """Tokenizer rules, ChatML and tts ids, and the Thinker embedding table.

    Refuses a checkpoint whose ChatML ids differ from the ones its config
    names: the Talker walks the prompt by the config's ids.
    """
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    spec = Qwen3TTSStreamingTokenizerSpec(tokenizer.backend_tokenizer)
    with open(_checkpoint_file(model, "config.json", revision)) as f:
        config = json.load(f)
    prompt_ids = tuple(int(t) for t in spec.header_ids)
    for key, value in (("im_start_token_id", prompt_ids[0]), ("assistant_token_id", prompt_ids[1])):
        if config.get(key, value) != value:
            raise ValueError(f"Talker config {key}={config[key]} but its tokenizer gives {value}")
    embed_table = _load_embed_table(model, revision)
    logger.info(
        "Loaded the Thinker embedding table %s (%s) from %s", tuple(embed_table.shape), embed_table.dtype, model
    )
    return TalkerResources(
        spec=spec,
        prompt_ids=prompt_ids,
        tts_ids=(
            int(config["tts_bos_token_id"]),
            int(config["tts_eos_token_id"]),
            int(config["tts_pad_token_id"]),
        ),
        embed_table=embed_table,
    )


# ----- Qwen3-TTS talker -------------------------------------------------------
#
# The Qwen3-TTS talker embeds text itself (its text_embedding and
# text_projection), so the handoff sends Qwen3-TTS text ids, not embedding
# rows. Each payload carries the reply's ids so far as input_stream
# {"token_ids": [...], "final": bool}; the talker projects the ids it has not
# read yet at every step and appends the text EOS once final (the talker side
# of vllm-project/vllm-omni#9799). Chunk 0 also carries speaker, language,
# instruct and task_type CustomVoice. The chunk adapter parks the talker until
# the next chunk, each chunk adds at least one id and chunk 0 waits for two,
# so the talker never runs out of text before the reply ends.


@dataclass(frozen=True)
class Qwen3TTSResources:
    spec: Qwen3TTSStreamingTokenizerSpec
    # The text body of a prefill with nothing to speak: the talker prefill
    # needs one, and its sampler ends the request with the codec EOS before
    # any frame (meta.talker_no_speech).
    placeholder_ids: tuple[int, ...]


@cache
def load_qwen3_tts_resources(model: str, revision: str | None = None) -> Qwen3TTSResources:
    """The Qwen3-TTS checkpoint's tokenizer rules."""
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    spec = Qwen3TTSStreamingTokenizerSpec(tokenizer.backend_tokenizer)
    placeholder = tuple(spec.create_stream()._encode_text(".", final=True))
    return Qwen3TTSResources(spec=spec, placeholder_ids=placeholder)


@dataclass
class Qwen3TTSChunk:
    """One Qwen3-TTS talker payload: the reply's ids so far."""

    token_ids: list[int]
    first: bool
    no_speech: bool = False


class Qwen3TTSLayout:
    """Lays one request's Qwen ids out as Qwen3-TTS talker chunks."""

    def __init__(self, placeholder_ids: Sequence[int]) -> None:
        self.placeholder_ids = list(placeholder_ids)
        self.sent = 0
        self.started = False
        # The ids last sent, and whether a payload has said final: the talker
        # appends its text EOS only on a final snapshot.
        self.last_ids: list[int] = []
        self.closed = False

    def first_chunk(self, qwen_ids: Sequence[int]) -> Qwen3TTSChunk:
        """Chunk 0 for the ids known so far; it does not advance the layout."""
        ids = list(qwen_ids)
        return Qwen3TTSChunk(token_ids=ids or list(self.placeholder_ids), first=True, no_speech=not ids)

    def chunk(self, qwen_ids: Sequence[int], is_finished: bool) -> Qwen3TTSChunk | None:
        """The next chunk, or None when there is nothing to send yet."""
        if not self.started:
            if len(qwen_ids) < 2 and not is_finished:
                return None
            chunk = self.first_chunk(qwen_ids)
            self.started = True
        else:
            if len(qwen_ids) == self.sent and not is_finished:
                return None
            chunk = Qwen3TTSChunk(token_ids=list(qwen_ids), first=False)
        self.sent = len(qwen_ids)
        self.last_ids = list(chunk.token_ids)
        self.closed = is_finished or chunk.no_speech
        return chunk

    def close(self) -> Qwen3TTSChunk:
        """A final snapshot of the ids already sent, for a reply whose text can
        no longer be bridged: the talker ends on the text it has."""
        self.closed = True
        return Qwen3TTSChunk(token_ids=list(self.last_ids), first=False)


def _request_list_entry(request: Any, key: str) -> list[Any] | None:
    """A list-valued additional_information entry of an engine request."""
    entries = getattr(getattr(request, "additional_information", None), "entries", None)
    entry = entries.get(key) if isinstance(entries, dict) else None
    data = getattr(entry, "list_data", None)
    return data if isinstance(data, list) and data else None


# Each payload carries the whole reply so far: the data plane must replace the
# ids it holds, not append them (lists are appended by default).
_SNAPSHOT_KEYS = [("input_stream", "token_ids")]


def _qwen3_tts_payload(
    chunk: Qwen3TTSChunk,
    is_finished: bool,
    speaker: Any = None,
    language: Any = None,
    instruct: Any = None,
) -> OmniPayloadStruct:
    finished = torch.tensor(is_finished, dtype=torch.bool)
    # Nothing more is spoken after a no-speech chunk 0.
    stream = {"token_ids": list(chunk.token_ids), "final": bool(is_finished or chunk.no_speech)}
    if not chunk.first:
        return OmniPayloadStruct(
            input_stream=stream, meta=MetaStruct(finished=finished, override_keys=list(_SNAPSHOT_KEYS))
        )
    meta = MetaStruct(
        finished=finished,
        talker_no_speech=True if chunk.no_speech else None,
        override_keys=list(_SNAPSHOT_KEYS),
    )
    return OmniPayloadStruct(
        input_stream=stream,
        task_type=["CustomVoice"],
        instruct=instruct,
        meta=meta,
        speaker=speaker,
        language=language,
    )


# ----- the processor ----------------------------------------------------------


@dataclass
class _HandoffState:
    layout: Layout | Qwen3TTSLayout
    # None once the request's text can no longer be bridged.
    bridge: TextBridge | GivenText | None
    chunk0_sent: bool = False


def _talker_model_from(connector_config: Any) -> str:
    """The talker_model entry of a connector config, with or without its extra level."""
    raw_cfg = connector_config or {}
    cfg = raw_cfg.get("extra", raw_cfg) if isinstance(raw_cfg, dict) else {}
    model = cfg.get(TALKER_MODEL_KEY)
    if not model:
        raise ValueError(
            f"The stage-0 connector has no {TALKER_MODEL_KEY!r} entry: set "
            f"connectors.<name>.extra.{TALKER_MODEL_KEY} to the checkpoint stages 1 and 2 load"
        )
    return str(model)


def _stage0_text_decoder(family: str, model_config: Any) -> TextDecoder:
    stage0_model = getattr(model_config, "tokenizer", None) or model_config.model
    return load_text_decoder(family, stage0_model, getattr(model_config, "tokenizer_revision", None))


# The downstream talker a processor feeds.
OMNI_TALKER = "qwen3_omni"
QWEN3_TTS_TALKER = "qwen3_tts"


def _talker_resources(talker_kind: str, connector_config: Any) -> TalkerResources | Qwen3TTSResources:
    model = _talker_model_from(connector_config)
    if talker_kind == QWEN3_TTS_TALKER:
        return load_qwen3_tts_resources(model)
    return load_talker_resources(model)


def prepare_text_thinker_handoff(
    family: str, model_config: Any, connector_config: Any, talker_kind: str = OMNI_TALKER
) -> None:
    """Load everything the handoff reads before the stage serves.

    Raises on a missing or unreadable talker_model, a Talker checkpoint
    whose ids disagree with its config, an unknown family or an unreadable
    stage-0 tokenizer. The connector runtime calls it once at stage start
    through the processors' _prepare peers below, so those fail stage start.
    """
    _talker_resources(talker_kind, connector_config)
    _stage0_text_decoder(family, model_config)


def _stop_strings(request: Any) -> tuple[tuple[str, ...], bool]:
    params = getattr(request, "sampling_params", None)
    stop = getattr(params, "stop", None) or ()
    if isinstance(stop, str):
        stop = (stop,)
    return tuple(str(s) for s in stop), bool(getattr(params, "include_stop_str_in_output", False))


def _new_bridge(
    family: str, transfer_manager: Any, talker: TalkerResources | Qwen3TTSResources, request: Any
) -> TextBridge | GivenText:
    speak_text = read_speak_text(request)
    if speak_text is not None:
        # Not feed(): it reads a literal "<|im_start|>" as the control id, and
        # the Talker walks its prompt by those.
        return GivenText(talker.spec.create_stream()._encode_text(speak_text, final=True))
    decode, is_text_id = _stage0_text_decoder(family, transfer_manager._get_model_config())
    stop, include_stop = _stop_strings(request)
    markers = getattr(decode, "thought_marker_ids", None)
    prompt_ids = getattr(request, "prompt_token_ids", None) or ()
    prefix = [markers[0]] if markers and prompt_opens_thought(prompt_ids, *markers) else []
    return TextBridge(
        decode, is_text_id, talker.spec.create_stream(), stop=stop, include_stop=include_stop, prefix=prefix
    )


def _payload(
    chunk: TalkerChunk,
    is_finished: bool,
    speaker: Any = None,
    language: Any = None,
) -> OmniPayloadStruct:
    finished = torch.tensor(is_finished, dtype=torch.bool)
    if chunk.prefill is None:
        embed = None if chunk.decode is None else EmbeddingsStruct(decode=chunk.decode)
        return OmniPayloadStruct(embed=embed, meta=MetaStruct(finished=finished), speaker=speaker, language=language)
    # The Talker takes its hidden-state rows from embed.prefill; none is read
    # because the prompt has no user turn.
    meta = MetaStruct(
        finished=finished, prefill_holds_accept_hidden=True, talker_no_speech=True if chunk.no_speech else None
    )
    return OmniPayloadStruct(
        embed=EmbeddingsStruct(
            prefill=chunk.prefill,
            decode=chunk.decode,
            tts_bos=chunk.tts_bos,
            tts_eos=chunk.tts_eos,
            tts_pad=chunk.tts_pad,
        ),
        ids=IdsStruct(all=chunk.ids_all, prompt=chunk.ids_prompt),
        meta=meta,
        speaker=speaker,
        language=language,
    )


def _new_state(
    family: str,
    transfer_manager: Any,
    request: Any,
    request_id: Any,
    *,
    last_try: bool,
    talker_kind: str = OMNI_TALKER,
) -> _HandoffState | None:
    """The request's state, or None when the Talker checkpoint cannot be read."""
    try:
        talker = _talker_resources(talker_kind, getattr(transfer_manager.connector, "config", None))
    except Exception:
        if last_try:
            logger.exception(
                "Text Thinker -> Talker handoff could not read the Talker checkpoint; "
                "request %s sends the Talker no chunk 0",
                request_id,
            )
        else:
            logger.exception(
                "Text Thinker -> Talker handoff could not read the Talker checkpoint for request %s; "
                "retried when the reply ends",
                request_id,
            )
        return None
    if isinstance(talker, Qwen3TTSResources):
        layout: Layout | Qwen3TTSLayout = Qwen3TTSLayout(talker.placeholder_ids)
    else:
        layout = Layout(talker.embed, talker.prompt_ids, talker.tts_ids)
    try:
        bridge = _new_bridge(family, transfer_manager, talker, request)
    except Exception:
        logger.exception("Text Thinker -> Talker handoff failed for request %s; it sends an empty reply", request_id)
        bridge = None
    return _HandoffState(layout=layout, bridge=bridge)


def _step(state: _HandoffState, request: Any, request_id: Any, is_finished: bool) -> OmniPayloadStruct | None:
    bridge = state.bridge
    if bridge is not None:
        try:
            bridge.step(list(request.output_token_ids or ()), is_finished)
            chunk = state.layout.chunk(bridge.qwen_ids, is_finished)
            payload = None if chunk is None else _chunk_payload(chunk, is_finished, request)
        except Exception:
            logger.exception(
                "Text Thinker -> Talker handoff failed for request %s; it sends %s",
                request_id,
                "no more text" if state.chunk0_sent else "an empty reply",
            )
            state.bridge = None
        else:
            if is_finished and bridge.non_prefix:
                logger.info(
                    "Text Thinker reply %s rewrote released text %d time(s) while detokenizing",
                    request_id,
                    bridge.non_prefix,
                )
            if payload is not None and (payload.ids is not None or payload.task_type is not None):
                state.chunk0_sent = True
            return payload
    if state.chunk0_sent:
        layout = state.layout
        if is_finished and isinstance(layout, Qwen3TTSLayout) and not layout.closed:
            return _chunk_payload(layout.close(), True, None)
        return None
    # The Talker's prefill needs chunk 0 before the request ends: send an
    # empty reply, which it answers with silence. Nothing is read off the
    # request here, since that read may be what failed; the Talker keeps the
    # request fields its placeholder already carries.
    state.chunk0_sent = True
    return _chunk_payload(state.layout.first_chunk([]), is_finished, None)


def _chunk_payload(chunk: TalkerChunk | Qwen3TTSChunk, is_finished: bool, request: Any | None) -> OmniPayloadStruct:
    speaker = language = instruct = None
    if request is not None:
        speaker = extract_speaker_from_request(request)
        language = extract_language_from_request(request)
        if isinstance(chunk, Qwen3TTSChunk) and chunk.first:
            instruct = _request_list_entry(request, "instruct")
    if isinstance(chunk, Qwen3TTSChunk):
        return _qwen3_tts_payload(chunk, is_finished, speaker, language, instruct)
    return _payload(chunk, is_finished, speaker, language)


def text_thinker2talker_async_chunk(
    family: str,
    transfer_manager: Any,
    request: Any,
    is_finished: bool,
    talker_kind: str = OMNI_TALKER,
) -> OmniPayloadStruct | None:
    """One step of the handoff for a Thinker of the given family.

    Per-request state lives in transfer_manager.request_payload, which the
    connector clears when the request finishes or is aborted.
    """
    request_id = getattr(request, "external_req_id", None)
    try:
        slots = transfer_manager.request_payload
        slot = slots.get(request_id)
        state = slot.get(_STATE_KEY) if isinstance(slot, dict) else None
        if not isinstance(state, _HandoffState):
            if state is _FAILED or (state is _DEFERRED and not is_finished):
                return None
            last_try = is_finished or state is _DEFERRED
            state = _new_state(
                family, transfer_manager, request, request_id, last_try=last_try, talker_kind=talker_kind
            )
            if state is None:
                slots[request_id] = {_STATE_KEY: _FAILED if last_try else _DEFERRED}
                return None
            slots[request_id] = {_STATE_KEY: state}
        return _step(state, request, request_id, is_finished)
    except Exception:
        # Raising here would stop the stage's native output worker for every
        # request.
        logger.exception("Text Thinker -> Talker handoff failed for request %s", request_id)
        with contextlib.suppress(Exception):
            transfer_manager.request_payload[request_id] = {_STATE_KEY: _FAILED}
        return None


def qwen2_5_omni_thinker2talker_async_chunk(
    transfer_manager: Any,
    multimodal_output: Any,
    request: Any,
    is_finished: bool = False,
) -> OmniPayloadStruct | None:
    """Async-chunk processor: a Qwen2.5-Omni Thinker for the Qwen3-Omni Talker."""
    return text_thinker2talker_async_chunk("qwen2_5_omni", transfer_manager, request, is_finished)


def voxtral_thinker2talker_async_chunk(
    transfer_manager: Any,
    multimodal_output: Any,
    request: Any,
    is_finished: bool = False,
) -> OmniPayloadStruct | None:
    """Async-chunk processor: a Voxtral Thinker for the Qwen3-Omni Talker."""
    return text_thinker2talker_async_chunk("voxtral", transfer_manager, request, is_finished)


def gemma4_thinker2talker_async_chunk(
    transfer_manager: Any,
    multimodal_output: Any,
    request: Any,
    is_finished: bool = False,
) -> OmniPayloadStruct | None:
    """Async-chunk processor: a Gemma 4 Thinker for the Qwen3-Omni Talker."""
    return text_thinker2talker_async_chunk("gemma4", transfer_manager, request, is_finished)


def qwen3_5_thinker2talker_async_chunk(
    transfer_manager: Any,
    multimodal_output: Any,
    request: Any,
    is_finished: bool = False,
) -> OmniPayloadStruct | None:
    """Async-chunk processor: a text-only Qwen3.5 Thinker for the Qwen3-Omni Talker."""
    return text_thinker2talker_async_chunk("qwen3_5", transfer_manager, request, is_finished)


def qwen3_5_thinker2qwen3_tts_async_chunk(
    transfer_manager: Any,
    multimodal_output: Any,
    request: Any,
    is_finished: bool = False,
) -> OmniPayloadStruct | None:
    """Async-chunk processor: a text-only Qwen3.5 Thinker for the Qwen3-TTS talker."""
    return text_thinker2talker_async_chunk("qwen3_5", transfer_manager, request, is_finished, QWEN3_TTS_TALKER)


# The handoff reads the request's full output ids every step, and a step can
# carry no payload (a text-only stage 0 emits none). The MRv2 native data
# plane calls the processor on such steps, with the token history included
# after chunk 0, only when _requires_full_token_history is set; the legacy
# scheduler path reads requires_token_updates.
for _processor in (
    qwen2_5_omni_thinker2talker_async_chunk,
    voxtral_thinker2talker_async_chunk,
    gemma4_thinker2talker_async_chunk,
    qwen3_5_thinker2talker_async_chunk,
    qwen3_5_thinker2qwen3_tts_async_chunk,
):
    setattr(_processor, "_requires_full_token_history", True)
    _processor.requires_token_updates = True  # type: ignore[attr-defined]
    _processor.supports_speak_text = True  # type: ignore[attr-defined]
del _processor


@cache
def _qwen3_tts_prompt_sizer(talker_model: str) -> Callable[[dict[str, Any]], int]:
    """The talker's own prompt-length estimate, bound to a checkpoint."""
    from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import Qwen3TTSPromptEmbedsBuilder

    tokenizer = AutoTokenizer.from_pretrained(talker_model)
    with open(_checkpoint_file(talker_model, "config.json", None)) as f:
        talker_config = json.load(f).get("talker_config", {})

    def size(info: dict[str, Any]) -> int:
        return Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
            {**info, "non_streaming_mode": [False]},
            task_type="CustomVoice",
            tokenize_prompt=lambda text: tokenizer(text, add_special_tokens=False)["input_ids"],
            codec_language_id=talker_config.get("codec_language_id"),
            spk_is_dialect=talker_config.get("spk_is_dialect"),
        )

    return size


def qwen3_tts_talker_prompt_len(additional_information: Any, default_len: int, talker_model: str | None) -> int:
    """The Qwen3-TTS talker prompt length for one request.

    The prompt depends on the request: a language adds a codec row and an
    instruct adds its own rows. Falls back to default_len (the deploy's
    hf_overrides value) when the request or checkpoint cannot be read.
    """
    if not talker_model or not isinstance(additional_information, dict):
        return default_len
    return _qwen3_tts_prompt_sizer(talker_model)(additional_information)


# The Qwen3-TTS talker reads only the reply's text: a Talker history scope or
# handoff slice has nothing to act on, so admission refuses one.
qwen3_5_thinker2qwen3_tts_async_chunk.takes_talker_history_scope = False  # type: ignore[attr-defined]
qwen3_5_thinker2qwen3_tts_async_chunk.talker_prompt_len = qwen3_tts_talker_prompt_len  # type: ignore[attr-defined]

# Run by the connector runtime once, before stage 0 serves.
qwen2_5_omni_thinker2talker_async_chunk_prepare = partial(prepare_text_thinker_handoff, "qwen2_5_omni")
voxtral_thinker2talker_async_chunk_prepare = partial(prepare_text_thinker_handoff, "voxtral")
gemma4_thinker2talker_async_chunk_prepare = partial(prepare_text_thinker_handoff, "gemma4")
qwen3_5_thinker2talker_async_chunk_prepare = partial(prepare_text_thinker_handoff, "qwen3_5")
qwen3_5_thinker2qwen3_tts_async_chunk_prepare = partial(
    prepare_text_thinker_handoff, "qwen3_5", talker_kind=QWEN3_TTS_TALKER
)
