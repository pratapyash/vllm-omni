# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-request Talker history scope for the Qwen3-Omni Thinker -> Talker handoff.

The Talker builds its prefill from the Thinker's prompt ids, one ChatML
segment at a time, reading the role token after each <|im_start|>: it
skips system segments and past assistant segments, keeps every user segment
and text-projects the final assistant segment. In a multi-turn conversation
the Talker therefore re-reads every past user turn on every reply, although
only the Thinker needs that history.

A request can narrow what the Talker sees, while the Thinker keeps the full
conversation, with two additional_information keys:

talker_history_scope
    "full" (the default; the Talker sees every user turn), "current_turn"
    (only the user turn being answered) or "reply_only" (no user segment;
    only the reply).
talker_handoff_slice
    True cuts the chunk-0 handoff to the rows the Talker reads under the
    scope. The Talker's input is unchanged; only the copy shrinks.

Each value may be given bare or as a one-element list. A request with neither
key, or with "full" and no slice, is served exactly as without this
module. Any other value is a client error, never a silent default.

The scope is applied as a relabel: the role token of each user segment the
scope drops is rewritten to the system role in the Talker's copy of the prompt
ids. No token moves, so every tensor row stays aligned with its id, and the
Talker's own segment walk then skips those segments. The handoff slice drops
the rows of every segment that walk skips.

The turn being answered is found the way the Qwen3-Omni chat template finds
its last query: walking back from the reply, the last user segment that is not
a tool result (a user segment opening with <tool_response>). Assistant
segments that hold a <tool_call> belong to that turn and are passed over. A
completed assistant reply (an assistant segment without a tool call) ends the
walk: the reply opens a turn of its own (an assistant-first turn), so no user
segment is current and current_turn keeps none. Tool-result segments are never
the current turn; current_turn drops them along with the earlier history.

The functions here are pure Python on token id lists, so the rules can be
tested without a model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vllm_omni.errors import OmniClientError

TALKER_HISTORY_SCOPE_KEY = "talker_history_scope"
TALKER_HANDOFF_SLICE_KEY = "talker_handoff_slice"
TALKER_HISTORY_SCOPES: tuple[str, ...] = ("full", "current_turn", "reply_only")

# Qwen3-Omni tokenizer ids of <tool_call> and <tool_response>; the model
# config does not carry them.
_TOOL_CALL_TOKEN_ID = 151657
_TOOL_RESPONSE_TOKEN_ID = 151665

# Rows the Talker prefills for the final assistant segment: three role tokens,
# four TTS pads, the TTS BOS and the first text token.
_ASSISTANT_PREFILL_ROWS = 9

_MISSING = object()


@dataclass(frozen=True)
class ChatMLTokenIds:
    """The ChatML ids the Talker's segment walk reads."""

    im_start: int
    system: int
    user: int
    assistant: int
    tool_call: int = _TOOL_CALL_TOKEN_ID
    tool_response: int = _TOOL_RESPONSE_TOKEN_ID

    @classmethod
    def from_config(cls, config: Any) -> ChatMLTokenIds:
        """Read the ids from a Qwen3-Omni config, as the Talker does."""
        return cls(
            im_start=int(config.im_start_token_id),
            system=int(config.system_token_id),
            user=int(config.user_token_id),
            assistant=int(config.assistant_token_id),
        )


@dataclass(frozen=True)
class TalkerHistoryScope:
    """What one request asks the Talker to see."""

    scope: str = "full"
    handoff_slice: bool = False


def _scalar(value: Any, key: str) -> Any:
    """A bare value, or the only element of a one-element list."""
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise OmniClientError(f"additional_information[{key!r}] must hold one value, got {list(value)!r}")
        return value[0]
    return value


def _entry_value(info: Any, key: str) -> Any:
    """The raw value of key in either additional_information form, else _MISSING.

    The engine carries additional_information as a serialized payload
    (entries[key] with list_data or scalar_data); prompts and decoded payloads
    carry a plain dict. A None value is treated as absent, as serialization
    drops it.
    """
    if info is None:
        return _MISSING
    if isinstance(info, Mapping):
        value = info.get(key)
        return _MISSING if value is None else _scalar(value, key)
    entries = getattr(info, "entries", None)
    if not isinstance(entries, Mapping):
        return _MISSING
    entry = entries.get(key)
    if entry is None:
        return _MISSING
    list_data = getattr(entry, "list_data", None)
    if list_data is not None:
        return _scalar(list_data, key)
    scalar_data = getattr(entry, "scalar_data", None)
    if scalar_data is not None:
        return scalar_data
    raise OmniClientError(f"additional_information[{key!r}] must be a string or bool value, not a tensor")


def parse_talker_history_scope(info: Any) -> TalkerHistoryScope | None:
    """The scope additional_information asks for; None when it asks for the default.

    Raises OmniClientError (a ValueError, reported as HTTP 400) for an unknown
    scope or a non-bool slice flag.
    """
    scope = _entry_value(info, TALKER_HISTORY_SCOPE_KEY)
    handoff_slice = _entry_value(info, TALKER_HANDOFF_SLICE_KEY)
    if scope is _MISSING and handoff_slice is _MISSING:
        return None
    if scope is _MISSING:
        scope = "full"
    if not isinstance(scope, str) or scope not in TALKER_HISTORY_SCOPES:
        raise OmniClientError(
            f"additional_information[{TALKER_HISTORY_SCOPE_KEY!r}] must be one of "
            f"{', '.join(repr(s) for s in TALKER_HISTORY_SCOPES)}; got {scope!r}"
        )
    if handoff_slice is _MISSING:
        handoff_slice = False
    if not isinstance(handoff_slice, bool):
        raise OmniClientError(
            f"additional_information[{TALKER_HANDOFF_SLICE_KEY!r}] must be true or false; got {handoff_slice!r}"
        )
    if scope == "full" and not handoff_slice:
        return None
    return TalkerHistoryScope(scope=scope, handoff_slice=handoff_slice)


def read_talker_history_scope(request: Any) -> TalkerHistoryScope | None:
    """The scope a request asks for; None for the default.

    A resumable (streaming input) request cannot be scoped: each later input
    segment reaches the Talker as a prompt suffix the relabel does not
    describe. Asking for it is a client error.
    """
    setting = parse_talker_history_scope(getattr(request, "additional_information", None))
    if setting is not None and getattr(request, "resumable", False):
        raise OmniClientError(
            f"additional_information[{TALKER_HISTORY_SCOPE_KEY!r}] and [{TALKER_HANDOFF_SLICE_KEY!r}] "
            "do not apply to resumable (streaming input) requests"
        )
    return setting


def _segment_starts(prompt_ids: Sequence[int], im_start: int) -> list[int]:
    return [i for i, token_id in enumerate(prompt_ids) if token_id == im_start]


def relabel_prompt_ids(prompt_ids: Sequence[int], scope: str, token_ids: ChatMLTokenIds) -> list[int]:
    """A copy of prompt_ids with each user segment the scope drops relabelled system.

    Only the role token after the <|im_start|> of a dropped segment
    changes; the length and every other id are kept.
    """
    if scope not in TALKER_HISTORY_SCOPES:
        raise ValueError(f"unknown talker history scope {scope!r}")
    relabelled = [int(token_id) for token_id in prompt_ids]
    if scope == "full":
        return relabelled
    user_starts = [
        start
        for start in _segment_starts(relabelled, token_ids.im_start)
        if start + 1 < len(relabelled) and relabelled[start + 1] == token_ids.user
    ]
    current = None if scope == "reply_only" else current_user_turn(relabelled, token_ids)
    for start in user_starts:
        if start != current:
            relabelled[start + 1] = token_ids.system
    return relabelled


def current_user_turn(prompt_ids: Sequence[int], token_ids: ChatMLTokenIds) -> int | None:
    """Start of the user segment the reply answers, or None when there is none.

    Walks back from the last segment, passing over the open assistant reply,
    tool-result user segments and assistant segments that hold a tool call.
    The first other user segment is the current turn; a completed assistant
    reply, a system segment or the start of the prompt means there is none.
    """
    ids = [int(token_id) for token_id in prompt_ids]
    starts = [start for start in _segment_starts(ids, token_ids.im_start) if start + 1 < len(ids)]
    bounds = [*starts[1:], len(ids)]
    for k in range(len(starts) - 1, -1, -1):
        start, end = starts[k], bounds[k]
        role = ids[start + 1]
        if role == token_ids.assistant:
            if k == len(starts) - 1 or token_ids.tool_call in ids[start + 2 : end]:
                continue
            return None
        if role == token_ids.user:
            # The template writes "user\n<tool_response>"; allow for a missing newline.
            if token_ids.tool_response in ids[start + 2 : min(start + 4, end)]:
                continue
            return start
        return None
    return None


def talker_prompt_len(prompt_ids: Sequence[int], token_ids: ChatMLTokenIds) -> int:
    """Rows the Talker prefills from these prompt ids.

    The same count as the orchestrator's prewarm sizing
    (compute_talker_prompt_ids_length): every user segment in full plus the
    fixed assistant bootstrap for the final segment.
    """
    starts = _segment_starts(prompt_ids, token_ids.im_start)
    bounds = [*starts[1:], len(prompt_ids)]
    rows = 0
    for k, (start, end) in enumerate(zip(starts, bounds)):
        role = prompt_ids[start + 1] if start + 1 < len(prompt_ids) else None
        if role == token_ids.user:
            rows += end - start
        elif role == token_ids.assistant and k == len(starts) - 1:
            rows += _ASSISTANT_PREFILL_ROWS
    return rows


def talker_read_rows(prompt_ids: Sequence[int], num_rows: int, token_ids: ChatMLTokenIds) -> list[int] | None:
    """The handoff rows the Talker reads, in order; None when it reads them all.

    prompt_ids are the ids the Talker will walk (already relabelled);
    num_rows is the length of the Thinker's result ids, the prompt plus any
    token generated before chunk 0 was sent, which belong to the final
    segment. Dropped: rows before the first segment, system segments and
    past assistant segments, which the Talker never reads. A segment with an
    unexpected role is kept, so the Talker still rejects it. Returns None too
    when the rows cannot be attributed (no segment, or an <|im_start|>
    without a role token).
    """
    if num_rows < len(prompt_ids):
        raise ValueError(f"handoff holds {num_rows} result ids, fewer than the {len(prompt_ids)} prompt ids")
    starts = _segment_starts(prompt_ids, token_ids.im_start)
    if not starts or starts[-1] + 1 >= len(prompt_ids):
        return None
    bounds = [*starts[1:], num_rows]
    keep: list[int] = []
    for k, (start, end) in enumerate(zip(starts, bounds)):
        role = prompt_ids[start + 1]
        if role == token_ids.system or (role == token_ids.assistant and k != len(starts) - 1):
            continue
        keep.extend(range(start, end))
    if not keep or len(keep) == num_rows:
        return None
    return keep
