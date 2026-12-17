# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Rules of the per-request Talker history scope (talker_history_scope.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_omni.distributed.omni_connectors.adapter import compute_talker_prompt_ids_length
from vllm_omni.engine import AdditionalInformationEntry, AdditionalInformationPayload
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.qwen3_omni.talker_history_scope import (
    TALKER_HANDOFF_SLICE_KEY,
    TALKER_HISTORY_SCOPE_KEY,
    TALKER_HISTORY_SCOPES,
    ChatMLTokenIds,
    TalkerHistoryScope,
    current_user_turn,
    parse_talker_history_scope,
    read_talker_history_scope,
    relabel_prompt_ids,
    talker_prompt_len,
    talker_read_rows,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

IM_START, IM_END, NL = 151644, 151645, 198
SYSTEM, USER, ASSISTANT = 8948, 872, 77091
IDS = ChatMLTokenIds(im_start=IM_START, system=SYSTEM, user=USER, assistant=ASSISTANT)


def _segment(role: int, *body: int) -> list[int]:
    return [IM_START, role, NL, *body, IM_END, NL]


SYS = _segment(SYSTEM, 11, 12)  # 7 rows
USER_1 = _segment(USER, 21, 22, 23)  # 8 rows
ASSIST_1 = _segment(ASSISTANT, 31, 32)  # 7 rows
USER_2 = _segment(USER, 41, 42, 43, 44)  # 9 rows
REPLY = [IM_START, ASSISTANT, NL]  # the open final turn
PROMPT = [*SYS, *USER_1, *ASSIST_1, *USER_2, *REPLY]
U1, A1, U2, R = len(SYS), len(SYS) + len(USER_1), len(SYS) + len(USER_1) + len(ASSIST_1), len(PROMPT) - 3


TOOL_CALL, TOOL_RESPONSE = 151657, 151665
QUESTION = _segment(USER, 51, 52)
CALL = _segment(ASSISTANT, 61, TOOL_CALL, 62)
RESULT = _segment(USER, TOOL_RESPONSE, 63, 64)
# A question answered through two tool rounds, the reply still open.
TOOL_PROMPT = [*SYS, *USER_1, *ASSIST_1, *QUESTION, *CALL, *RESULT, *CALL, *RESULT, *REPLY]


def _roles(prompt: list[int]) -> list[int]:
    return [prompt[i + 1] for i, token in enumerate(prompt) if token == IM_START]


# --------------------------------------------------------------------------
# Parsing the request field
# --------------------------------------------------------------------------


def _wire(info: dict) -> AdditionalInformationPayload:
    payload = serialize_additional_information(info)
    assert payload is not None
    return payload


@pytest.mark.parametrize(
    "info",
    [
        {TALKER_HISTORY_SCOPE_KEY: "current_turn", TALKER_HANDOFF_SLICE_KEY: True},
        {TALKER_HISTORY_SCOPE_KEY: ["current_turn"], TALKER_HANDOFF_SLICE_KEY: [True]},
    ],
    ids=["bare", "one-element-list"],
)
@pytest.mark.parametrize("form", ["dict", "wire"])
def test_parse_accepts_bare_and_list_values_in_both_forms(info, form):
    raw = info if form == "dict" else _wire(info)
    assert parse_talker_history_scope(raw) == TalkerHistoryScope("current_turn", True)


@pytest.mark.parametrize(
    "info",
    [
        None,
        {},
        {"speaker": ["ethan"]},
        {TALKER_HISTORY_SCOPE_KEY: "full"},
        {TALKER_HISTORY_SCOPE_KEY: ["full"], TALKER_HANDOFF_SLICE_KEY: [False]},
        {TALKER_HANDOFF_SLICE_KEY: False},
        {TALKER_HISTORY_SCOPE_KEY: None},
    ],
)
def test_default_setting_parses_to_none(info):
    # None means "serve exactly as upstream": no relabel, no slice, no meta.
    assert parse_talker_history_scope(info) is None
    if info:
        wire = serialize_additional_information(info)
        assert parse_talker_history_scope(wire) is None


def test_slice_alone_keeps_the_full_scope():
    assert parse_talker_history_scope({TALKER_HANDOFF_SLICE_KEY: True}) == TalkerHistoryScope("full", True)


@pytest.mark.parametrize("scope", TALKER_HISTORY_SCOPES[1:])
def test_each_narrow_scope_parses(scope):
    assert parse_talker_history_scope({TALKER_HISTORY_SCOPE_KEY: scope}) == TalkerHistoryScope(scope, False)


@pytest.mark.parametrize(
    ("info", "match"),
    [
        ({TALKER_HISTORY_SCOPE_KEY: "everything"}, "must be one of 'full', 'current_turn', 'reply_only'"),
        ({TALKER_HISTORY_SCOPE_KEY: "Current_Turn"}, "must be one of"),
        ({TALKER_HISTORY_SCOPE_KEY: 1}, "must be one of"),
        ({TALKER_HISTORY_SCOPE_KEY: ["current_turn", "reply_only"]}, "must hold one value"),
        ({TALKER_HISTORY_SCOPE_KEY: []}, "must hold one value"),
        ({TALKER_HANDOFF_SLICE_KEY: "1"}, "must be true or false"),
        ({TALKER_HANDOFF_SLICE_KEY: 1}, "must be true or false"),
        ({TALKER_HISTORY_SCOPE_KEY: "reply_only", TALKER_HANDOFF_SLICE_KEY: "yes"}, "must be true or false"),
    ],
)
@pytest.mark.parametrize("form", ["dict", "wire"])
def test_invalid_values_are_client_errors(info, match, form):
    raw = info if form == "dict" else _wire(info)
    with pytest.raises(OmniClientError, match=match) as excinfo:
        parse_talker_history_scope(raw)
    assert excinfo.value.status_code == 400
    assert isinstance(excinfo.value, ValueError)


def test_tensor_entry_is_a_client_error():
    wire = AdditionalInformationPayload(
        entries={TALKER_HISTORY_SCOPE_KEY: AdditionalInformationEntry(tensor_data=b"\0", tensor_shape=[1])}
    )
    with pytest.raises(OmniClientError, match="not a tensor"):
        parse_talker_history_scope(wire)


def test_resumable_request_cannot_be_scoped():
    info = _wire({TALKER_HISTORY_SCOPE_KEY: "reply_only"})
    with pytest.raises(OmniClientError, match="resumable"):
        read_talker_history_scope(SimpleNamespace(additional_information=info, resumable=True))
    # Without a setting a resumable request is untouched.
    assert read_talker_history_scope(SimpleNamespace(additional_information=None, resumable=True)) is None
    assert read_talker_history_scope(
        SimpleNamespace(additional_information=info, resumable=False)
    ) == TalkerHistoryScope("reply_only", False)


def test_chatml_ids_come_from_the_config():
    config = SimpleNamespace(
        im_start_token_id=IM_START, system_token_id=SYSTEM, user_token_id=USER, assistant_token_id=ASSISTANT
    )
    assert ChatMLTokenIds.from_config(config) == IDS


# --------------------------------------------------------------------------
# Relabel
# --------------------------------------------------------------------------


def test_full_is_an_identity_copy():
    relabelled = relabel_prompt_ids(PROMPT, "full", IDS)
    assert relabelled == PROMPT and relabelled is not PROMPT


def test_current_turn_drops_every_user_segment_but_the_last():
    relabelled = relabel_prompt_ids(PROMPT, "current_turn", IDS)
    assert _roles(relabelled) == [SYSTEM, SYSTEM, ASSISTANT, USER, ASSISTANT]


def test_reply_only_drops_every_user_segment():
    relabelled = relabel_prompt_ids(PROMPT, "reply_only", IDS)
    assert _roles(relabelled) == [SYSTEM, SYSTEM, ASSISTANT, SYSTEM, ASSISTANT]


@pytest.mark.parametrize("scope", TALKER_HISTORY_SCOPES)
def test_only_role_tokens_change(scope):
    original = list(PROMPT)
    relabelled = relabel_prompt_ids(PROMPT, scope, IDS)
    assert PROMPT == original, "the input must not be mutated"
    assert len(relabelled) == len(PROMPT)
    changed = [i for i, (a, b) in enumerate(zip(PROMPT, relabelled)) if a != b]
    assert all(PROMPT[i - 1] == IM_START and PROMPT[i] == USER and relabelled[i] == SYSTEM for i in changed)


def test_consecutive_user_fragments_keep_only_the_last_under_current_turn():
    prompt = [*SYS, *USER_1, *USER_1, *USER_2, *REPLY]
    assert _roles(relabel_prompt_ids(prompt, "current_turn", IDS)) == [SYSTEM, SYSTEM, SYSTEM, USER, ASSISTANT]


@pytest.mark.parametrize("scope", TALKER_HISTORY_SCOPES)
def test_prompt_without_user_segment_is_unchanged(scope):
    prompt = [*SYS, *REPLY]
    assert relabel_prompt_ids(prompt, scope, IDS) == prompt


def test_current_turn_is_the_question_not_the_tool_result():
    # Tool results are rendered as user segments opening with <tool_response>;
    # the turn being answered is the question that started the tool rounds.
    relabelled = relabel_prompt_ids(TOOL_PROMPT, "current_turn", IDS)
    assert _roles(relabelled) == [SYSTEM, SYSTEM, ASSISTANT, USER, ASSISTANT, SYSTEM, ASSISTANT, SYSTEM, ASSISTANT]
    assert current_user_turn(TOOL_PROMPT, IDS) == len(SYS) + len(USER_1) + len(ASSIST_1)


def test_tool_result_without_a_leading_newline_is_still_a_tool_result():
    result = [IM_START, USER, TOOL_RESPONSE, 63, IM_END, NL]
    prompt = [*QUESTION, *CALL, *result, *REPLY]
    assert current_user_turn(prompt, IDS) == 0


def test_reply_only_drops_tool_results_too():
    assert USER not in _roles(relabel_prompt_ids(TOOL_PROMPT, "reply_only", IDS))


def test_full_keeps_tool_results():
    assert relabel_prompt_ids(TOOL_PROMPT, "full", IDS) == TOOL_PROMPT


def test_assistant_first_turn_has_no_current_user_turn():
    # The reply follows a completed assistant reply (the bot speaks first):
    # the last user turn was already answered, so current_turn keeps none.
    prompt = [*SYS, *USER_1, *ASSIST_1, *REPLY]
    assert current_user_turn(prompt, IDS) is None
    assert _roles(relabel_prompt_ids(prompt, "current_turn", IDS)) == [SYSTEM, SYSTEM, ASSISTANT, ASSISTANT]


def test_only_tool_results_after_the_last_reply_means_no_current_turn():
    prompt = [*SYS, *USER_1, *ASSIST_1, *RESULT, *REPLY]
    assert current_user_turn(prompt, IDS) is None


def test_prompt_ending_in_a_user_turn_has_that_turn_current():
    prompt = [*SYS, *USER_1, *ASSIST_1, *USER_2]
    assert current_user_turn(prompt, IDS) == len(SYS) + len(USER_1) + len(ASSIST_1)


def test_trailing_im_start_without_role_does_not_raise():
    prompt = [*USER_1, IM_START]
    assert relabel_prompt_ids(prompt, "reply_only", IDS)[:2] == [IM_START, SYSTEM]


def test_unknown_scope_raises():
    with pytest.raises(ValueError, match="unknown talker history scope"):
        relabel_prompt_ids(PROMPT, "none", IDS)


# --------------------------------------------------------------------------
# Talker prompt length
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scope", TALKER_HISTORY_SCOPES)
@pytest.mark.parametrize(
    "prompt",
    [
        PROMPT,
        [*USER_1, *REPLY],
        [*SYS, *REPLY],
        [*SYS, *USER_1, *USER_2],
        [*USER_1, *ASSIST_1, *REPLY, 5, 6],
        TOOL_PROMPT,
        [*SYS, *USER_1, *ASSIST_1, *REPLY],
    ],
    ids=["conversation", "one-turn", "greeting", "no-reply", "assistant-prefix", "tool-rounds", "assistant-first"],
)
def test_prompt_len_matches_the_prewarm_sizing(prompt, scope):
    relabelled = relabel_prompt_ids(prompt, scope, IDS)
    assert talker_prompt_len(relabelled, IDS) == compute_talker_prompt_ids_length(relabelled)


def test_prompt_len_per_scope():
    expected = {"full": len(USER_1) + len(USER_2) + 9, "current_turn": len(USER_2) + 9, "reply_only": 9}
    for scope, rows in expected.items():
        assert talker_prompt_len(relabel_prompt_ids(PROMPT, scope, IDS), IDS) == rows


# --------------------------------------------------------------------------
# Rows the Talker reads (handoff slice)
# --------------------------------------------------------------------------


def test_read_rows_drop_system_and_past_assistant_segments():
    num_rows = len(PROMPT) + 1  # plus the first generated token
    keep = talker_read_rows(PROMPT, num_rows, IDS)
    assert keep == [*range(U1, A1), *range(U2, num_rows)]


@pytest.mark.parametrize(
    ("scope", "first_kept"),
    [("current_turn", U2), ("reply_only", R)],
)
def test_read_rows_follow_the_relabel(scope, first_kept):
    num_rows = len(PROMPT) + 1
    keep = talker_read_rows(relabel_prompt_ids(PROMPT, scope, IDS), num_rows, IDS)
    expected = [*range(U2, A1 + len(ASSIST_1) + len(USER_2))] if scope == "current_turn" else []
    assert keep == [*expected, *range(R, num_rows)]
    assert keep[0] == first_kept


@pytest.mark.parametrize("scope", TALKER_HISTORY_SCOPES)
def test_kept_rows_hold_exactly_the_talker_prompt(scope):
    relabelled = relabel_prompt_ids(PROMPT, scope, IDS)
    keep = talker_read_rows(relabelled, len(PROMPT), IDS)
    sliced = [relabelled[i] for i in keep]
    # The Talker meets the same segments, so it sizes the same prompt.
    assert talker_prompt_len(sliced, IDS) == talker_prompt_len(relabelled, IDS)
    assert _roles(sliced) == [role for role in _roles(relabelled)[:-1] if role == USER] + [ASSISTANT]


def test_rows_before_the_first_segment_are_dropped():
    prompt = [7, 8, *USER_1, *REPLY]
    assert talker_read_rows(prompt, len(prompt), IDS) == list(range(2, len(prompt)))


def test_unexpected_role_segment_is_kept():
    odd = _segment(999, 1)
    prompt = [*SYS, *odd, *REPLY]
    keep = talker_read_rows(prompt, len(prompt), IDS)
    assert keep == list(range(len(SYS), len(prompt)))


@pytest.mark.parametrize(
    "prompt",
    [[1, 2, 3], [*USER_1, *REPLY], [*USER_1, IM_START]],
    ids=["no-segment", "nothing-to-drop", "trailing-im-start"],
)
def test_read_rows_return_none_when_nothing_can_be_dropped(prompt):
    assert talker_read_rows(prompt, len(prompt), IDS) is None


def test_read_rows_return_none_for_a_prompt_the_talker_reads_nothing_of():
    # A system-only prompt yields no Talker rows sliced or not; send it whole.
    assert talker_read_rows(SYS, len(SYS), IDS) is None


def test_read_rows_reject_fewer_result_ids_than_prompt_ids():
    with pytest.raises(ValueError, match="fewer than"):
        talker_read_rows(PROMPT, len(PROMPT) - 1, IDS)
