# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-request text for the Talker to speak as it is.

additional_information["speak_text"] holds the text, bare or as a one-element
list. The request still runs through stage 0, whose process feeds the Talker,
but the Talker reads the given text in place of stage 0's output.

The orchestrator admits the request (_check_speak_text), limits stage 0 to one
token and returns the given text as the request's text, finished with "stop";
the output's token_ids still hold stage 0's one token. Only a stage-0
processor that sets supports_speak_text reads the key; on any other pipeline,
which would speak stage 0's own output, the request is refused. Readers:
text_thinker_talker.py (a text Thinker from another family) and
qwen3_omni.thinker2talker_async_chunk (the Qwen3-Omni Thinker itself).
"""

from __future__ import annotations

from typing import Any

from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.qwen3_omni.talker_history_scope import _MISSING, _entry_value

SPEAK_TEXT_KEY = "speak_text"


def read_speak_text(request: Any) -> str | None:
    """The text the request gives the Talker; None for a normal request.

    Raises OmniClientError (reported as HTTP 400) when the value is not a
    string with something to say, or the request is resumable: its later input
    segments would have no text of their own.
    """
    text = _entry_value(getattr(request, "additional_information", None), SPEAK_TEXT_KEY)
    if text is _MISSING:
        return None
    if not isinstance(text, str) or not text.strip():
        raise OmniClientError(f"additional_information[{SPEAK_TEXT_KEY!r}] must be a non-blank string")
    if getattr(request, "resumable", False):
        raise OmniClientError(
            f"additional_information[{SPEAK_TEXT_KEY!r}] does not apply to resumable (streaming input) requests"
        )
    return text
