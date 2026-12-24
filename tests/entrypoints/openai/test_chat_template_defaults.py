# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Chat-template defaults from the deploy config, under the server's CLI value.

text_thinker_talker_qwen3_5.yaml sets enable_thinking false, so a chat request
that does not ask for thinking renders Qwen3.5's closed think span; a request
opts in with chat_template_kwargs or a reasoning_effort other than none.
"""

from argparse import Namespace
from types import SimpleNamespace

import jinja2
import pytest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.entrypoints.openai.api_server import _resolve_default_chat_template_kwargs

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# The generation-prompt tail of Qwen/Qwen3.5-9B's chat_template.jinja, verbatim.
_QWEN3_5_GENERATION_PROMPT = """{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- '<think>\\n' }}
    {%- endif %}
{%- endif %}"""


def _args(**cli) -> Namespace:
    return Namespace(default_chat_template_kwargs=cli or None, cohere_format=None)


def _engine(deploy_path) -> SimpleNamespace:
    return SimpleNamespace(config_path=str(deploy_path) if deploy_path else None)


def test_qwen3_5_deploy_turns_thinking_off_by_default():
    deploy = load_deploy_config(get_deploy_config_path("text_thinker_talker_qwen3_5.yaml"))

    assert deploy.default_chat_template_kwargs == {"enable_thinking": False}


def test_deploy_defaults_sit_under_the_cli_value(tmp_path):
    deploy_path = tmp_path / "d.yaml"
    deploy_path.write_text("default_chat_template_kwargs:\n  enable_thinking: false\n  style: brief\n")

    assert _resolve_default_chat_template_kwargs(_engine(deploy_path), _args()) == {
        "enable_thinking": False,
        "style": "brief",
    }
    assert _resolve_default_chat_template_kwargs(_engine(deploy_path), _args(enable_thinking=True)) == {
        "enable_thinking": True,
        "style": "brief",
    }
    assert _resolve_default_chat_template_kwargs(_engine(None), _args(x=1)) == {"x": 1}


def test_deploy_defaults_must_be_a_mapping(tmp_path):
    deploy_path = tmp_path / "d.yaml"
    deploy_path.write_text("default_chat_template_kwargs: [enable_thinking]\n")

    with pytest.raises(ValueError, match="default_chat_template_kwargs must be a mapping"):
        load_deploy_config(deploy_path)


@pytest.mark.parametrize(
    ("request_fields", "span_closed"),
    [
        ({}, True),
        ({"chat_template_kwargs": {"enable_thinking": True}}, False),
        ({"reasoning_effort": "high"}, False),
        ({"reasoning_effort": "none"}, True),
    ],
    ids=["unset", "kwargs-opt-in", "effort-opt-in", "effort-none"],
)
def test_an_unset_request_renders_the_closed_think_span(request_fields, span_closed):
    defaults = _resolve_default_chat_template_kwargs(
        _engine(get_deploy_config_path("text_thinker_talker_qwen3_5.yaml")), _args()
    )
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **request_fields)

    kwargs = request.build_chat_params(None, "auto").with_defaults(defaults).chat_template_kwargs
    rendered = jinja2.Template(_QWEN3_5_GENERATION_PROMPT).render(**kwargs)

    assert rendered.endswith("<think>\n\n</think>\n\n") is span_closed
    assert rendered.endswith("assistant\n<think>\n") is not span_closed
