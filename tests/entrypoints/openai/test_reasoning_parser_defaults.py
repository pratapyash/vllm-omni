# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The OpenAI server's response reasoning parser from the deploy config.

text_thinker_talker_qwen3_5.yaml sets default_reasoning_parser qwen3, used when
the server runs without --reasoning-parser. With the pipeline's thinking-off
default the parser keeps the reply in content; a turn that thinks gets its
reasoning in reasoning_content, in a full response and when streaming.
"""

from argparse import Namespace
from types import SimpleNamespace

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from vllm.reasoning import ReasoningParserManager

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.entrypoints.openai.api_server import _apply_deploy_reasoning_parser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _args(cli_parser: str | None) -> Namespace:
    return Namespace(structured_outputs_config=SimpleNamespace(reasoning_parser=cli_parser or ""))


def _engine(deploy_path) -> SimpleNamespace:
    return SimpleNamespace(config_path=str(deploy_path) if deploy_path else None)


def test_qwen3_5_deploy_names_the_qwen3_response_parser():
    deploy = load_deploy_config(get_deploy_config_path("text_thinker_talker_qwen3_5.yaml"))

    assert deploy.default_reasoning_parser == "qwen3"


def test_deploy_parser_is_used_only_without_the_cli_flag(tmp_path):
    deploy_path = tmp_path / "d.yaml"
    deploy_path.write_text("default_reasoning_parser: qwen3\n")

    args = _args(None)
    _apply_deploy_reasoning_parser(_engine(deploy_path), args)
    assert args.structured_outputs_config.reasoning_parser == "qwen3"

    args = _args("deepseek_r1")
    _apply_deploy_reasoning_parser(_engine(deploy_path), args)
    assert args.structured_outputs_config.reasoning_parser == "deepseek_r1"

    args = _args(None)
    _apply_deploy_reasoning_parser(_engine(None), args)
    assert args.structured_outputs_config.reasoning_parser == ""


def test_deploy_parser_must_be_a_name(tmp_path):
    deploy_path = tmp_path / "d.yaml"
    deploy_path.write_text("default_reasoning_parser: [qwen3]\n")

    with pytest.raises(ValueError, match="default_reasoning_parser must be a string"):
        load_deploy_config(deploy_path)


@pytest.fixture(scope="module")
def tokenizer():
    vocab = {"[UNK]": 0}
    for word in "let me think hello there".split():
        vocab[word] = len(vocab)
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in ("<think>", "</think>")])
    return tok


def _parser(tokenizer, enable_thinking: bool):
    # OmniOpenAIServingChat builds it with the request's effective kwargs,
    # which include the deploy default enable_thinking false.
    cls = ReasoningParserManager.get_reasoning_parser("qwen3")
    return cls(tokenizer, chat_template_kwargs={"enable_thinking": enable_thinking})


@pytest.mark.parametrize(
    ("enable_thinking", "text", "expected"),
    [
        (False, "hello there", (None, "hello there")),
        (True, "let me think </think> hello there", ("let me think ", " hello there")),
    ],
    ids=["thinking-off", "thinking-on"],
)
def test_full_response_split(tokenizer, enable_thinking, text, expected):
    assert _parser(tokenizer, enable_thinking).extract_reasoning(text, request=None) == expected


@pytest.mark.parametrize(
    ("enable_thinking", "text", "reasoning", "content"),
    [
        (True, "let me think </think> hello there", "let me think", "hello there"),
    ],
)
def test_streaming_split(tokenizer, enable_thinking, text, reasoning, content):
    parser = _parser(tokenizer, enable_thinking)
    ids = tokenizer.encode(text, add_special_tokens=False)
    got_reasoning, got_content, previous_text, previous_ids = "", "", "", []
    for token_id in ids:
        delta_text = tokenizer.decode([token_id])
        delta_text = delta_text if not previous_text else " " + delta_text
        current_text, current_ids = previous_text + delta_text, [*previous_ids, token_id]
        delta = parser.extract_reasoning_streaming(
            previous_text, current_text, delta_text, previous_ids, current_ids, [token_id]
        )
        if delta is not None:
            got_reasoning += delta.reasoning or ""
            got_content += delta.content or ""
        previous_text, previous_ids = current_text, current_ids

    assert got_reasoning.strip() == reasoning
    assert got_content.strip() == content
    assert "</think>" not in got_content
