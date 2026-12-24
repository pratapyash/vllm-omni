# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AsyncOmni's LoRA admin calls are stage-aware.

add_lora loads an adapter where requests route it (every stage it has weights
for; the entry stage when it has no stage-prefixed weights). remove_lora,
list_loras and pin_lora reach every LLM stage with LoRA enabled. Each takes an
optional stage_id to address one stage. LLM stages without LoRA are never
called; other stages (diffusion) keep their own LoRA handling and are always
included.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from vllm.lora.request import LoRARequest

from vllm_omni.engine.omni_engine_base import StageRuntimeInfo
from vllm_omni.entrypoints.async_omni import AsyncOmni

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _stage(model_stage: str, lora: bool) -> SimpleNamespace:
    return SimpleNamespace(
        lora_config=SimpleNamespace(max_lora_rank=16) if lora else None,
        model_config=SimpleNamespace(model_stage=model_stage),
    )


class _Engine:
    """Records control RPCs; each stage answers from its own adapter table."""

    def __init__(self, stages: list[tuple[str, bool, str]]) -> None:
        self.stage_vllm_configs = [_stage(name, lora) for name, lora, _ in stages]
        self.stage_metadata = [
            StageRuntimeInfo(final_output=False, final_output_type=None, stage_type=stage_type)
            for _, _, stage_type in stages
        ]
        self.loaded: dict[int, set[int]] = {i: set() for i in range(len(stages))}
        self.calls: list[tuple[str, int]] = []

    async def collective_rpc_async(self, method, timeout=None, args=(), kwargs=None, stage_ids=None):
        assert stage_ids is not None and len(stage_ids) == 1, stage_ids
        (stage_id,) = stage_ids
        self.calls.append((method, stage_id))
        loaded = self.loaded[stage_id]
        if method == "add_lora":
            loaded.add(args[0].lora_int_id)
            return [True]
        if method == "remove_lora":
            present = args[0] in loaded
            loaded.discard(args[0])
            return [present]
        if method == "list_loras":
            return [set(loaded)]
        if method == "pin_lora":
            if args[0] not in loaded:
                raise ValueError(f"Pinning failed. LoRA {args[0]} is not registered.")
            return [True]
        raise AssertionError(method)


_QWEN3_OMNI = [("thinker", True, "llm"), ("talker", True, "llm"), ("code2wav", False, "llm")]


def _omni(stages=_QWEN3_OMNI) -> tuple[AsyncOmni, _Engine]:
    omni = object.__new__(AsyncOmni)
    omni.engine = _Engine(stages)
    return omni, omni.engine


def _adapter(tmp_path: Path, name: str, int_id: int, *prefixes: str) -> LoRARequest:
    adapter_dir = tmp_path / name
    adapter_dir.mkdir()
    save_file(
        {f"base_model.model.{p}.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(2, 2) for p in prefixes},
        adapter_dir / "adapter_model.safetensors",
    )
    return LoRARequest(name, int_id, str(adapter_dir))


@pytest.mark.asyncio
async def test_add_lora_loads_a_voice_adapter_into_the_talker_only(tmp_path: Path) -> None:
    omni, engine = _omni()

    assert await omni.add_lora(_adapter(tmp_path, "voice", 7, "talker")) is True

    assert engine.calls == [("add_lora", 1)]


@pytest.mark.asyncio
async def test_add_lora_loads_a_full_model_adapter_into_each_of_its_stages(tmp_path: Path) -> None:
    omni, engine = _omni()

    assert await omni.add_lora(_adapter(tmp_path, "full", 8, "thinker", "talker")) is True

    assert engine.calls == [("add_lora", 0), ("add_lora", 1)]


@pytest.mark.asyncio
async def test_add_lora_with_a_stage_id_loads_into_that_stage(tmp_path: Path) -> None:
    omni, engine = _omni()

    assert await omni.add_lora(_adapter(tmp_path, "full", 8, "thinker", "talker"), stage_id=1) is True

    assert engine.calls == [("add_lora", 1)]


@pytest.mark.asyncio
async def test_add_lora_rejects_a_stage_without_lora(tmp_path: Path) -> None:
    omni, engine = _omni()

    with pytest.raises(ValueError, match="stage 2 does not have LoRA enabled"):
        await omni.add_lora(_adapter(tmp_path, "voice", 7, "talker"), stage_id=2)
    with pytest.raises(ValueError, match="no stage 5"):
        await omni.add_lora(_adapter(tmp_path, "voice2", 9, "talker"), stage_id=5)

    assert engine.calls == []


@pytest.mark.asyncio
async def test_remove_list_and_pin_reach_the_stages_with_lora(tmp_path: Path) -> None:
    omni, engine = _omni()
    await omni.add_lora(_adapter(tmp_path, "voice", 7, "talker"))
    await omni.add_lora(_adapter(tmp_path, "rl", 3, "thinker"))
    engine.calls.clear()

    assert await omni.list_loras() == [3, 7]
    assert await omni.list_loras(stage_id=1) == [7]
    # Pinning goes where the adapter is loaded.
    assert await omni.pin_lora(7) is True
    assert ("pin_lora", 0) not in engine.calls and ("pin_lora", 1) in engine.calls
    assert await omni.pin_lora(99) is False
    # Removed from the talker; the thinker never had it.
    assert await omni.remove_lora(7) is True
    assert await omni.remove_lora(7) is False
    # The code2wav stage has no LoRA and is never called.
    assert all(stage_id != 2 for _, stage_id in engine.calls)


@pytest.mark.asyncio
async def test_non_llm_stages_keep_receiving_lora_calls(tmp_path: Path) -> None:
    omni, engine = _omni([("thinker", False, "llm"), ("dit", False, "diffusion")])

    assert await omni.add_lora(LoRARequest("style", 4, str(tmp_path / "style"))) is True
    assert await omni.list_loras() == [4]

    assert engine.calls == [("add_lora", 1), ("list_loras", 1)]


@pytest.mark.asyncio
async def test_add_lora_that_fails_on_one_stage_is_removed_from_the_others(tmp_path: Path) -> None:
    omni, engine = _omni()
    answer = engine.collective_rpc_async

    async def talker_rejects(method, timeout=None, args=(), kwargs=None, stage_ids=None):
        if method == "add_lora" and stage_ids == [1]:
            engine.calls.append((method, 1))
            return [False]
        return await answer(method, timeout=timeout, args=args, kwargs=kwargs, stage_ids=stage_ids)

    engine.collective_rpc_async = talker_rejects

    assert await omni.add_lora(_adapter(tmp_path, "full", 8, "thinker", "talker")) is False

    assert engine.calls == [("add_lora", 0), ("add_lora", 1), ("remove_lora", 0)]
    assert engine.loaded[0] == set()
    assert await omni.list_loras() == []


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"supported": False, "error": "administrative mutation is disabled while weights are shared"}, False),
        ({"error": "boom"}, False),
        ([True, {"supported": False, "error": "replica 1 is not attached"}], False),
        ([True], True),
        (True, True),
        (False, False),
    ],
)
def test_an_rpc_error_reply_counts_as_failure(result, expected: bool) -> None:
    assert AsyncOmni._coerce_stage_bool(result) is expected
