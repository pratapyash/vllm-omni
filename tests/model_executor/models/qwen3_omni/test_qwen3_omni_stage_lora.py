# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""LoRA on the Qwen3-Omni stages.

The staged wrapper is built through its real constructor with a tiny thinker
made of vLLM layers, then handed to vLLM's own LoRA runner path
(supports_lora check, worker manager, model manager) on CPU. Adapters are
written by PEFT against an HF-shaped module tree, so their keys are the real
checkpoint names (base_model.model.thinker.model.layers.N.*).

vLLM 0.34 builds MoE experts through a factory that needs a GPU, so the
expert adapters are checked at the loading step: the wrapper's key mapping
and vLLM's 3-D expert LoRA weight stacking.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig as PeftLoraConfig
from peft import get_peft_model
from safetensors.torch import load_file
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.lora import LoRAConfig
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA
from vllm.lora.lora_model import LoRAModel
from vllm.lora.model_manager import LoRAModelManager
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.request import LoRARequest
from vllm.lora.utils import parse_fine_tuned_lora_name
from vllm.model_executor.models.interfaces import supports_lora
from vllm.model_executor.models.registry import _ModelInfo
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin

from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_omni.talker_voice_adapter import convert_talker_voice_adapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _cpu_punica_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests run the LoRA layers on CPU tensors. On a CUDA machine vLLM
    would pick its GPU punica kernels, which have no CPU implementation."""
    from vllm.platforms import current_platform

    monkeypatch.setattr(
        current_platform, "get_punica_wrapper", lambda: "vllm.lora.punica_wrapper.punica_cpu.PunicaWrapperCPU"
    )


_HIDDEN = 32
_HEADS = 4
_KV_HEADS = 2
_HEAD_DIM = 8
_EXPERTS = 4
_MOE_INTERMEDIATE = 16
_VOCAB = 64
_RANK = 8
_LAYER = "thinker.language_model.model.layers.0"
_TALKER_LAYER = "talker.language_model.model.layers.0"
_SHARED_INTERMEDIATE = 24
_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")


# ---------------------------------------------------------------------------
# Stage construction
# ---------------------------------------------------------------------------


class _StubStage(nn.Module):
    """Stands in for the model a stage builds through init_vllm_registered_model."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.make_empty_intermediate_tensors = lambda *args, **kwargs: None
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        self.language_model.model.start_layer = 0


def _vllm_config(stage: str, lora_config: LoRAConfig | None = None) -> SimpleNamespace:
    hf_config = SimpleNamespace(
        architectures=["Qwen3OmniMoeForConditionalGeneration"],
        thinker_config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=_HIDDEN), image_token_id=5),
        talker_config=SimpleNamespace(
            accept_hidden_layer=24,
            code_predictor_config=SimpleNamespace(vocab_size=_VOCAB, num_code_groups=2),
        ),
        code2wav_config=SimpleNamespace(),
        tts_bos_token_id=1,
        tts_eos_token_id=2,
        tts_pad_token_id=3,
    )
    model_config = SimpleNamespace(hf_config=hf_config, multimodal_config=SimpleNamespace(), model_stage=stage)
    return SimpleNamespace(
        model_config=model_config,
        with_hf_config=lambda *args, **kwargs: None,
        speculative_config=None,
        lora_config=lora_config,
    )


def _build(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    child: nn.Module | None = None,
    lora_config: LoRAConfig | None = None,
) -> Qwen3OmniMoeForConditionalGeneration:
    child = child if child is not None else _StubStage()
    monkeypatch.setattr(qwen3_omni, "init_vllm_registered_model", lambda **kwargs: child)
    # Talker-stage helpers that need the real checkpoint config.
    monkeypatch.setattr(
        Qwen3OmniMoeForConditionalGeneration, "_build_first_frame_decoder", staticmethod(lambda *a: None)
    )
    monkeypatch.setattr(Qwen3OmniMoeForConditionalGeneration, "_init_special_tokens_embeddings", lambda self: set())
    monkeypatch.setattr(Qwen3OmniMoeForConditionalGeneration, "_get_talker_suppressed_tokens", lambda self: [])
    return Qwen3OmniMoeForConditionalGeneration(vllm_config=_vllm_config(stage, lora_config))


def test_class_advertises_lora_for_config_validation() -> None:
    # vLLM's LoRAConfig.verify_with_model_config reads this registry flag.
    assert _ModelInfo.from_model_cls(Qwen3OmniMoeForConditionalGeneration).supports_lora is True
    assert supports_lora(Qwen3OmniMoeForConditionalGeneration)


def test_thinker_stage_lora_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build(monkeypatch, "thinker")

    assert supports_lora(model)
    assert model.is_3d_moe_weight is True
    assert model.is_non_gated_moe is False
    assert model.lora_manager is None
    assert model.embedding_modules == {"embed_tokens": "input_embeddings", "lm_head": "output_embeddings"}

    mm_mapping = model.get_mm_mapping()
    assert mm_mapping.language_model == ["thinker.language_model"]
    assert mm_mapping.connector == ["thinker.visual.merger."]
    assert mm_mapping.tower_model == ["thinker.visual.", "thinker.audio_tower."]
    assert model.supports_tower_connector_lora is False


def test_code2wav_stage_does_not_support_lora(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build(monkeypatch, "code2wav")

    assert not supports_lora(model)
    with pytest.raises(ValueError, match="does not support LoRA"):
        object.__new__(LoRAModelRunnerMixin).load_lora_model(model, model.vllm_config, torch.device("cpu"))


def test_lora_config_on_the_code2wav_stage_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="the code2wav stage has a LoRA config"):
        _build(monkeypatch, "code2wav", lora_config=LoRAConfig(max_lora_rank=_RANK))


@pytest.mark.parametrize(
    ("checkpoint_name", "module_name"),
    [
        (f"thinker.model.layers.7.self_attn.{proj}", f"thinker.language_model.model.layers.7.self_attn.{proj}")
        for proj in _ATTENTION
    ]
    + [
        ("thinker.model.layers.7.mlp.gate", "thinker.language_model.model.layers.7.mlp.gate"),
        # Fused 3-D experts (PEFT target_parameters); vLLM folds the
        # experts.base_layer keys PEFT also writes into this module when it
        # stacks the weights (test_fused_expert_adapter_stacks_into_the_thinker_experts).
        ("thinker.model.layers.7.mlp.experts", "thinker.language_model.model.layers.7.mlp.experts"),
        # Per-expert 2-D experts.
        (
            "thinker.model.layers.7.mlp.experts.3.gate_proj",
            "thinker.language_model.model.layers.7.mlp.experts.3.gate_proj",
        ),
        ("thinker.model.embed_tokens", "thinker.language_model.model.embed_tokens"),
        ("thinker.lm_head", "thinker.language_model.lm_head"),
        # Towers keep their names.
        ("thinker.audio_tower.layers.0.self_attn.q_proj", "thinker.audio_tower.layers.0.self_attn.q_proj"),
        # Talker LM.
        ("talker.model.layers.3.self_attn.q_proj", "talker.language_model.model.layers.3.self_attn.q_proj"),
        (
            "talker.model.layers.3.mlp.shared_expert.up_proj",
            "talker.language_model.model.layers.3.mlp.shared_expert.up_proj",
        ),
        ("talker.model.layers.3.mlp.shared_expert_gate", "talker.language_model.model.layers.3.mlp.shared_expert_gate"),
        ("talker.model.layers.3.mlp.experts", "talker.language_model.model.layers.3.mlp.experts"),
        ("talker.model.layers.3.mlp.gate", "talker.language_model.model.layers.3.mlp.gate"),
        (
            "talker.model.layers.3.mlp.experts.5.down_proj",
            "talker.language_model.model.layers.3.mlp.experts.5.down_proj",
        ),
    ],
)
def test_adapter_key_mapping(checkpoint_name: str, module_name: str) -> None:
    mapper = Qwen3OmniMoeForConditionalGeneration.hf_to_vllm_mapper.get_rename_mapper()
    parsed, is_lora_a = parse_fine_tuned_lora_name(f"base_model.model.{checkpoint_name}.lora_A.weight", mapper)
    assert (parsed, is_lora_a) == (module_name, True)


# ---------------------------------------------------------------------------
# vLLM LoRA runner path on CPU
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _dist(tmp_path_factory: pytest.TempPathFactory):
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_file = tmp_path_factory.mktemp("dist") / "init"
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{init_file}",
            backend="gloo",
        )
        initialize_model_parallel()
        yield
    cleanup_dist_env_and_memory()


def _tiny_thinker() -> nn.Module:
    """Module tree of the thinker stage: the Qwen3-MoE LM under language_model, plus a tower.

    Same module names as the real thinker; the MoE experts are left out (see
    the module docstring).
    """
    from vllm.model_executor.layers.fused_moe import GateLinear
    from vllm.model_executor.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = QKVParallelLinear(_HIDDEN, _HEAD_DIM, _HEADS, _KV_HEADS, bias=False)
    layer.self_attn.o_proj = RowParallelLinear(_HEADS * _HEAD_DIM, _HIDDEN, bias=False)
    layer.mlp = nn.Module()
    layer.mlp.gate = GateLinear(_HIDDEN, _EXPERTS, bias=False)

    thinker = _StubStage()
    thinker.language_model.model.embed_tokens = VocabParallelEmbedding(_VOCAB, _HIDDEN)
    thinker.language_model.model.layers = nn.ModuleList([layer])
    thinker.language_model.lm_head = ParallelLMHead(_VOCAB, _HIDDEN)
    thinker.language_model.logits_processor = LogitsProcessor(_VOCAB)
    tower_layer = nn.Module()
    tower_layer.self_attn = nn.Module()
    tower_layer.self_attn.q_proj = ReplicatedLinear(_HIDDEN, _HIDDEN, bias=False)
    thinker.audio_tower = nn.Module()
    thinker.audio_tower.layers = nn.ModuleList([tower_layer])

    generator = torch.Generator().manual_seed(0)
    for module in thinker.modules():
        for param in module.parameters(recurse=False):
            param.data.copy_(torch.randn(param.shape, generator=generator))
        if getattr(module, "quant_method", None) is not None:
            module.quant_method.process_weights_after_loading(module)
    return thinker


class _HFRouter(nn.Module):
    """transformers 5 keeps the Qwen3-Omni router as a bare weight, not an nn.Linear."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(_EXPERTS, _HIDDEN))


class _HFExperts(nn.Module):
    """transformers 5 fuses the experts into 3-D parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(_EXPERTS, 2 * _MOE_INTERMEDIATE, _HIDDEN))
        self.down_proj = nn.Parameter(torch.zeros(_EXPERTS, _HIDDEN, _MOE_INTERMEDIATE))


class _HFLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(_HIDDEN, _HEADS * _HEAD_DIM, bias=False)
        self.self_attn.k_proj = nn.Linear(_HIDDEN, _KV_HEADS * _HEAD_DIM, bias=False)
        self.self_attn.v_proj = nn.Linear(_HIDDEN, _KV_HEADS * _HEAD_DIM, bias=False)
        self.self_attn.o_proj = nn.Linear(_HEADS * _HEAD_DIM, _HIDDEN, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = _HFRouter()
        self.mlp.experts = _HFExperts()


class _HFCheckpoint(nn.Module):
    """HF-shaped tree: <root>.model.layers.0.*, <root>.model.embed_tokens, <root>.lm_head."""

    def __init__(self, root: str | None, name_or_path: str) -> None:
        super().__init__()
        holder = nn.Module()
        holder.model = nn.Module()
        holder.model.layers = nn.ModuleList([_HFLayer()])
        holder.model.embed_tokens = nn.Embedding(_VOCAB, _HIDDEN)
        holder.lm_head = nn.Linear(_HIDDEN, _VOCAB, bias=False)
        if root is None:
            self.model = holder.model
            self.lm_head = holder.lm_head
        else:
            setattr(self, root, holder)
        self.name_or_path = name_or_path
        self.config = {"model_type": "qwen3_omni_moe"}

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


# Every Thinker LM component a standard LoRA setup targets, minus the experts.
_DENSE_MODULES = [*_ATTENTION, "embed_tokens", "lm_head"]
_ROUTER_PARAMETERS = ["mlp.gate.weight"]
_EXPERT_PARAMETERS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


def _save_adapter(
    tmp_path: Path,
    name: str,
    root: str | None,
    *,
    target_modules: list[str],
    target_parameters: list[str],
    zero: bool = False,
) -> Path:
    base_dir = tmp_path / f"{name}-base"
    base_dir.mkdir()
    peft_model = get_peft_model(
        _HFCheckpoint(root, str(base_dir)),
        PeftLoraConfig(
            r=_RANK,
            lora_alpha=_RANK,
            target_modules=target_modules,
            target_parameters=target_parameters,
        ),
    )
    if not zero:
        generator = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for param_name, param in peft_model.named_parameters():
                if "lora_" in param_name:
                    param.copy_(torch.randn(param.shape, generator=generator))
    adapter_dir = tmp_path / name
    peft_model.save_pretrained(adapter_dir)
    return adapter_dir


def _save_dense_adapter(tmp_path: Path, name: str, root: str | None = "thinker", *, zero: bool = False) -> Path:
    return _save_adapter(
        tmp_path,
        name,
        root,
        target_modules=_DENSE_MODULES,
        target_parameters=_ROUTER_PARAMETERS,
        zero=zero,
    )


def _runner_vllm_config(lora_config: LoRAConfig) -> SimpleNamespace:
    """The fields vLLM's LoRA worker and model managers read."""
    return SimpleNamespace(
        lora_config=lora_config,
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        model_config=SimpleNamespace(
            get_vocab_size=lambda: _VOCAB,
            hf_config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(max_position_embeddings=128)),
            is_encoder_decoder=False,
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
    )


@pytest.fixture
def lora_runner(_dist, monkeypatch: pytest.MonkeyPatch):
    # CPU harness: no pinned host memory.
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    lora_config = LoRAConfig(max_lora_rank=_RANK, max_loras=2, max_cpu_loras=4, lora_dtype=torch.float32)
    model = _build(monkeypatch, "thinker", child=_tiny_thinker(), lora_config=lora_config)
    runner = object.__new__(LoRAModelRunnerMixin)
    assert runner.load_lora_model(model, _runner_vllm_config(lora_config), torch.device("cpu")) is model
    return runner, model


def _tensors(adapter_dir: Path) -> dict[str, torch.Tensor]:
    return load_file(adapter_dir / "adapter_model.safetensors")


def test_lora_manager_wraps_only_the_thinker_language_model(lora_runner) -> None:
    runner, model = lora_runner
    manager = runner.lora_manager._adapter_manager

    assert model.lora_manager is manager
    assert set(manager.modules) == {
        f"{_LAYER}.self_attn.qkv_proj",
        f"{_LAYER}.self_attn.o_proj",
        f"{_LAYER}.mlp.gate",
        "thinker.language_model.model.embed_tokens",
        "thinker.language_model.lm_head",
    }
    tower_q_proj = model.thinker.audio_tower.layers[0].self_attn.q_proj
    assert type(tower_q_proj).__name__ == "ReplicatedLinear"
    assert type(model.thinker.language_model.logits_processor).__name__ == "LogitsProcessorWithLoRA"


def test_peft_keys_reach_every_dense_component(lora_runner, tmp_path: Path) -> None:
    runner, _ = lora_runner
    adapter_dir = _save_dense_adapter(tmp_path, "keys")

    lora_model = runner.lora_manager._load_adapter(LoRARequest("keys", 3, str(adapter_dir)))

    assert set(lora_model.loras) == {f"{_LAYER}.self_attn.{proj}" for proj in _ATTENTION} | {
        f"{_LAYER}.mlp.gate",
        "thinker.language_model.model.embed_tokens",
        "thinker.language_model.lm_head",
    }
    assert all(lora.rank == _RANK for lora in lora_model.loras.values())


def _linear_delta(tensors: dict[str, torch.Tensor], key: str, inputs: torch.Tensor) -> torch.Tensor:
    return (
        inputs @ tensors[f"base_model.model.{key}.lora_A.weight"].T @ tensors[f"base_model.model.{key}.lora_B.weight"].T
    )


@pytest.mark.parametrize(
    ("module", "keys", "in_features"),
    [
        (
            "self_attn.qkv_proj",
            [f"thinker.model.layers.0.self_attn.{proj}" for proj in ("q_proj", "k_proj", "v_proj")],
            _HIDDEN,
        ),
        ("self_attn.o_proj", ["thinker.model.layers.0.self_attn.o_proj"], _HEADS * _HEAD_DIM),
        ("mlp.gate", ["thinker.model.layers.0.mlp.gate"], _HIDDEN),
    ],
)
def test_adapter_delta_on_attention_and_router(
    lora_runner, tmp_path: Path, module: str, keys: list[str], in_features: int
) -> None:
    runner, model = lora_runner
    adapter_dir = _save_dense_adapter(tmp_path, "thinker")
    request = LoRARequest("thinker", 1, str(adapter_dir))
    layer = model.thinker.language_model.model.layers[0].get_submodule(module)
    inputs = torch.randn(3, in_features, generator=torch.Generator().manual_seed(5))
    base = layer.base_layer(inputs)[0]

    # Rows 0 and 2 use the adapter, row 1 is a base request in the same batch.
    runner._set_active_loras((1, 0, 1), (1, 0, 1), {request})
    output = layer(inputs)[0]

    tensors = _tensors(adapter_dir)
    expected = torch.cat([_linear_delta(tensors, key, inputs) for key in keys], dim=-1)
    torch.testing.assert_close(output[[0, 2]] - base[[0, 2]], expected[[0, 2]], rtol=1e-4, atol=1e-4)
    assert torch.equal(output[1], base[1])
    assert expected.abs().max() > 1.0


def test_adapter_delta_on_lm_head(lora_runner, tmp_path: Path) -> None:
    runner, model = lora_runner
    adapter_dir = _save_dense_adapter(tmp_path, "thinker")
    request = LoRARequest("thinker", 1, str(adapter_dir))
    lm = model.thinker.language_model
    hidden = torch.randn(3, _HIDDEN, generator=torch.Generator().manual_seed(6))
    base = lm.logits_processor.base_layer(lm.lm_head, hidden)

    runner._set_active_loras((1, 0, 1), (1, 0, 1), {request})
    logits = lm.logits_processor(lm.lm_head, hidden)

    expected = _linear_delta(_tensors(adapter_dir), "thinker.lm_head", hidden)
    torch.testing.assert_close(logits[[0, 2], :_VOCAB] - base[[0, 2], :_VOCAB], expected[[0, 2]], rtol=1e-4, atol=1e-4)
    assert torch.equal(logits[1], base[1])
    assert expected.abs().max() > 1.0


def test_adapter_delta_on_embed_tokens(lora_runner, tmp_path: Path) -> None:
    runner, model = lora_runner
    adapter_dir = _save_dense_adapter(tmp_path, "thinker")
    request = LoRARequest("thinker", 1, str(adapter_dir))
    embed_tokens = model.thinker.language_model.model.embed_tokens
    token_ids = torch.tensor([3, 17, 42])
    base = embed_tokens.base_layer(token_ids)

    runner._set_active_loras((1, 0, 1), (1, 0, 1), {request})
    output = embed_tokens(token_ids)

    tensors = _tensors(adapter_dir)
    lora_a = tensors["base_model.model.thinker.model.embed_tokens.lora_embedding_A"]  # (rank, vocab)
    lora_b = tensors["base_model.model.thinker.model.embed_tokens.lora_embedding_B"]  # (hidden, rank)
    expected = lora_a.T[token_ids] @ lora_b.T
    torch.testing.assert_close(output[[0, 2]] - base[[0, 2]], expected[[0, 2]], rtol=1e-4, atol=1e-4)
    assert torch.equal(output[1], base[1])
    assert expected.abs().max() > 1.0


@pytest.mark.parametrize(
    "token_ids", [torch.tensor([3, 17]), torch.tensor([[3, 17, 42]])], ids=["per-request", "tts-1x3"]
)
def test_side_path_embeddings_leave_out_the_adapter(lora_runner, tmp_path: Path, token_ids: torch.Tensor) -> None:
    """Embeddings computed outside the main forward have rows of their own.

    The sampled-token handoff (one row per request), the shared tts BOS/EOS/PAD
    embeddings ([1, 3]) and the speculative payload are embedded with the
    forward batch's per-token adapter mapping still active, which does not
    describe their rows: an embed_tokens adapter there would add some other
    request's delta. They get the base embedding.
    """
    runner, model = lora_runner
    adapter_dir = _save_dense_adapter(tmp_path, "thinker")
    request = LoRARequest("thinker", 1, str(adapter_dir))
    embed_tokens = model.thinker.language_model.model.embed_tokens

    runner._set_active_loras((0, 1, 1), (0, 1, 1), {request})

    torch.testing.assert_close(model.embed_input_ids_without_lora(token_ids), embed_tokens.base_layer(token_ids))


def test_zero_adapter_leaves_the_output_unchanged(lora_runner, tmp_path: Path) -> None:
    runner, model = lora_runner
    request = LoRARequest("zero", 2, str(_save_dense_adapter(tmp_path, "zero", zero=True)))
    layer = model.thinker.language_model.model.layers[0]
    inputs = torch.randn(2, _HIDDEN, generator=torch.Generator().manual_seed(3))

    runner._set_active_loras((2, 2), (2, 2), {request})

    assert torch.equal(layer.self_attn.qkv_proj(inputs)[0], layer.self_attn.qkv_proj.base_layer(inputs)[0])
    assert torch.equal(layer.mlp.gate(inputs)[0], layer.mlp.gate.base_layer(inputs)[0])


def test_text_only_adapter_keys_apply_to_the_thinker_language_model(lora_runner, tmp_path: Path) -> None:
    """vLLM's text-only LoRA fallback: model.layers.* keys name the thinker LM."""
    runner, model = lora_runner
    thinker_dir = _save_dense_adapter(tmp_path, "thinker-keys", "thinker")
    text_dir = _save_dense_adapter(tmp_path, "text-keys", None)
    assert all(key.startswith(("base_model.model.model.", "base_model.model.lm_head.")) for key in _tensors(text_dir))
    requests = {LoRARequest("thinker-keys", 1, str(thinker_dir)), LoRARequest("text-keys", 2, str(text_dir))}
    qkv_proj = model.thinker.language_model.model.layers[0].self_attn.qkv_proj
    inputs = torch.randn(1, _HIDDEN, generator=torch.Generator().manual_seed(4)).expand(2, -1).contiguous()

    runner._set_active_loras((1, 2), (1, 2), requests)
    output = qkv_proj(inputs)[0]

    assert torch.equal(output[0], output[1])
    assert not torch.equal(output[1], qkv_proj.base_layer(inputs)[0][1])


# ---------------------------------------------------------------------------
# Expert adapters (loading step)
# ---------------------------------------------------------------------------


class _CpuFusedMoE3DWithLoRA(FusedMoE3DWithLoRA):
    """CPU harness for the real 3-D MoE LoRA weight methods."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.moe_config = SimpleNamespace(
            hidden_dim=_HIDDEN,
            num_local_experts=_EXPERTS,
            num_experts=_EXPERTS,
            intermediate_size_per_partition=_MOE_INTERMEDIATE,
            moe_parallel_config=SimpleNamespace(tp_size=1, tp_rank=0, ep_rank=0, use_ep=False),
        )
        self.device = torch.device("cpu")
        self.tp_size = 1
        self.tp_rank = 0
        self._w13_slices = 1
        self.enable_moe_shared_loras = False


def test_fused_expert_adapter_stacks_into_the_thinker_experts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    model = _build(monkeypatch, "thinker")
    adapter_dir = _save_adapter(tmp_path, "experts", "thinker", target_modules=[], target_parameters=_EXPERT_PARAMETERS)
    experts_module = f"{_LAYER}.mlp.experts"

    # As vLLM's worker manager loads it: the model's rename mapper.
    lora_model = LoRAModel.from_local_checkpoint(
        str(adapter_dir),
        {"experts"},
        peft_helper=PEFTHelper.from_local_dir(str(adapter_dir), max_position_embeddings=128),
        lora_model_id=1,
        device="cpu",
        dtype=torch.float32,
        weights_mapper=model.hf_to_vllm_mapper.get_rename_mapper(),
    )
    fused_moe = _CpuFusedMoE3DWithLoRA()
    fused_moe.create_lora_weights(
        max_loras=1,
        lora_config=LoRAConfig(max_lora_rank=_RANK, max_loras=1, lora_dtype=torch.float32),
        model_config=model.config,
    )
    manager = object.__new__(LoRAModelManager)
    manager.is_pooling_model = False
    manager._is_3d_moe_model = model.is_3d_moe_weight
    manager._stack_moe_lora_weights(lora_model, fused_moe, experts_module)

    expert_lora = lora_model.get_lora(experts_module)
    assert expert_lora is not None
    fused_moe.set_lora(0, expert_lora.lora_a, expert_lora.lora_b)
    for weights in (
        fused_moe.w13_lora_a_stacked[0],
        fused_moe.w13_lora_b_stacked[0],
        fused_moe.w2_lora_a_stacked[0],
        fused_moe.w2_lora_b_stacked[0],
    ):
        assert torch.count_nonzero(weights[0]) == weights[0].numel()


# ---------------------------------------------------------------------------
# Talker stage
# ---------------------------------------------------------------------------


def test_talker_stage_lora_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build(monkeypatch, "talker")

    assert supports_lora(model)
    assert model.is_3d_moe_weight is True
    assert model.lora_manager is None
    # The codec embedding and head are plain modules the talker also calls
    # outside its main forward; neither takes LoRA.
    assert model.embedding_modules == {}
    mm_mapping = model.get_mm_mapping()
    assert mm_mapping.language_model == ["talker.language_model"]
    assert mm_mapping.connector == []
    assert mm_mapping.tower_model == []


def _tiny_talker() -> nn.Module:
    """Module tree of the talker stage, with its side-path modules.

    text_projection runs in the talker preprocess and the code predictor in
    the MTP step, outside the forward vLLM's LoRA mapping is set for.
    """
    from vllm.model_executor.layers.fused_moe import GateLinear
    from vllm.model_executor.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP

    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = QKVParallelLinear(_HIDDEN, _HEAD_DIM, _HEADS, _KV_HEADS, bias=False)
    layer.self_attn.o_proj = RowParallelLinear(_HEADS * _HEAD_DIM, _HIDDEN, bias=False)
    layer.mlp = nn.Module()
    # Registration order as in vLLM's Qwen3MoeSparseMoeBlock.
    layer.mlp.gate = GateLinear(_HIDDEN, _EXPERTS, bias=False)
    layer.mlp.shared_expert_gate = ReplicatedLinear(_HIDDEN, 1, bias=False)
    layer.mlp.shared_expert = Qwen3MoeMLP(
        _HIDDEN, _SHARED_INTERMEDIATE, "silu", reduce_results=False, expert_gate=layer.mlp.shared_expert_gate
    )

    talker = _StubStage()
    talker.language_model.model.layers = nn.ModuleList([layer])
    talker.language_model.model.codec_embedding = nn.Embedding(_VOCAB, _HIDDEN)
    talker.codec_head = nn.Linear(_HIDDEN, _VOCAB, bias=False)
    talker.text_projection = nn.Module()
    talker.text_projection.linear_fc1 = nn.Linear(_HIDDEN, _HIDDEN)
    predictor_layer = nn.Module()
    predictor_layer.self_attn = nn.Module()
    predictor_layer.self_attn.o_proj = RowParallelLinear(_HEADS * _HEAD_DIM, _HIDDEN, bias=False)
    talker.code_predictor = nn.Module()
    talker.code_predictor.model = nn.Module()
    talker.code_predictor.model.layers = nn.ModuleList([predictor_layer])

    generator = torch.Generator().manual_seed(7)
    for module in talker.modules():
        for param in module.parameters(recurse=False):
            param.data.copy_(torch.randn(param.shape, generator=generator))
        if getattr(module, "quant_method", None) is not None:
            module.quant_method.process_weights_after_loading(module)
    return talker


class _HFTalkerLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(_HIDDEN, _HEADS * _HEAD_DIM, bias=False)
        self.self_attn.k_proj = nn.Linear(_HIDDEN, _KV_HEADS * _HEAD_DIM, bias=False)
        self.self_attn.v_proj = nn.Linear(_HIDDEN, _KV_HEADS * _HEAD_DIM, bias=False)
        self.self_attn.o_proj = nn.Linear(_HEADS * _HEAD_DIM, _HIDDEN, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = _HFRouter()
        self.mlp.experts = _HFExperts()
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.gate_proj = nn.Linear(_HIDDEN, _SHARED_INTERMEDIATE, bias=False)
        self.mlp.shared_expert.up_proj = nn.Linear(_HIDDEN, _SHARED_INTERMEDIATE, bias=False)
        self.mlp.shared_expert.down_proj = nn.Linear(_SHARED_INTERMEDIATE, _HIDDEN, bias=False)
        self.mlp.shared_expert_gate = nn.Linear(_HIDDEN, 1, bias=False)


class _HFFullCheckpoint(nn.Module):
    """HF-shaped full Qwen3-Omni tree: thinker LM, talker LM and the talker's code predictor."""

    def __init__(self, name_or_path: str) -> None:
        super().__init__()
        self.thinker = nn.Module()
        self.thinker.model = nn.Module()
        self.thinker.model.layers = nn.ModuleList([_HFLayer()])
        self.talker = nn.Module()
        self.talker.model = nn.Module()
        self.talker.model.layers = nn.ModuleList([_HFTalkerLayer()])
        predictor_layer = nn.Module()
        predictor_layer.self_attn = nn.Module()
        predictor_layer.self_attn.o_proj = nn.Linear(_HEADS * _HEAD_DIM, _HIDDEN, bias=False)
        self.talker.code_predictor = nn.Module()
        self.talker.code_predictor.model = nn.Module()
        self.talker.code_predictor.model.layers = nn.ModuleList([predictor_layer])
        self.name_or_path = name_or_path
        self.config = {"model_type": "qwen3_omni_moe"}

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


def _save_full_adapter(tmp_path: Path, name: str, target_modules: list[str], target_parameters: list[str]) -> Path:
    """A standard all-linear adapter on the full checkpoint (thinker and talker keys in one file)."""
    base_dir = tmp_path / f"{name}-base"
    base_dir.mkdir()
    peft_model = get_peft_model(
        _HFFullCheckpoint(str(base_dir)),
        PeftLoraConfig(r=_RANK, lora_alpha=_RANK, target_modules=target_modules, target_parameters=target_parameters),
    )
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for param_name, param in peft_model.named_parameters():
            if "lora_" in param_name:
                param.copy_(torch.randn(param.shape, generator=generator))
    adapter_dir = tmp_path / name
    peft_model.save_pretrained(adapter_dir)
    return adapter_dir


_ALL_LINEAR = [*_ATTENTION, "gate_proj", "up_proj", "down_proj", "shared_expert_gate"]


@pytest.fixture
def talker_runner(_dist, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    lora_config = LoRAConfig(max_lora_rank=_RANK, max_loras=2, max_cpu_loras=4, lora_dtype=torch.float32)
    model = _build(monkeypatch, "talker", child=_tiny_talker(), lora_config=lora_config)
    runner = object.__new__(LoRAModelRunnerMixin)
    assert runner.load_lora_model(model, _runner_vllm_config(lora_config), torch.device("cpu")) is model
    return runner, model


def test_lora_manager_wraps_only_the_talker_language_model(talker_runner) -> None:
    runner, model = talker_runner
    manager = runner.lora_manager._adapter_manager

    assert model.lora_manager is manager
    assert set(manager.modules) == {
        f"{_TALKER_LAYER}.self_attn.qkv_proj",
        f"{_TALKER_LAYER}.self_attn.o_proj",
        f"{_TALKER_LAYER}.mlp.gate",
        f"{_TALKER_LAYER}.mlp.shared_expert_gate",
        f"{_TALKER_LAYER}.mlp.shared_expert.gate_up_proj",
        f"{_TALKER_LAYER}.mlp.shared_expert.down_proj",
    }
    assert type(model.talker.text_projection.linear_fc1) is nn.Linear
    assert type(model.talker.code_predictor.model.layers[0].self_attn.o_proj).__name__ == "RowParallelLinear"


def test_full_checkpoint_adapter_loads_only_talker_keys_on_the_talker(talker_runner, tmp_path: Path) -> None:
    runner, _ = talker_runner
    adapter_dir = _save_full_adapter(tmp_path, "full", _ALL_LINEAR, _ROUTER_PARAMETERS)
    keys = set(_tensors(adapter_dir))
    assert any(".thinker." in key for key in keys)
    assert any(".code_predictor." in key for key in keys)

    lora_model = runner.lora_manager._load_adapter(LoRARequest("full", 3, str(adapter_dir)))

    assert set(lora_model.loras) == {f"{_TALKER_LAYER}.self_attn.{proj}" for proj in _ATTENTION} | {
        f"{_TALKER_LAYER}.mlp.gate",
        f"{_TALKER_LAYER}.mlp.shared_expert_gate",
        f"{_TALKER_LAYER}.mlp.shared_expert.gate_proj",
        f"{_TALKER_LAYER}.mlp.shared_expert.up_proj",
        f"{_TALKER_LAYER}.mlp.shared_expert.down_proj",
    }


def test_full_checkpoint_adapter_loads_only_thinker_keys_on_the_thinker(lora_runner, tmp_path: Path) -> None:
    runner, _ = lora_runner
    adapter_dir = _save_full_adapter(tmp_path, "full", [*_ATTENTION], _ROUTER_PARAMETERS)

    lora_model = runner.lora_manager._load_adapter(LoRARequest("full", 3, str(adapter_dir)))

    assert set(lora_model.loras) == {f"{_LAYER}.self_attn.{proj}" for proj in _ATTENTION} | {f"{_LAYER}.mlp.gate"}


_TALKER_HF = "talker.model.layers.0"


@pytest.mark.parametrize(
    ("module", "keys", "in_features"),
    [
        ("self_attn.qkv_proj", [f"{_TALKER_HF}.self_attn.{proj}" for proj in ("q_proj", "k_proj", "v_proj")], _HIDDEN),
        ("self_attn.o_proj", [f"{_TALKER_HF}.self_attn.o_proj"], _HEADS * _HEAD_DIM),
        (
            "mlp.shared_expert.gate_up_proj",
            [f"{_TALKER_HF}.mlp.shared_expert.{proj}" for proj in ("gate_proj", "up_proj")],
            _HIDDEN,
        ),
        ("mlp.shared_expert.down_proj", [f"{_TALKER_HF}.mlp.shared_expert.down_proj"], _SHARED_INTERMEDIATE),
        ("mlp.gate", [f"{_TALKER_HF}.mlp.gate"], _HIDDEN),
    ],
)
def test_talker_adapter_delta_on_attention_router_and_shared_expert(
    talker_runner, tmp_path: Path, module: str, keys: list[str], in_features: int
) -> None:
    runner, model = talker_runner
    adapter_dir = _save_full_adapter(tmp_path, "full", _ALL_LINEAR, _ROUTER_PARAMETERS)
    request = LoRARequest("full", 1, str(adapter_dir))
    layer = model.talker.language_model.model.layers[0].get_submodule(module)
    inputs = torch.randn(3, in_features, generator=torch.Generator().manual_seed(8))
    base = layer.base_layer(inputs)[0]

    # Rows 0 and 2 use the adapter, row 1 is a base request in the same batch.
    runner._set_active_loras((1, 0, 1), (1, 0, 1), {request})
    output = layer(inputs)[0]

    tensors = _tensors(adapter_dir)
    expected = torch.cat([_linear_delta(tensors, key, inputs) for key in keys], dim=-1)
    torch.testing.assert_close(output[[0, 2]] - base[[0, 2]], expected[[0, 2]], rtol=1e-4, atol=1e-4)
    assert torch.equal(output[1], base[1])
    assert expected.abs().max() > 0.1


def test_shared_expert_gate_adapter_reaches_the_shared_expert_forward(talker_runner, tmp_path: Path) -> None:
    """vLLM's Qwen3MoeMLP calls its gate through the expert_gate alias, not shared_expert_gate."""
    runner, model = talker_runner
    adapter_dir = _save_full_adapter(tmp_path, "gate-only", ["shared_expert_gate"], [])
    request = LoRARequest("gate-only", 1, str(adapter_dir))
    mlp = model.talker.language_model.model.layers[0].mlp
    inputs = torch.randn(1, _HIDDEN, generator=torch.Generator().manual_seed(10)).expand(2, -1).contiguous()

    runner._set_active_loras((1, 0), (1, 0), {request})
    output = mlp.shared_expert(inputs)

    # Row 1 is a base request: the gate-free MLP output times sigmoid(gate).
    gate_base = mlp.shared_expert_gate.base_layer(inputs)[0]
    delta = _linear_delta(_tensors(adapter_dir), "talker.model.layers.0.mlp.shared_expert_gate", inputs)
    ungated = output[1] / torch.sigmoid(gate_base[1])
    torch.testing.assert_close(output[0], ungated * torch.sigmoid(gate_base[0] + delta[0]), rtol=1e-4, atol=1e-4)
    assert delta.abs().max() > 0.1


def test_fused_expert_adapter_stacks_into_the_talker_experts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A full-checkpoint expert adapter: the talker stage loads and stacks only its own experts."""
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    model = _build(monkeypatch, "talker")
    adapter_dir = _save_full_adapter(tmp_path, "experts", [], _EXPERT_PARAMETERS)
    assert any(".thinker.model.layers.0.mlp.experts." in key for key in _tensors(adapter_dir))
    experts_module = f"{_TALKER_LAYER}.mlp.experts"

    lora_model = LoRAModel.from_local_checkpoint(
        str(adapter_dir),
        {"experts"},
        peft_helper=PEFTHelper.from_local_dir(str(adapter_dir), max_position_embeddings=128),
        lora_model_id=1,
        device="cpu",
        dtype=torch.float32,
        weights_mapper=model.hf_to_vllm_mapper.get_rename_mapper(),
        skip_prefixes=model.lora_skip_prefixes,
    )
    assert {name.rsplit(".base_layer", 1)[0] for name in lora_model.loras} == {experts_module}

    fused_moe = _CpuFusedMoE3DWithLoRA()
    fused_moe.create_lora_weights(
        max_loras=1,
        lora_config=LoRAConfig(max_lora_rank=_RANK, max_loras=1, lora_dtype=torch.float32),
        model_config=model.config,
    )
    manager = object.__new__(LoRAModelManager)
    manager.is_pooling_model = False
    manager._is_3d_moe_model = model.is_3d_moe_weight
    manager._stack_moe_lora_weights(lora_model, fused_moe, experts_module)

    expert_lora = lora_model.get_lora(experts_module)
    assert expert_lora is not None
    fused_moe.set_lora(0, expert_lora.lora_a, expert_lora.lora_b)
    for weights in (
        fused_moe.w13_lora_a_stacked[0],
        fused_moe.w13_lora_b_stacked[0],
        fused_moe.w2_lora_a_stacked[0],
        fused_moe.w2_lora_b_stacked[0],
    ):
        assert torch.count_nonzero(weights[0]) == weights[0].numel()


# ---------------------------------------------------------------------------
# Trained Talker voices (adapter/adapters.pt) served per request
# ---------------------------------------------------------------------------
# The voice trainer saves the Talker attention LoRA as a bare list of (A, B)
# pairs, layer-major in q, k, v, o order, with lora_rank and lora_alpha beside
# it; merged it is W += (alpha / rank) * B @ A. The converter names the pairs as
# PEFT keys so the talker stage serves the voice per request.

_VOICE_SHAPES = (  # (in, out) of q, k, v, o
    (_HIDDEN, _HEADS * _HEAD_DIM),
    (_HIDDEN, _KV_HEADS * _HEAD_DIM),
    (_HIDDEN, _KV_HEADS * _HEAD_DIM),
    (_HEADS * _HEAD_DIM, _HIDDEN),
)


def _trained(tmp_path: Path, *, layers: int = 1, rank: int = 4, alpha: int = 8, **overrides) -> Path:
    generator = torch.Generator().manual_seed(3)
    pairs = [
        (torch.randn(rank, fan_in, generator=generator), torch.randn(fan_out, rank, generator=generator))
        for _ in range(layers)
        for fan_in, fan_out in _VOICE_SHAPES
    ]
    saved = {"scope": "row+attn_lora", "lora_rank": rank, "lora_alpha": alpha, "counts": {}, "lora": pairs}
    saved.update(overrides)
    source = tmp_path / "voice"
    (source / "adapter").mkdir(parents=True)
    torch.save(saved, source / "adapter" / "adapters.pt")
    return source


def test_pairs_become_peft_keys_on_the_talker_attention(tmp_path: Path) -> None:
    out = convert_talker_voice_adapter(_trained(tmp_path, layers=2), tmp_path / "peft")

    config = json.loads((out / "adapter_config.json").read_text())
    assert (config["peft_type"], config["r"], config["lora_alpha"]) == ("LORA", 4, 8)
    assert sorted(config["target_modules"]) == sorted(_ATTENTION)
    tensors = load_file(out / "adapter_model.safetensors")
    assert set(tensors) == {
        f"base_model.model.talker.model.layers.{layer}.self_attn.{proj}.lora_{part}.weight"
        for layer in range(2)
        for proj in _ATTENTION
        for part in "AB"
    }
    pairs = torch.load(tmp_path / "voice" / "adapter" / "adapters.pt", weights_only=True)["lora"]
    a, b = pairs[4 + 2]  # layer 1, v_proj
    assert torch.equal(tensors["base_model.model.talker.model.layers.1.self_attn.v_proj.lora_A.weight"], a)
    assert torch.equal(tensors["base_model.model.talker.model.layers.1.self_attn.v_proj.lora_B.weight"], b)


def test_the_adapters_file_itself_is_accepted(tmp_path: Path) -> None:
    source = _trained(tmp_path) / "adapter" / "adapters.pt"

    out = convert_talker_voice_adapter(source, tmp_path / "peft")

    assert (out / "adapter_model.safetensors").exists()


def test_converted_voice_reproduces_the_merge_on_the_talker(talker_runner, tmp_path: Path) -> None:
    """Per request, the talker applies (alpha / rank) * B @ A: what the merged checkpoint holds."""
    runner, model = talker_runner
    source = _trained(tmp_path)
    request = LoRARequest("voice", 1, str(convert_talker_voice_adapter(source, tmp_path / "peft")))
    pairs = torch.load(source / "adapter" / "adapters.pt", weights_only=True)["lora"]
    scale = 8 / 4
    attn = model.talker.language_model.model.layers[0].self_attn
    hidden = torch.randn(2, _HIDDEN, generator=torch.Generator().manual_seed(4))
    heads = torch.randn(2, _HEADS * _HEAD_DIM, generator=torch.Generator().manual_seed(5))

    # Row 0 speaks in the voice, row 1 is a preset request in the same batch.
    runner._set_active_loras((1, 0), (1, 0), {request})
    qkv, qkv_base = attn.qkv_proj(hidden)[0], attn.qkv_proj.base_layer(hidden)[0]
    o, o_base = attn.o_proj(heads)[0], attn.o_proj.base_layer(heads)[0]

    merged_qkv = torch.cat([scale * hidden @ (b @ a).T for a, b in pairs[:3]], dim=-1)
    merged_o = scale * heads @ (pairs[3][1] @ pairs[3][0]).T
    torch.testing.assert_close(qkv[0] - qkv_base[0], merged_qkv[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(o[0] - o_base[0], merged_o[0], rtol=1e-4, atol=1e-4)
    assert torch.equal(qkv[1], qkv_base[1]) and torch.equal(o[1], o_base[1])


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        pytest.param({"lora": []}, "no attention LoRA", id="row-only"),
        pytest.param({"scope": "row"}, "no attention LoRA", id="row-scope"),
        pytest.param({"lora_rank": 8}, "rank 4, but lora_rank is 8", id="rank"),
    ],
)
def test_malformed_adapters_are_rejected(tmp_path: Path, overrides: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        convert_talker_voice_adapter(_trained(tmp_path, **overrides), tmp_path / "peft")


def test_pair_count_must_be_a_multiple_of_four(tmp_path: Path) -> None:
    source = _trained(tmp_path)
    path = source / "adapter" / "adapters.pt"
    saved = torch.load(path, weights_only=True)
    saved["lora"] = saved["lora"][:3]
    torch.save(saved, path)

    with pytest.raises(ValueError, match="multiple of 4"):
        convert_talker_voice_adapter(source, tmp_path / "peft")


def test_projection_shapes_must_match_q_k_v_o(tmp_path: Path) -> None:
    source = _trained(tmp_path)
    path = source / "adapter" / "adapters.pt"
    saved = torch.load(path, weights_only=True)
    saved["lora"] = [saved["lora"][0], saved["lora"][3], saved["lora"][2], saved["lora"][1]]  # k and o swapped
    torch.save(saved, path)

    with pytest.raises(ValueError, match="layer 0"):
        convert_talker_voice_adapter(source, tmp_path / "peft")


class _MoERunnerStub(nn.Module):
    """vLLM's MoERunner keeps its own reference to the router and calls it inside the experts op."""

    def __init__(self, gate: nn.Module) -> None:
        super().__init__()
        self.gate = gate


class _ExpertsLoRAStub(nn.Module):
    """The expert LoRA wrapper vLLM puts at mlp.experts, with the runner as its base_layer."""

    def __init__(self, runner: nn.Module) -> None:
        super().__init__()
        self.base_layer = runner


@pytest.mark.parametrize("stage", ["thinker", "talker"])
def test_router_adapter_reaches_the_moe_runner(lora_runner, talker_runner, tmp_path: Path, stage: str) -> None:
    """The MoE runner computes router logits through its own reference to the gate.

    vLLM wraps mlp.experts before it visits the runner's alias of the gate, so
    the alias is set on the expert wrapper and the runner keeps the unwrapped
    gate: a router adapter loads and never applies (seen on GPU: a router-only
    thinker adapter left every greedy reply unchanged). The wrapper repoints
    the runner when the LoRA manager attaches.
    """
    runner, model = lora_runner if stage == "thinker" else talker_runner
    if stage == "thinker":
        adapter_dir = _save_dense_adapter(tmp_path, "router")
    else:
        adapter_dir = _save_full_adapter(tmp_path, "router", [], _ROUTER_PARAMETERS)
    mlp = getattr(model, stage).language_model.model.layers[0].mlp
    moe_runner = _MoERunnerStub(mlp.gate.base_layer)
    mlp.experts = _ExpertsLoRAStub(moe_runner)

    model.lora_manager = model.lora_manager  # the attach vLLM does after wrapping

    assert moe_runner.gate is mlp.gate
    inputs = torch.randn(2, _HIDDEN, generator=torch.Generator().manual_seed(12))
    runner._set_active_loras((1, 0), (1, 0), {LoRARequest("router", 1, str(adapter_dir))})
    logits = moe_runner.gate(inputs)[0]
    expected = _linear_delta(_tensors(adapter_dir), f"{stage}.model.layers.0.mlp.gate", inputs)
    base = mlp.gate.base_layer(inputs)[0]
    torch.testing.assert_close(logits[0] - base[0], expected[0], rtol=1e-4, atol=1e-4)
    assert torch.equal(logits[1], base[1])


def test_pairs_for_the_wrong_layer_count_are_rejected(tmp_path: Path) -> None:
    source = _trained(tmp_path, layers=2)

    with pytest.raises(ValueError, match="cover 2 layers, but the talker has 20"):
        convert_talker_voice_adapter(source, tmp_path / "peft", num_layers=20)
    assert (convert_talker_voice_adapter(source, tmp_path / "ok", num_layers=2) / "adapter_model.safetensors").exists()
