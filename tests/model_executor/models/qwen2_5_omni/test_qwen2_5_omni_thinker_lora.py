# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""LoRA on the Qwen2.5-Omni thinker and talker stages.

The staged wrapper is built through its real constructor with a tiny thinker
made of vLLM linear layers, then handed to vLLM's own LoRA runner path
(supports_lora check, worker manager, model manager) on CPU. Adapters are
written by PEFT against an HF-shaped module tree, so their keys are the real
checkpoint names (base_model.model.thinker.model.layers.N.*).
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig as PeftLoraConfig
from peft import get_peft_model
from safetensors.torch import load_file
from torch import nn
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniConfig
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.lora import LoRAConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.lora.request import LoRARequest
from vllm.lora.utils import parse_fine_tuned_lora_name
from vllm.model_executor.models.interfaces import supports_lora
from vllm.model_executor.models.registry import _ModelInfo
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin

from vllm_omni.model_executor.models.qwen2_5_omni import qwen2_5_omni
from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni import (
    TALKER_LORA_WEIGHTS_MAPPER,
    THINKER_LORA_WEIGHTS_MAPPER,
    Qwen2_5OmniForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_thinker import (
    Qwen2_5OmniThinkerForConditionalGeneration,
)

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
_INTERMEDIATE = 64
_RANK = 16
_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_LAYER = "thinker.language_model.model.layers.0"
_WRAPPED = {
    f"{_LAYER}.self_attn.qkv_proj",
    f"{_LAYER}.self_attn.o_proj",
    f"{_LAYER}.mlp.gate_up_proj",
    f"{_LAYER}.mlp.down_proj",
}


# ---------------------------------------------------------------------------
# Stage construction
# ---------------------------------------------------------------------------


class _StubChild(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.make_empty_intermediate_tensors = lambda: None

    def set_suppress_start_id(self, start_id: int) -> None:
        self.suppress_start_id = start_id


def _vllm_config(stage: str, lora_config: LoRAConfig | None = None) -> VllmConfig:
    hf_config = Qwen2_5OmniConfig()
    # The talker stage allocates a thinker-vocab embedding table.
    hf_config.thinker_config.text_config.vocab_size = 64
    hf_config.thinker_config.text_config.hidden_size = 2
    model_config = object.__new__(ModelConfig)
    model_config.hf_config = hf_config
    model_config.multimodal_config = MultiModalConfig()
    model_config.model_stage = stage
    config = object.__new__(VllmConfig)
    config.model_config = model_config
    config.lora_config = lora_config
    return config


def _build(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    child: nn.Module | None = None,
    lora_config: LoRAConfig | None = None,
) -> Qwen2_5OmniForConditionalGeneration:
    child = child if child is not None else _StubChild()
    monkeypatch.setattr(qwen2_5_omni, "init_vllm_registered_model", lambda **kwargs: child)
    monkeypatch.setattr(Qwen2_5OmniForConditionalGeneration, "_init_special_tokens_embeddings", lambda self: None)
    return Qwen2_5OmniForConditionalGeneration(vllm_config=_vllm_config(stage, lora_config))


def test_class_advertises_lora_for_config_validation() -> None:
    # vLLM's LoRAConfig.verify_with_model_config reads this registry flag.
    assert _ModelInfo.from_model_cls(Qwen2_5OmniForConditionalGeneration).supports_lora is True
    assert supports_lora(Qwen2_5OmniForConditionalGeneration)
    # Quantized loading applies a class-level mapper to every stage's quant
    # config; the LoRA mapper must stay off the class.
    assert getattr(Qwen2_5OmniForConditionalGeneration, "hf_to_vllm_mapper", None) is None


def test_packed_modules_mapping_matches_the_thinker() -> None:
    mapping = Qwen2_5OmniForConditionalGeneration.packed_modules_mapping
    assert mapping == Qwen2_5OmniThinkerForConditionalGeneration.packed_modules_mapping
    assert mapping["qkv_proj"] == ["q_proj", "k_proj", "v_proj"]
    assert mapping["gate_up_proj"] == ["gate_proj", "up_proj"]
    # A copy: vLLM hands this dict to the quant config by reference.
    assert mapping is not Qwen2_5OmniThinkerForConditionalGeneration.packed_modules_mapping


def test_thinker_and_talker_stages_support_lora(monkeypatch: pytest.MonkeyPatch) -> None:
    thinker = _build(monkeypatch, "thinker")
    talker = _build(monkeypatch, "talker")
    code2wav = _build(monkeypatch, "code2wav")

    assert supports_lora(thinker)
    assert supports_lora(talker)
    assert not supports_lora(code2wav)
    with pytest.raises(ValueError, match="does not support LoRA"):
        object.__new__(LoRAModelRunnerMixin).load_lora_model(code2wav, code2wav.vllm_config, torch.device("cpu"))


def test_thinker_stage_lora_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    vllm_config = _vllm_config("thinker")
    monkeypatch.setattr(qwen2_5_omni, "init_vllm_registered_model", lambda **kwargs: _StubChild())
    model = Qwen2_5OmniForConditionalGeneration(vllm_config=vllm_config)

    # The LoRA manager passes model.config to every layer it wraps.
    assert model.config is vllm_config.model_config.hf_config.thinker_config
    assert model.hf_to_vllm_mapper is THINKER_LORA_WEIGHTS_MAPPER
    assert model.lora_manager is None
    # A full-checkpoint adapter also carries talker keys; the thinker skips them.
    assert model.lora_skip_prefixes == ["talker.", "token2wav."]
    assert model.is_3d_moe_weight is False
    assert model.is_non_gated_moe is False
    assert model.embedding_modules == {}

    mm_mapping = model.get_mm_mapping()
    assert mm_mapping.language_model == ["thinker.language_model"]
    assert mm_mapping.connector == ["thinker.visual.merger."]
    assert mm_mapping.tower_model == ["thinker.visual.", "thinker.audio_tower."]
    assert model.supports_tower_connector_lora is False


def test_lora_config_on_the_code2wav_stage_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="the code2wav stage has a LoRA config"):
        _build(monkeypatch, "code2wav", lora_config=LoRAConfig(max_lora_rank=_RANK))


def test_talker_stage_lora_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    vllm_config = _vllm_config("talker")
    monkeypatch.setattr(qwen2_5_omni, "init_vllm_registered_model", lambda **kwargs: _StubChild())
    monkeypatch.setattr(Qwen2_5OmniForConditionalGeneration, "_init_special_tokens_embeddings", lambda self: None)
    model = Qwen2_5OmniForConditionalGeneration(vllm_config=vllm_config)

    assert model.config is vllm_config.model_config.hf_config.talker_config
    assert model.hf_to_vllm_mapper is TALKER_LORA_WEIGHTS_MAPPER
    assert model.lora_manager is None
    assert model.lora_skip_prefixes == ["thinker.", "token2wav."]
    assert model.is_3d_moe_weight is False
    # embed_tokens also runs in the talker preprocess, and the codec head is
    # the LM head: neither takes LoRA.
    assert model.embedding_modules == {}
    mm_mapping = model.get_mm_mapping()
    assert mm_mapping.language_model == ["talker.language_model"]
    assert mm_mapping.connector == []
    assert mm_mapping.tower_model == []


@pytest.mark.parametrize(
    ("checkpoint_name", "module_name"),
    [
        (f"thinker.model.layers.7.self_attn.{proj}", f"thinker.language_model.model.layers.7.self_attn.{proj}")
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    + [
        (f"thinker.model.layers.7.mlp.{proj}", f"thinker.language_model.model.layers.7.mlp.{proj}")
        for proj in ("gate_proj", "up_proj", "down_proj")
    ]
    + [
        ("thinker.lm_head", "thinker.language_model.lm_head"),
        # Towers keep their names; a model.* key names no thinker module.
        ("thinker.audio_tower.layers.0.self_attn.q_proj", "thinker.audio_tower.layers.0.self_attn.q_proj"),
        ("model.layers.7.self_attn.q_proj", "model.layers.7.self_attn.q_proj"),
    ],
)
def test_adapter_key_mapping(checkpoint_name: str, module_name: str) -> None:
    mapper = THINKER_LORA_WEIGHTS_MAPPER.get_rename_mapper()
    parsed, is_lora_a = parse_fine_tuned_lora_name(f"base_model.model.{checkpoint_name}.lora_A.weight", mapper)
    assert (parsed, is_lora_a) == (module_name, True)


@pytest.mark.parametrize(
    ("checkpoint_name", "module_name"),
    [
        ("talker.model.layers.7.self_attn.q_proj", "talker.language_model.model.layers.7.self_attn.q_proj"),
        ("talker.model.layers.7.mlp.down_proj", "talker.language_model.model.layers.7.mlp.down_proj"),
        # Not served: the projection and codec head keep names no wrapped module has.
        ("talker.thinker_to_talker_proj", "talker.thinker_to_talker_proj"),
    ],
)
def test_talker_adapter_key_mapping(checkpoint_name: str, module_name: str) -> None:
    mapper = TALKER_LORA_WEIGHTS_MAPPER.get_rename_mapper()
    parsed, _ = parse_fine_tuned_lora_name(f"base_model.model.{checkpoint_name}.lora_A.weight", mapper)
    assert parsed == module_name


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
    """Module tree of the thinker stage: the Qwen2 LM under language_model, plus a tower."""
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        ReplicatedLinear,
        RowParallelLinear,
    )

    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = QKVParallelLinear(_HIDDEN, _HEAD_DIM, _HEADS, _KV_HEADS, bias=True)
    layer.self_attn.o_proj = RowParallelLinear(_HEADS * _HEAD_DIM, _HIDDEN, bias=False)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = MergedColumnParallelLinear(_HIDDEN, [_INTERMEDIATE] * 2, bias=False)
    layer.mlp.down_proj = RowParallelLinear(_INTERMEDIATE, _HIDDEN, bias=False)

    thinker = _StubChild()
    thinker.language_model = nn.Module()
    thinker.language_model.model = nn.Module()
    thinker.language_model.model.layers = nn.ModuleList([layer])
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


class _HFLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(_HIDDEN, _HEADS * _HEAD_DIM)
        self.self_attn.k_proj = nn.Linear(_HIDDEN, _KV_HEADS * _HEAD_DIM)
        self.self_attn.v_proj = nn.Linear(_HIDDEN, _KV_HEADS * _HEAD_DIM)
        self.self_attn.o_proj = nn.Linear(_HEADS * _HEAD_DIM, _HIDDEN, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(_HIDDEN, _INTERMEDIATE, bias=False)
        self.mlp.up_proj = nn.Linear(_HIDDEN, _INTERMEDIATE, bias=False)
        self.mlp.down_proj = nn.Linear(_INTERMEDIATE, _HIDDEN, bias=False)


class _HFCheckpoint(nn.Module):
    """HF-shaped tree: <root>.model.layers.0.*, as PEFT sees the full checkpoint."""

    def __init__(self, root: str | None, name_or_path: str) -> None:
        super().__init__()
        holder = nn.Module()
        holder.layers = nn.ModuleList([_HFLayer()])
        if root is None:
            self.model = holder
        else:
            setattr(self, root, nn.Module())
            getattr(self, root).model = holder
        self.name_or_path = name_or_path
        self.config = {"model_type": "qwen2_5_omni"}

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


def _save_adapter(tmp_path: Path, name: str, root: str | None, *, zero: bool = False) -> Path:
    base_dir = tmp_path / f"{name}-base"
    base_dir.mkdir()
    peft_model = get_peft_model(
        _HFCheckpoint(root, str(base_dir)),
        PeftLoraConfig(r=_RANK, lora_alpha=_RANK, target_modules=_TARGETS),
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


def _runner_vllm_config(lora_config: LoRAConfig) -> SimpleNamespace:
    """The fields vLLM's LoRA worker and model managers read."""
    return SimpleNamespace(
        lora_config=lora_config,
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        model_config=SimpleNamespace(
            get_vocab_size=lambda: 128,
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


def _expected_qkv_delta(adapter_dir: Path, inputs: torch.Tensor) -> torch.Tensor:
    tensors = load_file(adapter_dir / "adapter_model.safetensors")
    prefix = "base_model.model.thinker.model.layers.0.self_attn"
    return torch.cat(
        [
            inputs @ tensors[f"{prefix}.{proj}.lora_A.weight"].T @ tensors[f"{prefix}.{proj}.lora_B.weight"].T
            for proj in ("q_proj", "k_proj", "v_proj")
        ],
        dim=-1,
    )


def test_lora_manager_wraps_only_the_thinker_language_model(lora_runner) -> None:
    runner, model = lora_runner
    manager = runner.lora_manager._adapter_manager

    assert model.lora_manager is manager
    # The thinker is also reachable as model.*; only the thinker.* path is
    # wrapped, and the audio tower stays unwrapped.
    assert set(manager.modules) == _WRAPPED
    tower_q_proj = model.thinker.audio_tower.layers[0].self_attn.q_proj
    assert type(tower_q_proj).__name__ == "ReplicatedLinear"
    assert model.model is model.thinker


def test_thinker_adapter_changes_only_its_rows(lora_runner, tmp_path: Path) -> None:
    runner, model = lora_runner
    adapter_dir = _save_adapter(tmp_path, "thinker", "thinker")
    request = LoRARequest("thinker", 1, str(adapter_dir))
    qkv_proj = model.thinker.language_model.model.layers[0].self_attn.qkv_proj
    inputs = torch.randn(3, _HIDDEN, generator=torch.Generator().manual_seed(2))
    base = qkv_proj.base_layer(inputs)[0]

    # Rows 0 and 2 use the adapter, row 1 is a base request in the same batch.
    runner._set_active_loras((1, 0, 1), (1, 0, 1), {request})
    output = qkv_proj(inputs)[0]

    expected = _expected_qkv_delta(adapter_dir, inputs)
    torch.testing.assert_close(output[[0, 2]] - base[[0, 2]], expected[[0, 2]], rtol=1e-4, atol=1e-4)
    assert torch.equal(output[1], base[1])
    assert expected.abs().max() > 1.0


def _expected_delta(adapter_dir: Path, inputs: torch.Tensor, prefix: str, projs: tuple[str, ...]) -> torch.Tensor:
    tensors = load_file(adapter_dir / "adapter_model.safetensors")
    root = f"base_model.model.thinker.model.layers.0.{prefix}"
    return torch.cat(
        [
            inputs @ tensors[f"{root}.{proj}.lora_A.weight"].T @ tensors[f"{root}.{proj}.lora_B.weight"].T
            for proj in projs
        ],
        dim=-1,
    )


@pytest.mark.parametrize(
    ("module", "prefix", "projs", "in_features"),
    [
        ("self_attn.o_proj", "self_attn", ("o_proj",), _HEADS * _HEAD_DIM),
        ("mlp.gate_up_proj", "mlp", ("gate_proj", "up_proj"), _HIDDEN),
        ("mlp.down_proj", "mlp", ("down_proj",), _INTERMEDIATE),
    ],
)
def test_thinker_adapter_delta_on_output_and_mlp_layers(
    lora_runner, tmp_path: Path, module: str, prefix: str, projs: tuple[str, ...], in_features: int
) -> None:
    runner, model = lora_runner
    adapter_dir = _save_adapter(tmp_path, "thinker", "thinker")
    request = LoRARequest("thinker", 1, str(adapter_dir))
    layer = model.thinker.language_model.model.layers[0].get_submodule(module)
    inputs = torch.randn(3, in_features, generator=torch.Generator().manual_seed(5))
    base = layer.base_layer(inputs)[0]

    # Rows 0 and 2 use the adapter, row 1 is a base request in the same batch.
    runner._set_active_loras((1, 0, 1), (1, 0, 1), {request})
    output = layer(inputs)[0]

    expected = _expected_delta(adapter_dir, inputs, prefix, projs)
    torch.testing.assert_close(output[[0, 2]] - base[[0, 2]], expected[[0, 2]], rtol=1e-4, atol=1e-4)
    assert torch.equal(output[1], base[1])
    assert expected.abs().max() > 1.0


def test_zero_adapter_leaves_the_output_unchanged(lora_runner, tmp_path: Path) -> None:
    runner, model = lora_runner
    request = LoRARequest("zero", 2, str(_save_adapter(tmp_path, "zero", "thinker", zero=True)))
    layer = model.thinker.language_model.model.layers[0]
    inputs = torch.randn(2, _HIDDEN, generator=torch.Generator().manual_seed(3))

    runner._set_active_loras((2, 2), (2, 2), {request})

    assert torch.equal(layer.self_attn.qkv_proj(inputs)[0], layer.self_attn.qkv_proj.base_layer(inputs)[0])
    assert torch.equal(layer.mlp.gate_up_proj(inputs)[0], layer.mlp.gate_up_proj.base_layer(inputs)[0])


def test_text_only_adapter_keys_apply_to_the_thinker_language_model(lora_runner, tmp_path: Path) -> None:
    """vLLM's text-only LoRA fallback: model.layers.* keys name the thinker LM.

    For a multimodal model, vLLM also matches an adapter key with the
    language-model prefix (here thinker.language_model) removed, so an adapter
    trained on the text LM alone applies exactly like one with thinker.* keys.
    """
    runner, model = lora_runner
    thinker_dir = _save_adapter(tmp_path, "thinker-keys", "thinker")
    text_dir = _save_adapter(tmp_path, "text-keys", None)
    assert all(
        key.startswith("base_model.model.model.layers.0.") for key in load_file(text_dir / "adapter_model.safetensors")
    )
    requests = {LoRARequest("thinker-keys", 1, str(thinker_dir)), LoRARequest("text-keys", 2, str(text_dir))}
    qkv_proj = model.thinker.language_model.model.layers[0].self_attn.qkv_proj
    inputs = torch.randn(1, _HIDDEN, generator=torch.Generator().manual_seed(4)).expand(2, -1).contiguous()

    runner._set_active_loras((1, 2), (1, 2), requests)
    output = qkv_proj(inputs)[0]

    assert torch.equal(output[0], output[1])
    assert not torch.equal(output[1], qkv_proj.base_layer(inputs)[0][1])


def test_peft_keys_reach_every_target_projection(lora_runner, tmp_path: Path) -> None:
    runner, _ = lora_runner
    adapter_dir = _save_adapter(tmp_path, "keys", "thinker")
    projections = [f"self_attn.{proj}" for proj in ("q_proj", "k_proj", "v_proj", "o_proj")] + [
        f"mlp.{proj}" for proj in ("gate_proj", "up_proj", "down_proj")
    ]
    keys = load_file(adapter_dir / "adapter_model.safetensors")
    assert {key.removesuffix(".lora_A.weight").removesuffix(".lora_B.weight") for key in keys} == {
        f"base_model.model.thinker.model.layers.0.{projection}" for projection in projections
    }

    lora_model = runner.lora_manager._load_adapter(LoRARequest("keys", 3, str(adapter_dir)))

    assert set(lora_model.loras) == {f"{_LAYER}.{projection}" for projection in projections}
    assert all(lora.rank == _RANK for lora in lora_model.loras.values())


# ---------------------------------------------------------------------------
# Talker stage on the vLLM LoRA runner path
# ---------------------------------------------------------------------------

_TALKER_LAYER = "talker.language_model.model.layers.0"


def _tiny_talker() -> nn.Module:
    """Module tree of the talker stage: thinker_to_talker_proj plus the Qwen2 LM under language_model."""
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = QKVParallelLinear(_HIDDEN, _HEAD_DIM, _HEADS, _KV_HEADS, bias=True)
    layer.self_attn.o_proj = RowParallelLinear(_HEADS * _HEAD_DIM, _HIDDEN, bias=False)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = MergedColumnParallelLinear(_HIDDEN, [_INTERMEDIATE] * 2, bias=False)
    layer.mlp.down_proj = RowParallelLinear(_INTERMEDIATE, _HIDDEN, bias=False)

    talker = _StubChild()
    talker.thinker_to_talker_proj = nn.Linear(_HIDDEN, _HIDDEN)
    talker.language_model = nn.Module()
    talker.language_model.model = nn.Module()
    talker.language_model.model.embed_tokens = VocabParallelEmbedding(64, _HIDDEN)
    talker.language_model.model.layers = nn.ModuleList([layer])
    talker.language_model.lm_head = ParallelLMHead(64, _HIDDEN)

    generator = torch.Generator().manual_seed(6)
    for module in talker.modules():
        for param in module.parameters(recurse=False):
            param.data.copy_(torch.randn(param.shape, generator=generator))
        if getattr(module, "quant_method", None) is not None:
            module.quant_method.process_weights_after_loading(module)
    return talker


class _HFFullCheckpoint(nn.Module):
    """HF-shaped full tree: thinker.model and talker.model, each with one decoder layer."""

    def __init__(self, name_or_path: str) -> None:
        super().__init__()
        for root in ("thinker", "talker"):
            holder = nn.Module()
            holder.layers = nn.ModuleList([_HFLayer()])
            setattr(self, root, nn.Module())
            getattr(self, root).model = holder
        self.name_or_path = name_or_path
        self.config = {"model_type": "qwen2_5_omni"}

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


def _save_full_adapter(tmp_path: Path) -> Path:
    base_dir = tmp_path / "full-base"
    base_dir.mkdir()
    peft_model = get_peft_model(
        _HFFullCheckpoint(str(base_dir)), PeftLoraConfig(r=_RANK, lora_alpha=_RANK, target_modules=_TARGETS)
    )
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for param_name, param in peft_model.named_parameters():
            if "lora_" in param_name:
                param.copy_(torch.randn(param.shape, generator=generator))
    adapter_dir = tmp_path / "full"
    peft_model.save_pretrained(adapter_dir)
    return adapter_dir


@pytest.fixture
def talker_runner(_dist, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    lora_config = LoRAConfig(max_lora_rank=_RANK, max_loras=2, max_cpu_loras=4, lora_dtype=torch.float32)
    model = _build(monkeypatch, "talker", child=_tiny_talker(), lora_config=lora_config)
    runner = object.__new__(LoRAModelRunnerMixin)
    assert runner.load_lora_model(model, _runner_vllm_config(lora_config), torch.device("cpu")) is model
    return runner, model


def test_lora_manager_wraps_only_the_talker_decoder_layers(talker_runner) -> None:
    runner, model = talker_runner
    manager = runner.lora_manager._adapter_manager

    assert model.lora_manager is manager
    assert set(manager.modules) == {
        f"{_TALKER_LAYER}.self_attn.qkv_proj",
        f"{_TALKER_LAYER}.self_attn.o_proj",
        f"{_TALKER_LAYER}.mlp.gate_up_proj",
        f"{_TALKER_LAYER}.mlp.down_proj",
    }
    assert type(model.talker.thinker_to_talker_proj) is nn.Linear
    assert type(model.talker.language_model.model.embed_tokens).__name__ == "VocabParallelEmbedding"


def test_full_checkpoint_adapter_loads_each_stage_its_own_keys(lora_runner, talker_runner, tmp_path: Path) -> None:
    adapter_dir = _save_full_adapter(tmp_path)
    projections = [f"self_attn.{proj}" for proj in ("q_proj", "k_proj", "v_proj", "o_proj")] + [
        f"mlp.{proj}" for proj in ("gate_proj", "up_proj", "down_proj")
    ]

    for (runner, _), layer in ((lora_runner, _LAYER), (talker_runner, _TALKER_LAYER)):
        lora_model = runner.lora_manager._load_adapter(LoRARequest("full", 3, str(adapter_dir)))
        assert set(lora_model.loras) == {f"{layer}.{projection}" for projection in projections}


def test_talker_adapter_changes_only_its_rows(talker_runner, tmp_path: Path) -> None:
    runner, model = talker_runner
    adapter_dir = _save_full_adapter(tmp_path)
    request = LoRARequest("full", 1, str(adapter_dir))
    down_proj = model.talker.language_model.model.layers[0].mlp.down_proj
    inputs = torch.randn(3, _INTERMEDIATE, generator=torch.Generator().manual_seed(8))
    base = down_proj.base_layer(inputs)[0]

    runner._set_active_loras((1, 0, 1), (1, 0, 1), {request})
    output = down_proj(inputs)[0]

    tensors = load_file(adapter_dir / "adapter_model.safetensors")
    root = "base_model.model.talker.model.layers.0.mlp.down_proj"
    expected = inputs @ tensors[f"{root}.lora_A.weight"].T @ tensors[f"{root}.lora_B.weight"].T
    torch.testing.assert_close(output[[0, 2]] - base[[0, 2]], expected[[0, 2]], rtol=1e-4, atol=1e-4)
    assert torch.equal(output[1], base[1])
    assert expected.abs().max() > 1.0
