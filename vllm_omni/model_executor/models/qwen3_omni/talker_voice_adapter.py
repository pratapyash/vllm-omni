# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Trained Qwen3-Omni Talker voices as PEFT adapters, for per-request serving.

A trained Talker voice has two parts:

- an attention LoRA on the Talker's q/k/v/o projections, saved by the voice
  trainer as adapter/adapters.pt: a dict with lora_rank, lora_alpha and lora, a
  list of (A, B) pairs, layer-major, in q, k, v, o order (A is [rank, in],
  B is [out, rank]). Merged into a checkpoint it is W += (alpha / rank) * B @ A.
- one speaker row per voice: a codec_embedding row the request's speaker id
  selects. Rows are not a LoRA. Each voice owns a free row of the codec table
  (2304-3071 on Qwen3-Omni-30B-A3B), so rows of different voices sit side by
  side in one checkpoint and are written into it before the engine starts.

convert_talker_voice_adapter turns the attention part into a PEFT adapter keyed
like a LoRA on the full checkpoint (talker.model.layers.N.self_attn.<proj>).
The talker stage then serves it per request (vllm_omni.lora.stage_routing sends
talker.* weights to the talker), so the base checkpoint keeps its preset voices
for requests without the adapter.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
BASE_MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"


def _load(source: Path) -> dict[str, Any]:
    path = source / "adapter" / "adapters.pt" if source.is_dir() else source
    if source.is_dir() and not path.exists():
        path = source / "adapters.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict):
        raise ValueError(f"{path} does not hold a voice adapter dict")
    return saved


def _check_layer(layer: int, pairs: list[tuple[torch.Tensor, torch.Tensor]], rank: int) -> None:
    for proj, (lora_a, lora_b) in zip(PROJECTIONS, pairs):
        if lora_a.dim() != 2 or lora_b.dim() != 2 or lora_a.shape[0] != rank or lora_b.shape[1] != rank:
            raise ValueError(
                f"layer {layer} {proj}: A {tuple(lora_a.shape)} and B {tuple(lora_b.shape)} are not "
                f"[rank, in] and [out, rank] with rank {rank}"
            )
    (q_a, q_b), (k_a, k_b), (v_a, v_b), (o_a, o_b) = pairs
    hidden = q_a.shape[1]
    if not (
        k_a.shape[1] == v_a.shape[1] == hidden
        and o_b.shape[0] == hidden
        and o_a.shape[1] == q_b.shape[0]
        and k_b.shape[0] == v_b.shape[0]
    ):
        raise ValueError(
            f"layer {layer}: pair shapes do not read as q, k, v, o "
            f"(A in {[p[0].shape[1] for p in pairs]}, B out {[p[1].shape[0] for p in pairs]})"
        )


def convert_talker_voice_adapter(
    source: str | Path,
    destination: str | Path,
    *,
    base_model: str = BASE_MODEL,
    num_layers: int | None = None,
) -> Path:
    """Write the attention LoRA of a trained Talker voice as a PEFT adapter.

    source is a voice checkpoint folder (holding adapter/adapters.pt) or the
    adapters.pt file. The speaker rows are not converted: see the module
    docstring. Returns the destination folder. num_layers, when given, is the
    talker's layer count: pairs for more layers would load as keys no layer
    has and never apply, and fewer would leave layers unadapted, both
    silently. Shapes are checked per layer,
    but k and v have the same shape, so their order is taken on trust (it
    was checked against merged checkpoints of the trainer's output).
    """
    saved = _load(Path(source))
    pairs = list(saved.get("lora") or [])
    if "attn_lora" not in str(saved.get("scope", "attn_lora")) or not pairs:
        raise ValueError("the voice adapter has no attention LoRA; a row-only voice needs only its speaker row")
    if len(pairs) % len(PROJECTIONS):
        raise ValueError(f"{len(pairs)} LoRA pairs is not a multiple of 4 (q, k, v, o per layer)")
    if num_layers is not None and len(pairs) // len(PROJECTIONS) != num_layers:
        raise ValueError(
            f"{len(pairs)} LoRA pairs cover {len(pairs) // len(PROJECTIONS)} layers, but the talker has {num_layers}"
        )
    rank, alpha = int(saved["lora_rank"]), float(saved["lora_alpha"])
    first_rank = pairs[0][0].shape[0]
    if first_rank != rank:
        raise ValueError(f"the LoRA pairs have rank {first_rank}, but lora_rank is {rank}")

    tensors: dict[str, torch.Tensor] = {}
    for layer in range(len(pairs) // len(PROJECTIONS)):
        layer_pairs = [tuple(pairs[layer * len(PROJECTIONS) + i]) for i in range(len(PROJECTIONS))]
        _check_layer(layer, layer_pairs, rank)
        for proj, (lora_a, lora_b) in zip(PROJECTIONS, layer_pairs):
            prefix = f"base_model.model.talker.model.layers.{layer}.self_attn.{proj}"
            tensors[f"{prefix}.lora_A.weight"] = lora_a.contiguous()
            tensors[f"{prefix}.lora_B.weight"] = lora_b.contiguous()

    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out / "adapter_model.safetensors")
    config = {
        "peft_type": "LORA",
        "task_type": None,
        "base_model_name_or_path": base_model,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "use_rslora": False,
        "use_dora": False,
        "fan_in_fan_out": False,
        "modules_to_save": None,
        "target_modules": list(PROJECTIONS),
    }
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out
