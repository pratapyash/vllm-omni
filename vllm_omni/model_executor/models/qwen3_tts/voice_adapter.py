# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Trained Qwen3-TTS CustomVoice voices as PEFT adapters, for per-request serving.

A trained voice has two parts:

- an attention LoRA on the talker's q/k/v/o projections. The voice trainer
  saves it as adapter.pt: a dict with meta (rank, alpha), names (each module's
  name relative to the talker, e.g. model.layers.3.self_attn.k_proj) and the
  parallel lists A ([rank, in]) and B ([out, rank]). Merged into a checkpoint
  it is W += (alpha / rank) * B @ A.
- one codec_embedding row per voice, selected by its speaker name. Rows are not
  a LoRA: each voice owns a row no preset reads, and the rows are written into
  the checkpoint (and their names into talker_config.spk_id) before the engine
  starts.

convert_qwen3_tts_voice_adapter turns the attention part into a PEFT adapter
keyed like a LoRA on the full checkpoint (talker.model.layers.N.self_attn.<proj>).
A talker stage then serves it per request (vllm_omni.lora.stage_routing sends
talker.* weights to the stage named talker), so requests without it keep the
base weights.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
_NAME = re.compile(r"^model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$")


def _load(source: Path) -> dict[str, Any]:
    path = source / "adapter.pt" if source.is_dir() else source
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or not {"meta", "names", "A", "B"} <= set(saved):
        raise ValueError(f"{path} does not hold a voice adapter dict with meta, names, A and B")
    return saved


def convert_qwen3_tts_voice_adapter(
    source: str | Path,
    destination: str | Path,
    *,
    base_model: str = BASE_MODEL,
    num_layers: int | None = None,
) -> Path:
    """Write the attention LoRA of a trained Qwen3-TTS voice as a PEFT adapter.

    source is the trainer's checkpoint folder (holding adapter.pt) or the file.
    Returns the destination folder. num_layers, when given, is the talker's
    layer count: an adapter that does not cover every layer's four projections
    exactly is refused, since a missing layer would serve unadapted and an
    extra one would load as keys no layer has, both silently.
    """
    saved = _load(Path(source))
    meta = saved["meta"]
    rank, alpha = int(meta["rank"]), float(meta["alpha"])
    names, lora_a, lora_b = list(saved["names"]), list(saved["A"]), list(saved["B"])
    if not names or not (len(names) == len(lora_a) == len(lora_b)):
        raise ValueError(f"names, A and B differ in length ({len(names)}, {len(lora_a)}, {len(lora_b)})")

    tensors: dict[str, torch.Tensor] = {}
    layers: dict[int, set[str]] = {}
    for name, a, b in zip(names, lora_a, lora_b):
        match = _NAME.match(name)
        if match is None:
            raise ValueError(f"{name!r} is not a talker attention projection (model.layers.N.self_attn.<q|k|v|o>_proj)")
        if a.dim() != 2 or b.dim() != 2 or a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(
                f"{name}: A {tuple(a.shape)} and B {tuple(b.shape)} are not [rank, in] and [out, rank] with rank {rank}"
            )
        layer, proj = int(match.group(1)), match.group(2)
        if proj in layers.setdefault(layer, set()):
            raise ValueError(f"{name} appears twice")
        layers[layer].add(proj)
        prefix = f"base_model.model.talker.{name}"
        tensors[f"{prefix}.lora_A.weight"] = a.detach().to(torch.float32).contiguous()
        tensors[f"{prefix}.lora_B.weight"] = b.detach().to(torch.float32).contiguous()

    incomplete = sorted(layer for layer, projs in layers.items() if projs != set(PROJECTIONS))
    if incomplete:
        raise ValueError(f"layers {incomplete} do not have all of {PROJECTIONS}")
    if num_layers is not None and sorted(layers) != list(range(num_layers)):
        raise ValueError(f"the adapter covers layers {sorted(layers)}, but the talker has {num_layers}")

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
