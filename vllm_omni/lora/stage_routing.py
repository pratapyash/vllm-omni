# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Which stages of an omni pipeline a LoRA request reaches.

Each LLM stage of a pipeline is a vLLM engine with its own LoRA slots
(enable_lora, max_loras, max_lora_rank in that stage's engine args). A request
names an adapter the way it does with vLLM: one LoRARequest, or one served
model name. The adapter's weight names say which stages it is for. A PEFT
adapter trained on the whole model keeps the model's top-level module names,
so weights under thinker.* belong to the stage(s) whose model_stage is
"thinker" and weights under talker.* to the talker. Such an adapter reaches
every stage it has weights for, and each stage loads only its own part (the
stage model's lora_skip_prefixes drop the rest). An adapter with no
stage-prefixed weights (a plain language-model adapter) reaches the entry
stage, which is vLLM's single-engine behaviour.

stage_lora_requests names one stage's adapter explicitly; it overrides the
routed adapter for that stage, which is how separately trained adapters are
combined in one request (for example an RL adapter on the thinker and a voice
adapter on the talker).
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any, NamedTuple

from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.lora.utils import get_adapter_absolute_path

logger = init_logger(__name__)

_PEFT_PREFIX = "base_model.model."
_SAFETENSORS = "adapter_model.safetensors"
_PICKLED = ("adapter_model.bin", "adapter_model.pt")


class StageLoRAInfo(NamedTuple):
    """What routing needs to know about one stage."""

    model_stage: str | None
    lora_enabled: bool


def _safetensors_names(path: str) -> list[str]:
    """Tensor names from the safetensors header, without reading the weights."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    return [name for name in header if name != "__metadata__"]


def _pickled_names(path: str) -> list[str]:
    import torch

    return list(torch.load(path, map_location="cpu", weights_only=True, mmap=True))


@lru_cache(maxsize=256)
def _stage_names(weights_path: str, mtime_ns: int, size: int) -> frozenset[str]:
    del mtime_ns, size  # cache key only: a rewritten file is read again
    if weights_path.endswith(".safetensors"):
        names = _safetensors_names(weights_path)
    else:
        names = _pickled_names(weights_path)
    return frozenset(name.removeprefix(_PEFT_PREFIX).split(".", 1)[0] for name in names)


# A path that is not a local directory (a hub repo id) is resolved once per
# adapter: resolving it calls the hub, and routing runs on the request path.
_RESOLVED: dict[tuple[str, int, str], str | None] = {}


def _adapter_dir(lora_request: LoRARequest) -> str | None:
    path = lora_request.lora_path
    if os.path.isdir(path):
        return path
    key = (lora_request.lora_name, lora_request.lora_int_id, path)
    if key not in _RESOLVED:
        try:
            _RESOLVED[key] = get_adapter_absolute_path(path)
        except Exception:  # noqa: BLE001 - the stage that loads the adapter reports the error
            _RESOLVED[key] = None
    return _RESOLVED[key]


def adapter_stage_names(lora_request: LoRARequest) -> frozenset[str] | None:
    """Top-level module names of an adapter's weights (thinker, talker, model, ...).

    None when the weights cannot be read here (a path this process cannot see,
    a tensorizer adapter, an unknown layout).
    """
    if getattr(lora_request, "tensorizer_config_dict", None):
        return None
    adapter_dir = _adapter_dir(lora_request)
    if adapter_dir is None:
        return None
    for name in (_SAFETENSORS, *_PICKLED):
        weights_path = os.path.join(adapter_dir, name)
        try:
            stat = os.stat(weights_path)
        except OSError:
            continue
        try:
            return _stage_names(weights_path, stat.st_mtime_ns, stat.st_size)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cannot read the weight names of LoRA adapter %s: %s", lora_request.lora_name, exc)
            return None
    return None


def _routed_stages(
    lora_request: LoRARequest, stages: Sequence[StageLoRAInfo], entry_stage_id: int, final_stage_id: int
) -> list[int]:
    names = adapter_stage_names(lora_request)
    pipeline_names = {stage.model_stage for stage in stages if stage.model_stage}
    if names is None and sum(stage.lora_enabled for stage in stages) > 1:
        logger.warning_once(
            "Cannot read the weights of LoRA adapter %r here, so it goes to the entry stage only; "
            "name its stages with stage_lora_requests if it is for another stage",
            lora_request.lora_name,
        )
    if not names or not (names & pipeline_names):
        # No stage-prefixed weights: the entry stage, and every running stage
        # of the same name (the decode stage of a prefill-decode split).
        entry_name = stages[entry_stage_id].model_stage
        return [entry_stage_id] + [
            i
            for i in range(entry_stage_id + 1, final_stage_id + 1)
            if entry_name and stages[i].model_stage == entry_name and stages[i].lora_enabled
        ]
    unrouted = sorted(names - pipeline_names)
    if unrouted:
        # e.g. a Qwen3.5 thinker part (model.*) saved beside a talker part.
        logger.warning_once(
            "LoRA adapter %r has weights under %s, which no stage of this pipeline is named after; "
            "those weights are not applied. Save each stage's part as its own adapter and name the "
            "stages with stage_lora_requests",
            lora_request.lora_name,
            ", ".join(repr(name) for name in unrouted),
        )
    matched = [i for i in range(entry_stage_id, final_stage_id + 1) if stages[i].model_stage in names]
    enabled = [i for i in matched if stages[i].lora_enabled]
    disabled = [i for i in matched if not stages[i].lora_enabled]
    described = ", ".join(f"stage {i} ({stages[i].model_stage})" for i in disabled)
    if disabled and not enabled:
        raise ValueError(
            f"LoRA adapter {lora_request.lora_name!r} has weights for {described}, which does not have LoRA "
            "enabled; set enable_lora on that stage's engine args"
        )
    if disabled:
        logger.warning_once(
            "LoRA adapter %r has weights for %s, which does not have LoRA enabled; that part is not applied",
            lora_request.lora_name,
            described,
        )
    return enabled


def route_stage_lora_requests(
    lora_request: Any,
    stage_lora_requests: Mapping[int, LoRARequest] | None,
    *,
    stages: Sequence[StageLoRAInfo],
    entry_stage_id: int,
    final_stage_id: int | None,
) -> dict[int, Any]:
    """Map each stage the request runs to the LoRA request it serves with.

    Stages before entry_stage_id do not run and get nothing. A stage after
    final_stage_id does not run either, so lora_request is not routed there;
    a stage_lora_requests entry for it is kept and simply never used.
    """
    last_stage_id = len(stages) - 1 if final_stage_id is None else max(final_stage_id, entry_stage_id)
    routes: dict[int, Any] = {}
    if isinstance(lora_request, LoRARequest):
        for stage_id in _routed_stages(lora_request, stages, entry_stage_id, min(last_stage_id, len(stages) - 1)):
            routes[stage_id] = lora_request
    elif lora_request is not None:
        # A stacked list (diffusion) or another engine-specific value: the entry stage owns it.
        routes[entry_stage_id] = lora_request

    if stage_lora_requests is not None and not isinstance(stage_lora_requests, Mapping):
        raise ValueError(
            f"stage_lora_requests must map stage ids to LoRARequests, got {type(stage_lora_requests).__name__}"
        )
    for stage_id, stage_request in (stage_lora_requests or {}).items():
        if not isinstance(stage_request, LoRARequest):
            raise ValueError(
                f"stage_lora_requests[{stage_id!r}] must be a LoRARequest, got {type(stage_request).__name__}"
            )
        if not isinstance(stage_id, int) or isinstance(stage_id, bool) or not 0 <= stage_id < len(stages):
            raise ValueError(f"stage_lora_requests names no stage {stage_id}; stages are 0..{len(stages) - 1}")
        if stage_id < entry_stage_id:
            raise ValueError(
                f"stage_lora_requests names stage {stage_id}, which runs before the entry stage {entry_stage_id}"
            )
        if not stages[stage_id].lora_enabled:
            raise ValueError(
                f"stage_lora_requests names stage {stage_id}, but stage {stage_id} does not have LoRA enabled"
            )
        routes[stage_id] = stage_request
    return routes
