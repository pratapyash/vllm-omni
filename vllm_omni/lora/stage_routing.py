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

import vllm.envs as envs
from huggingface_hub import try_to_load_from_cache
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest

logger = init_logger(__name__)

_PEFT_PREFIX = "base_model.model."
_SAFETENSORS = "adapter_model.safetensors"
_PICKLED = ("adapter_model.bin", "adapter_model.pt")


class StageLoRAInfo(NamedTuple):
    """What routing needs to know about one stage.

    checkpoint_names are the top-level module names of the checkpoint the
    stage loads (checkpoint_module_names), or None when unknown.
    """

    model_stage: str | None
    lora_enabled: bool
    checkpoint_names: frozenset[str] | None = None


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


def _cached_hub_snapshot(repo_id: str) -> str | None:
    """The local snapshot of a hub repo, if it is already in the HF cache.

    Never downloads: routing runs on the request path, on the frontend's event
    loop. The stage that loads the adapter downloads it as vLLM does.
    """
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_id=repo_id, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached, or not a repo id
        return None


# Hub repo ids found in the local cache, so the cache is read once per adapter.
# A miss is not kept: the adapter is looked up again once a stage has
# downloaded it.
_RESOLVED: dict[tuple[str, int, str], str] = {}


def _adapter_dir(lora_request: LoRARequest) -> str | None:
    path = os.path.expanduser(lora_request.lora_path)
    if os.path.isdir(path):
        return path
    if os.path.isabs(path) or os.path.exists(path):
        return None
    key = (lora_request.lora_name, lora_request.lora_int_id, path)
    resolved = _RESOLVED.get(key)
    if resolved is None and not envs.VLLM_USE_MODELSCOPE:
        resolved = _cached_hub_snapshot(path)
        if resolved is not None:
            _RESOLVED[key] = resolved
    return resolved


_INDEX = "model.safetensors.index.json"
_SINGLE = "model.safetensors"


def _checkpoint_file(model: str, revision: str | None, filename: str) -> str | None:
    if os.path.isdir(model):
        path = os.path.join(model, filename)
        return path if os.path.isfile(path) else None
    # A hub id: the local cache only. The stage engine downloaded the checkpoint
    # when it started; routing runs on the request path and never downloads.
    try:
        path = try_to_load_from_cache(model, filename, revision=revision)
    except Exception:  # noqa: BLE001 - an id the cache cannot look up
        return None
    return path if isinstance(path, str) else None


@lru_cache(maxsize=64)
def checkpoint_module_names(model: str | None, revision: str | None) -> frozenset[str] | None:
    """Top-level module names of a checkpoint's weights (thinker, talker, model, lm_head, ...).

    Read from the safetensors index, or the header of a single-file
    checkpoint. None when the checkpoint is not readable here.
    """
    if not model:
        return None
    try:
        index = _checkpoint_file(model, revision, _INDEX)
        if index is not None:
            with open(index) as f:
                names = list(json.load(f)["weight_map"])
        else:
            single = _checkpoint_file(model, revision, _SINGLE)
            if single is None:
                return None
            names = _safetensors_names(single)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Cannot read the weight names of checkpoint %s: %s", model, exc)
        return None
    return frozenset(name.split(".", 1)[0] for name in names)


def stage_checkpoint_names(model_config: Any) -> frozenset[str] | None:
    """checkpoint_module_names of a stage's model config (model and revision)."""
    if model_config is None:
        return None
    return checkpoint_module_names(getattr(model_config, "model", None), getattr(model_config, "revision", None))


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


def _reject_unserved_modules(
    lora_request: LoRARequest, names: frozenset[str] | None, stages: Sequence[StageLoRAInfo], entry_stage_id: int
) -> None:
    """Reject an adapter for a module of a pipeline checkpoint that no stage serves.

    Such an adapter matches no stage, so it would go to the entry stage, whose
    modules its names do not match: vLLM would load it and apply nothing (a
    Qwen3-Omni thinker adapter on a text-thinker pipeline, whose talker stage
    loads the Qwen3-Omni checkpoint). Only with evidence: the entry stage's
    checkpoint names are known and share no name with the adapter, and another
    stage's checkpoint has the adapter's modules.
    """
    entry_ckpt = stages[entry_stage_id].checkpoint_names
    if not names or entry_ckpt is None or names & entry_ckpt:
        return
    for stage_id, stage in enumerate(stages):
        if stage_id == entry_stage_id or not stage.checkpoint_names:
            continue
        found = sorted(names & stage.checkpoint_names)
        if found:
            raise ValueError(
                f"LoRA adapter {lora_request.lora_name!r} has weights for {', '.join(map(repr, found))}, a module "
                f"of the checkpoint of stage {stage_id} ({stage.model_stage}) that no stage of this pipeline serves "
                f"(stages: {', '.join(str(s.model_stage) for s in stages)}); it would apply nothing. Use an "
                "adapter trained on the model of the stage it is for"
            )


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
        _reject_unserved_modules(lora_request, names, stages, entry_stage_id)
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
