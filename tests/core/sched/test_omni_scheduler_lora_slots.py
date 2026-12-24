# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""max_loras counts the LoRAs of running requests parked by the omni input gates.

A downstream stage (a talker on async_chunk) parks running requests that wait
for their next chunk outside ``self.running`` for the length of
``super().schedule()``. vLLM admits waiting requests against the LoRAs of
``self.running`` only, so without this a waiting request could take a LoRA
slot a parked request still needs; the next step would hold more distinct
LoRAs than max_loras (an assertion in the scheduler, or a worker error).
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler as VLLMScheduler
from vllm.v1.request import Request

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _request(request_id: str, lora_id: int | None) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None if lora_id is None else LoRARequest(f"adapter-{lora_id}", lora_id, f"/adapters/{lora_id}"),
        block_hasher=None,
    )


def _scheduler(*, max_loras: int | None, running: list[Request], parked: list[Request]) -> OmniARScheduler:
    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched.lora_config = None if max_loras is None else SimpleNamespace(max_loras=max_loras)
    sched.running = list(running)
    sched.waiting = create_request_queue(SchedulingPolicy.FCFS)
    sched.kv_holding_waiting = create_request_queue(SchedulingPolicy.FCFS)
    sched.deferred_waiting = set()
    sched._holds_kv_blocks = lambda request: False
    sched._is_blocked_waiting_status = lambda status: False
    sched.chunk_transfer_adapter = SimpleNamespace(waiting_for_chunk_running_requests=deque(parked))
    sched.input_coordinator = None
    return sched


def _waiting_ids(sched: OmniARScheduler) -> list[str]:
    return [request.request_id for request in sched.waiting]


def test_waiting_request_with_a_new_lora_is_held_when_parked_loras_fill_the_slots() -> None:
    sched = _scheduler(max_loras=2, running=[_request("run-a", 1)], parked=[_request("parked-c", 3)])
    for request in (_request("wait-b", 2), _request("wait-a", 1), _request("wait-base", None)):
        sched.waiting.add_request(request)

    held = sched._hold_waiting_beyond_lora_slots()

    assert [request.request_id for request in held] == ["wait-b"]
    # A request whose LoRA is already active, or with none, stays admissible.
    assert _waiting_ids(sched) == ["wait-a", "wait-base"]

    sched._restore_lora_held_waiting(held)

    assert _waiting_ids(sched) == ["wait-b", "wait-a", "wait-base"]


def test_only_the_free_slots_go_to_new_loras() -> None:
    sched = _scheduler(max_loras=3, running=[_request("run-a", 1)], parked=[_request("parked-c", 3)])
    for request in (_request("wait-b", 2), _request("wait-b2", 2), _request("wait-d", 4)):
        sched.waiting.add_request(request)

    held = sched._hold_waiting_beyond_lora_slots()

    assert [request.request_id for request in held] == ["wait-d"]
    assert _waiting_ids(sched) == ["wait-b", "wait-b2"]


def test_blocked_waiting_requests_are_held_too() -> None:
    """Upstream can unblock a waiting request (remote KV, grammar, streaming
    update) and admit it in the same step, so its LoRA needs a slot as well."""
    sched = _scheduler(max_loras=1, running=[], parked=[_request("parked-c", 3)])
    blocked = _request("wait-blocked", 2)
    sched._is_blocked_waiting_status = lambda status: True
    sched.waiting.add_request(blocked)

    assert sched._hold_waiting_beyond_lora_slots() == [blocked]
    assert _waiting_ids(sched) == []

    sched._restore_lora_held_waiting([blocked])

    assert _waiting_ids(sched) == ["wait-blocked"]
    assert blocked in sched.deferred_waiting


def test_input_coordinator_parked_requests_count_too() -> None:
    sched = _scheduler(max_loras=1, running=[], parked=[])
    sched.input_coordinator = SimpleNamespace(_waiting_for_chunk_running=deque([_request("parked-c", 3)]))
    sched.waiting.add_request(_request("wait-b", 2))

    assert [request.request_id for request in sched._hold_waiting_beyond_lora_slots()] == ["wait-b"]


@pytest.mark.parametrize(
    ("max_loras", "parked"),
    [(None, [_request("parked-c", 3)]), (1, [])],
    ids=["lora-off", "nothing-parked"],
)
def test_nothing_is_held_when_vllm_sees_every_active_lora(max_loras: int | None, parked: list[Request]) -> None:
    sched = _scheduler(max_loras=max_loras, running=[], parked=parked)
    sched.waiting.add_request(_request("wait-b", 2))

    assert sched._hold_waiting_beyond_lora_slots() == []
    assert _waiting_ids(sched) == ["wait-b"]


def test_schedule_hides_held_requests_from_vllm_and_restores_them(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _scheduler(max_loras=1, running=[], parked=[_request("parked-c", 3)])
    sched.waiting.add_request(_request("wait-b", 2))
    seen: list[list[str]] = []

    def upstream_schedule(self, throttle_prefills=False):
        seen.append(_waiting_ids(self))
        return SimpleNamespace(num_scheduled_tokens={})

    monkeypatch.setattr(VLLMScheduler, "schedule", upstream_schedule)
    for name in (
        "_drop_aborted_queued_requests",
        "_resync_streaming_input_counter",
        "_drop_talker_drafts_if_prefill_pending",
        "_enforce_kstep_span_uniformity",
        "_postprocess_omni_schedule_output",
    ):
        setattr(sched, name, lambda *args, **kwargs: None)
    sched._process_pending_omni_inputs = lambda model_mode: None
    sched._begin_seeded_isolation = lambda: SimpleNamespace(limit=8)
    sched._finish_seeded_isolation = lambda step, scheduled_any: None
    sched.max_num_active_reqs = 8
    sched.get_finished_requests_needing_kv_transfer = lambda: {}
    sched._wrap_omni_scheduler_output = lambda output, **kwargs: output

    sched.schedule()

    assert seen == [[]]
    assert _waiting_ids(sched) == ["wait-b"]


def test_held_requests_are_restored_when_the_step_setup_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _scheduler(max_loras=1, running=[], parked=[_request("parked-c", 3)])
    sched.waiting.add_request(_request("wait-b", 2))
    for name in (
        "_drop_aborted_queued_requests",
        "_resync_streaming_input_counter",
        "_drop_talker_drafts_if_prefill_pending",
    ):
        setattr(sched, name, lambda *args, **kwargs: None)
    sched._process_pending_omni_inputs = lambda model_mode: None

    def begin():
        raise RuntimeError("isolation failed")

    sched._begin_seeded_isolation = begin

    with pytest.raises(RuntimeError, match="isolation failed"):
        sched.schedule()

    assert _waiting_ids(sched) == ["wait-b"]
