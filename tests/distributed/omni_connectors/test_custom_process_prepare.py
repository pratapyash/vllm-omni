# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The optional <builder>_prepare peer of a connector payload builder.

init_omni_connectors calls it once, before the stage serves, with the stage's
model config and its connector's config. Without a peer nothing changes, and
an exception in it fails stage start.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_MODULE = "fake_payload_builders_for_prepare"


class _Host(OmniConnectorModelRunnerMixin):
    pass


@pytest.fixture
def builders(monkeypatch):
    def build(transfer_manager, pooling_output, request, is_finished=False):
        return None

    build.__module__ = _MODULE
    module = types.ModuleType(_MODULE)
    module.build = build
    monkeypatch.setitem(sys.modules, _MODULE, module)
    return module


def _model_config():
    return SimpleNamespace(
        stage_id=0,
        stage_connector_config={"name": "SharedMemoryConnector", "extra": {"role": "sender"}},
        async_chunk=True,
        worker_type="ar",
        custom_process_next_stage_input_func=f"{_MODULE}.build",
        scheduling_metadata_adapter=None,
    )


def _init(host, model_config, connector):
    with patch.object(host, "_create_connector", return_value=connector):
        host.init_omni_connectors(model_config)


def _connector():
    return SimpleNamespace(config={"talker_model": "/ckpt", "role": "sender"}, close=lambda: None)


def test_without_a_prepare_peer_init_is_unchanged(builders):
    host = _Host()
    _init(host, _model_config(), _connector())
    try:
        assert host._custom_process_func is builders.build
        assert host._omni_connector_initialized
    finally:
        host.shutdown_omni_connectors()


def test_prepare_peer_is_called_once_with_the_model_and_connector_config(builders):
    calls = []
    builders.build_prepare = lambda **kwargs: calls.append(kwargs)
    model_config, connector = _model_config(), _connector()
    host = _Host()
    _init(host, model_config, connector)
    try:
        assert calls == [{"model_config": model_config, "connector_config": connector.config}]
        # Sending does not call it again.
        host._build_custom_process_payload("r", SimpleNamespace(is_finished=lambda: False), None)
        assert len(calls) == 1
    finally:
        host.shutdown_omni_connectors()


def test_a_raising_prepare_peer_fails_init_and_names_the_builder(builders):
    def prepare(**kwargs):
        raise ValueError("no talker_model")

    builders.build_prepare = prepare
    host = _Host()
    with pytest.raises(RuntimeError, match=rf"prepare hook of {_MODULE}\.build failed: no talker_model"):
        _init(host, _model_config(), _connector())


def test_synchronous_transport_has_no_builder_and_skips_prepare(builders):
    builders.build_prepare = lambda **kwargs: pytest.fail("prepare called")
    host = _Host()
    manager = SimpleNamespace(connector=_connector(), kv_recv_key_builder=None)
    host.init_omni_connectors(_model_config(), manager, synchronous=True)
    assert host._custom_process_func is None
