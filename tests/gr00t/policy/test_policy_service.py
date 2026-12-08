# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Test PolicyServer and PolicyClient ZMQ communication.

Uses a mock policy to avoid loading real model weights. The server is
started in a background thread and the client connects on localhost.
"""

import subprocess
import sys
import threading
import time

from gr00t.data.types import ModalityConfig
from gr00t.policy.server_client import MsgSerializer, PolicyClient, PolicyServer
import msgpack
import numpy as np
import pytest
import zmq


class MockPolicy:
    """Minimal mock that satisfies BasePolicy interface without ABC enforcement."""

    def __init__(self):
        self.strict = False
        self._reset_count = 0

    def get_action(self, observation, options=None):
        # Echo back a dummy action dict derived from observation keys
        action = {"joint_pos": np.zeros(7, dtype=np.float32)}
        info = {"mock": True}
        return action, info

    def reset(self, options=None):
        self._reset_count += 1
        return {"reset_count": self._reset_count}

    def get_modality_config(self):
        return {
            "state": ModalityConfig(
                delta_indices=[0],
                modality_keys=["joint_pos"],
            )
        }

    def check_observation(self, observation):
        pass

    def check_action(self, action):
        pass


def _find_free_port():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server_client():
    """Start a PolicyServer on a random port and yield a connected client.

    Cleanup is delegated to ``PolicyServer.close()`` / ``PolicyClient.close()``
    via context managers, which release the bound port and zmq fds even when
    the test body raises.
    """
    port = _find_free_port()
    policy = MockPolicy()
    with PolicyServer(policy, host="127.0.0.1", port=port) as server:
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        time.sleep(0.3)  # give ZMQ socket time to bind

        with PolicyClient(host="127.0.0.1", port=port, timeout_ms=5000) as client:
            try:
                yield client, server, policy
            finally:
                try:
                    client.kill_server()
                except Exception:
                    server.running = False
                thread.join(timeout=2)


@pytest.mark.timeout(30)
class TestPolicyServerClient:
    """Test ZMQ roundtrip communication."""

    def test_ping(self, server_client):
        client, _, _ = server_client
        assert client.ping() is True

    def test_get_action_roundtrip(self, server_client):
        client, _, _ = server_client
        obs = {"state": {"joint_pos": np.zeros(7, dtype=np.float32)}}
        result = client.call_endpoint("get_action", {"observation": obs})
        action, info = result
        assert "joint_pos" in action
        np.testing.assert_array_equal(action["joint_pos"], np.zeros(7, dtype=np.float32))

    def test_reset(self, server_client):
        client, _, policy = server_client
        result = client.call_endpoint("reset", {"options": None})
        assert result["reset_count"] == 1
        result = client.call_endpoint("reset", {"options": None})
        assert result["reset_count"] == 2

    def test_get_modality_config(self, server_client):
        client, _, _ = server_client
        config = client.get_modality_config()
        assert "state" in config
        assert isinstance(config["state"], ModalityConfig)
        assert config["state"].modality_keys == ["joint_pos"]

    def test_kill_server(self):
        """Test that kill_server stops the server loop."""
        port = _find_free_port()
        policy = MockPolicy()
        with PolicyServer(policy, host="127.0.0.1", port=port) as server:
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            time.sleep(0.3)

            with PolicyClient(host="127.0.0.1", port=port, timeout_ms=5000) as client:
                assert client.ping()
                client.kill_server()
            thread.join(timeout=3)
            assert not thread.is_alive(), "Server thread should have stopped"

    def test_unknown_endpoint_returns_error(self, server_client):
        client, _, _ = server_client
        with pytest.raises(RuntimeError, match="Unknown endpoint"):
            client.call_endpoint("nonexistent_endpoint", requires_input=False)


@pytest.mark.timeout(30)
class TestPolicyServerAuth:
    """Test API token authentication."""

    def test_valid_token(self):
        port = _find_free_port()
        token = "test-secret-123"
        with PolicyServer(MockPolicy(), host="127.0.0.1", port=port, api_token=token) as server:
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            time.sleep(0.3)

            with PolicyClient(
                host="127.0.0.1", port=port, timeout_ms=5000, api_token=token
            ) as client:
                assert client.ping()
                client.kill_server()
            thread.join(timeout=3)

    def test_invalid_token(self):
        port = _find_free_port()
        with PolicyServer(MockPolicy(), host="127.0.0.1", port=port, api_token="correct") as server:
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            time.sleep(0.3)

            with PolicyClient(
                host="127.0.0.1", port=port, timeout_ms=5000, api_token="wrong"
            ) as client:
                with pytest.raises(RuntimeError, match="Unauthorized"):
                    client.call_endpoint("ping", requires_input=False)

                with PolicyClient(
                    host="127.0.0.1", port=port, timeout_ms=5000, api_token="correct"
                ) as valid_client:
                    valid_client.kill_server()
                thread.join(timeout=3)

    @pytest.mark.parametrize("structured", [False, True])
    def test_rejects_unsafe_dtype_without_token_and_keeps_serving(self, structured):
        port = _find_free_port()
        with PolicyServer(MockPolicy(), host="127.0.0.1", port=port, api_token="secret") as server:
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            with PolicyClient(host="127.0.0.1", port=port, timeout_ms=5000) as client:
                payload = {b"nd": True, b"type": "|O", b"shape": [1], b"data": bytes(8)}
                if structured:
                    payload[b"kind"] = b"V"
                    payload[b"type"] = [("x", "|O")]
                client.socket.send(msgpack.packb(payload))
                response = MsgSerializer.from_bytes(client.socket.recv())
                assert "object-dtype" in response["error"]
                client.api_token = "secret"
                assert client.ping()
                client.kill_server()
            thread.join(timeout=3)
            assert not thread.is_alive()


class TestMsgSerializer:
    """Test msgpack serialization helpers."""

    def test_roundtrip_dict(self):
        data = {"key": "value", "number": 42}
        assert MsgSerializer.from_bytes(MsgSerializer.to_bytes(data)) == data

    def test_ordinary_string_keyed_nd_dictionary(self):
        data = {"nd": True, "type": "application metadata"}
        assert MsgSerializer.from_bytes(MsgSerializer.to_bytes(data)) == data

    def test_roundtrip_numpy(self):
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = MsgSerializer.from_bytes(MsgSerializer.to_bytes(arr))
        np.testing.assert_array_equal(result, arr)

    def test_encode_numpy_payload_is_legacy_msgpack_numpy_compatible(self):
        import msgpack_numpy as mnp

        arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = mnp.unpackb(MsgSerializer.to_bytes(arr), raw=False)
        np.testing.assert_array_equal(result, arr)

    def test_decode_npy_numpy_payload(self):
        import io

        arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        payload = io.BytesIO()
        np.save(payload, arr, allow_pickle=False)

        result = MsgSerializer.from_bytes(
            msgpack.packb({"__ndarray_class__": True, "as_npy": payload.getvalue()})
        )

        np.testing.assert_array_equal(result, arr)

    def test_roundtrip_modality_config(self):
        config = ModalityConfig(delta_indices=[0, 1], modality_keys=["x", "y"])
        result = MsgSerializer.from_bytes(MsgSerializer.to_bytes(config))
        assert isinstance(result, ModalityConfig)
        assert result.modality_keys == ["x", "y"]

    def test_encode_modality_config_uses_legacy_marker(self):
        config = ModalityConfig(delta_indices=[0, 1], modality_keys=["x", "y"])
        payload = msgpack.unpackb(MsgSerializer.to_bytes(config), raw=False)
        assert payload["__ModalityConfig__"] is True
        assert "__ModalityConfig_class__" not in payload
        assert payload["as_json"]["modality_keys"] == ["x", "y"]

    def test_decode_modality_config_class_marker(self):
        config = ModalityConfig(delta_indices=[0, 1], modality_keys=["x", "y"])
        payload = {
            "__ModalityConfig_class__": True,
            "as_json": '{"delta_indices": [0, 1], "modality_keys": ["x", "y"]}',
        }
        result = MsgSerializer.from_bytes(msgpack.packb(payload))
        assert isinstance(result, ModalityConfig)
        assert result.modality_keys == config.modality_keys

    def test_encode_rejects_object_dtype_ndarray(self):
        # Object-dtype ndarrays would be pickled by msgpack_numpy. The
        # pre-MR-307 implementation used np.save(..., allow_pickle=False)
        # which raised. Restore that safety contract on encode.
        arr = np.array([{"any": "object"}, [1, 2, 3]], dtype=object)
        with pytest.raises(TypeError, match="object-dtype"):
            MsgSerializer.to_bytes(arr)

    def test_decode_rejects_object_dtype_ndarray_bin_keys(self):
        # Forge a wire payload that claims object-dtype with msgpack-bin
        # (bytes) keys — the shape msgpack_numpy itself emits. We must
        # reject it before mnp.decode would call pickle.loads.
        import msgpack_numpy as mnp

        forged = mnp.packb(
            {b"nd": True, b"kind": b"O", b"type": "|O", b"shape": (1,), b"data": b""}
        )
        with pytest.raises(ValueError, match="object-dtype"):
            MsgSerializer.from_bytes(forged)

    def test_decode_rejects_object_dtype_ndarray_str_keys(self):
        # Defense-in-depth: enforce the allow_pickle=False contract even
        # for str-keyed forged payloads. msgpack_numpy 0.4.8 happens not
        # to pickle-decode this shape (it only matches bytes keys), but
        # MsgSerializer must not depend on mnp's internal key conventions.
        import msgpack_numpy as mnp

        forged = mnp.packb({"nd": True, "kind": "O", "type": "|O", "shape": (1,), "data": b""})
        with pytest.raises(ValueError, match="object-dtype"):
            MsgSerializer.from_bytes(forged)

    def test_decode_rejects_object_dtype_ndarray_int_nd(self):
        # Defense-in-depth: a forged payload that uses msgpack int 1 in
        # place of bool True for ``nd`` (different msgpack type codes,
        # both Python-truthy) must still be rejected. mnp 0.4.8's own
        # check is ``is True`` so this variant doesn't currently reach
        # pickle.loads inside mnp.decode either, but the MsgSerializer
        # contract is "any payload claiming nd + kind=O is refused"
        # regardless of mnp's identity-check semantics.
        import msgpack_numpy as mnp

        forged = mnp.packb({b"nd": 1, b"kind": b"O", b"type": "|O", b"shape": (1,), b"data": b""})
        with pytest.raises(ValueError, match="object-dtype"):
            MsgSerializer.from_bytes(forged)

    @pytest.mark.parametrize("nd", [True, False, 1])
    @pytest.mark.parametrize("kind", [None, b"", b"V"])
    @pytest.mark.parametrize(
        "descriptor",
        ["|O", [("x", "|O")], [("nested", [("x", "|O")])], [("x", "|O", (2,))]],
    )
    def test_rejects_object_pointers_before_array_construction(
        self, monkeypatch, nd, kind, descriptor
    ):
        # Never construct an unsafe array, even when testing the unfixed code.
        def forbidden(*args, **kwargs):
            pytest.fail("Object-bearing payload reached numpy array construction")

        forged = {b"nd": nd, b"type": descriptor, b"shape": [1], b"data": bytes(32)}
        if kind is not None:
            forged[b"kind"] = kind
        message = msgpack.packb({"__ModalityConfig__": True, "as_json": {"delta_indices": forged}})
        monkeypatch.setattr(np, "ndarray", forbidden)
        monkeypatch.setattr(np, "frombuffer", forbidden)
        with pytest.raises(ValueError, match="object-dtype"):
            MsgSerializer.from_bytes(message)

    def test_encode_rejects_nested_object_fields(self):
        arr = np.zeros(1, dtype=[("nested", [("value", object)])])
        with pytest.raises(TypeError, match="object-dtype"):
            MsgSerializer.to_bytes(arr)

    @pytest.mark.parametrize(
        "dtype",
        [
            np.float32,
            np.int64,
            np.bool_,
            np.complex128,
            [("x", "f4"), ("nested", [("y", "i4")]), ("vector", "f8", (2,))],
        ],
    )
    def test_numeric_dtype_wire_compatibility(self, dtype):
        import msgpack_numpy as mnp

        arr = np.zeros(3, dtype=dtype)
        for message in (mnp.packb(arr), MsgSerializer.to_bytes(arr)):
            result = MsgSerializer.from_bytes(message)
            assert result.dtype == arr.dtype
            np.testing.assert_array_equal(result, arr)
        np.testing.assert_array_equal(mnp.unpackb(MsgSerializer.to_bytes(arr)), arr)

    @pytest.mark.parametrize("value", [np.float32(1.5), np.int64(2), np.bool_(True)])
    def test_numeric_scalar_roundtrip(self, value):
        result = MsgSerializer.from_bytes(MsgSerializer.to_bytes(value))
        assert type(result) is type(value)
        assert result == value

    def test_decode_raises_on_marker_without_payload(self):
        # A truncated / malformed message that carries the marker but no
        # 'as_json' field used to fall through to a plain dict — silent
        # corruption. Now it must raise.
        import msgpack_numpy as mnp

        malformed = mnp.packb({"__ModalityConfig__": True})
        with pytest.raises(ValueError, match="Malformed ModalityConfig payload"):
            MsgSerializer.from_bytes(malformed)


def _can_bind(host: str, port: int) -> bool:
    """Return True iff a fresh ZMQ REP socket can bind to ``tcp://host:port``.

    Used to assert that ``PolicyServer.close()`` actually released the OS port
    rather than just clearing internal state.
    """
    ctx = zmq.Context()
    try:
        sock = ctx.socket(zmq.REP)
        try:
            sock.bind(f"tcp://{host}:{port}")
        except zmq.error.ZMQError:
            return False
        finally:
            sock.close(linger=0)
    finally:
        ctx.term()
    return True


class TestPolicyServerLifecycle:
    """Pin that ``PolicyServer.close()`` / ``__exit__`` actually release the OS port."""

    def test_close_releases_bound_port(self):
        port = _find_free_port()
        server = PolicyServer(MockPolicy(), host="127.0.0.1", port=port)
        try:
            assert not _can_bind("127.0.0.1", port), "port must be held while server is alive"
        finally:
            server.close()
        assert _can_bind("127.0.0.1", port), "port must be reusable after close()"

    def test_close_is_idempotent(self):
        port = _find_free_port()
        server = PolicyServer(MockPolicy(), host="127.0.0.1", port=port)
        server.close()
        server.close()
        server.close()
        assert _can_bind("127.0.0.1", port)

    def test_context_manager_releases_port_on_exit(self):
        port = _find_free_port()
        with PolicyServer(MockPolicy(), host="127.0.0.1", port=port):
            assert not _can_bind("127.0.0.1", port)
        assert _can_bind("127.0.0.1", port)

    def test_context_manager_releases_port_when_body_raises(self):
        port = _find_free_port()
        with pytest.raises(RuntimeError, match="boom"):
            with PolicyServer(MockPolicy(), host="127.0.0.1", port=port):
                raise RuntimeError("boom")
        assert _can_bind("127.0.0.1", port)

    @pytest.mark.timeout(10)
    def test_start_server_releases_port_after_run_returns(self):
        """``start_server`` is the documented one-shot entry point. Without the
        context-manager wrap its bound port leaks until interpreter exit, so a
        second invocation in the same process hits ``Address already in use``.
        """
        port = _find_free_port()
        thread = threading.Thread(
            target=PolicyServer.start_server,
            kwargs={"policy": MockPolicy(), "port": port, "host": "127.0.0.1"},
            daemon=True,
        )
        thread.start()
        time.sleep(0.3)  # let the bind settle

        with PolicyClient(host="127.0.0.1", port=port, timeout_ms=5000) as client:
            client.kill_server()
        thread.join(timeout=3)
        assert not thread.is_alive(), "start_server thread must exit after kill_server()"
        assert _can_bind("127.0.0.1", port), "start_server must release the port on exit"


class TestPolicyClientLifecycle:
    """Pin that ``PolicyClient.__del__`` survives interpreter-shutdown attribute teardown."""

    def test_close_is_idempotent(self):
        client = PolicyClient(host="127.0.0.1", port=_find_free_port(), timeout_ms=100)
        client.close()
        client.close()
        client.close()
        assert client.socket.closed

    def test_context_manager_closes_client(self):
        with PolicyClient(host="127.0.0.1", port=_find_free_port(), timeout_ms=100) as client:
            assert not client.socket.closed
        assert client.socket.closed

    def test_del_does_not_raise_when_socket_attribute_missing(self):
        """Simulate interpreter teardown clearing ``self.socket`` before ``__del__``.

        Closes the socket explicitly first so ``context.term()`` does not depend
        on GC timing (CPython refcount vs PyPy / Jython tracing GC) to release
        the socket before the term() call inside ``close()``.
        """
        client = PolicyClient(host="127.0.0.1", port=_find_free_port(), timeout_ms=100)
        client.socket.close(linger=0)
        del client.socket
        client.__del__()  # must not raise

    def test_del_does_not_raise_when_context_attribute_missing(self):
        """Simulate interpreter teardown clearing ``self.context`` before ``__del__``."""
        client = PolicyClient(host="127.0.0.1", port=_find_free_port(), timeout_ms=100)
        client.socket.close(linger=0)  # close socket while we still have it
        del client.context
        client.__del__()  # must not raise

    def test_del_does_not_raise_on_partially_initialized_client(self):
        """``__init__`` raising mid-way still triggers ``__del__`` via GC; the
        partially-constructed instance must not crash on cleanup."""
        captured: dict[str, PolicyClient] = {}

        class _FailingClient(PolicyClient):
            def _init_socket(self) -> None:
                # Capture self before the raise so the test owns the partially-
                # constructed instance regardless of GC timing on this interpreter.
                captured["instance"] = self
                raise RuntimeError("simulated init failure")

        with pytest.raises(RuntimeError, match="simulated init failure"):
            _FailingClient(host="127.0.0.1", port=_find_free_port(), timeout_ms=100)

        captured["instance"].__del__()  # must not raise


@pytest.mark.parametrize("attempts", [1, 3])
def test_client_closes_after_timeouts(attempts):
    """Undelivered timed-out requests must not block close()."""
    code = f"""
import socket
import zmq
from gr00t.policy.server_client import PolicyClient
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
client = PolicyClient(host="127.0.0.1", port=port, timeout_ms=20)
for _ in range({attempts}):
    try:
        client.call_endpoint("ping", requires_input=False)
    except zmq.Again:
        pass
    else:
        raise AssertionError("Expected an unavailable-server timeout")
print("timeouts complete; closing client", flush=True)
client.close()
assert client.context.closed
client.close()
print("close completed", flush=True)
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"Client close did not finish: {error.stdout!r}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "close completed" in result.stdout


def test_client_recovers_when_server_starts_after_timeout():
    """Retiring a failed connection preserves subsequent public RPC calls."""
    port = _find_free_port()
    client = PolicyClient(host="127.0.0.1", port=port, timeout_ms=500)
    retired_socket = client.socket
    try:
        with pytest.raises(zmq.Again):
            client.call_endpoint("ping", requires_input=False)
        assert retired_socket.closed

        with PolicyServer(MockPolicy(), host="127.0.0.1", port=port) as server:
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            time.sleep(0.3)
            try:
                assert client.ping()
                assert client.reset() == {"reset_count": 1}
            finally:
                client.kill_server()
                thread.join(timeout=2)
            assert not thread.is_alive()
    finally:
        retired_socket.close(linger=0)
        client.close()


def _serve(model_identity=None):
    """A running server (context-managed) and a connected client."""
    port = _find_free_port()
    server = PolicyServer(MockPolicy(), host="127.0.0.1", port=port, model_identity=model_identity)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    time.sleep(0.3)  # give ZMQ socket time to bind
    return server, thread, PolicyClient(host="127.0.0.1", port=port, timeout_ms=5000)


@pytest.mark.timeout(30)
class TestModelIdentity:
    """Clients can ask which model a server is serving."""

    def test_endpoint_when_given(self):
        server, thread, client = _serve(model_identity="sha256:abc")
        with server, client:
            try:
                assert client.call_endpoint("get_model_identity", requires_input=False) == (
                    "sha256:abc"
                )
            finally:
                client.kill_server()
                thread.join(timeout=2)

    def test_no_endpoint_by_default(self):
        server, thread, client = _serve()
        with server, client:
            try:
                with pytest.raises(RuntimeError, match="Unknown endpoint"):
                    client.call_endpoint("get_model_identity", requires_input=False)
            finally:
                client.kill_server()
                thread.join(timeout=2)

    def test_checkpoint_identity(self, tmp_path):
        from gr00t.policy.server_client import checkpoint_identity

        (tmp_path / "sub").mkdir()
        (tmp_path / "model.safetensors").write_bytes(b"weights")
        (tmp_path / "sub" / "config.json").write_bytes(b"{}")
        first = checkpoint_identity(str(tmp_path), "new_embodiment")
        assert first.startswith("sha256:") and len(first) == len("sha256:") + 64
        assert checkpoint_identity(str(tmp_path), "new_embodiment") == first
        assert checkpoint_identity(str(tmp_path), "other_embodiment") != first
        (tmp_path / "model.safetensors").write_bytes(b"retrained")
        assert checkpoint_identity(str(tmp_path), "new_embodiment") != first
