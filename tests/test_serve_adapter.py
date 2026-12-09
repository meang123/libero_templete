"""serve_adapter.py: hello/info, act, error replies, reconnects and --check (adapter-protocol 3 and 5)."""

import os
import socket
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import wire
from conftest import KIT, start_server

OBS = {"agentview_image": np.zeros((256, 256, 3), np.uint8),
       "robot0_eye_in_hand_image": np.zeros((256, 256, 3), np.uint8),
       "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
       "robot0_gripper_qpos": np.zeros(2)}


def _adapter(tmp_path, body: str) -> str:
    path = tmp_path / "adapter.py"
    path.write_text("import numpy as np\n\n" + textwrap.dedent(body), encoding="utf-8")
    return str(path)


def _ask(sock, kind, fields, arrays=None):
    wire.send(sock, kind, fields, arrays)
    return wire.recv(sock)


@pytest.fixture
def server():
    procs = []

    def start(adapter):
        proc, port = start_server(adapter)
        procs.append(proc)
        return socket.create_connection(("127.0.0.1", port), timeout=30), port

    yield start
    for p in procs:
        p.kill()
        p.communicate()


def test_hello_and_act_with_fake_single(server):
    sock, _ = server(KIT / "adapters" / "fake_single.py")
    kind, fields, _ = _ask(sock, "hello", {"protocol": wire.PROTOCOL})
    assert kind == "info" and fields["protocol"] == wire.PROTOCOL
    assert wire.check_info(fields["info"]) == "" and fields["info"]["uses_seed"] is True
    kind, fields, arrays = _ask(sock, "act", {"instruction": "x", "seed": 123, "episode_start": True}, OBS)
    assert kind == "actions" and fields["used_seed"] == 123
    assert arrays["actions"].shape == (1, 7)
    again = _ask(sock, "act", {"instruction": "x", "seed": 123, "episode_start": True}, OBS)[2]["actions"]
    assert again.tobytes() == arrays["actions"].tobytes()  # the action is a function of the seed
    sock.close()


def test_fake_chunk_returns_eight_without_seed(server):
    sock, _ = server(KIT / "adapters" / "fake_chunk.py")
    assert _ask(sock, "hello", {"protocol": 1})[1]["info"]["uses_seed"] is False
    kind, fields, arrays = _ask(sock, "act", {"instruction": "x", "seed": 5, "episode_start": True}, OBS)
    assert kind == "actions" and fields["used_seed"] is None and arrays["actions"].shape == (8, 7)
    sock.close()


def test_adapter_exception_becomes_error_and_server_lives(server, tmp_path):
    sock, _ = server(_adapter(tmp_path, """
        class Adapter:
            def __init__(self):
                self.calls = 0
            def info(self):
                return {"model": "flaky", "checkpoint": "-", "uses_seed": False}
            def act(self, obs, instruction, seed, episode_start):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("model fell over")
                return np.zeros((2, 7))
        """))
    kind, fields, _ = _ask(sock, "act", {"instruction": "x", "seed": 1, "episode_start": True}, OBS)
    assert kind == "error" and "RuntimeError" in fields["message"] and "model fell over" in fields["message"]
    assert _ask(sock, "act", {"instruction": "x", "seed": 1, "episode_start": False}, OBS)[0] == "actions"
    sock.close()


def test_uses_seed_without_pair_is_an_error(server, tmp_path):
    sock, _ = server(_adapter(tmp_path, """
        class Adapter:
            def info(self):
                return {"model": "m", "checkpoint": "-", "uses_seed": True}
            def act(self, obs, instruction, seed, episode_start):
                return np.zeros((1, 7))
        """))
    kind, fields, _ = _ask(sock, "act", {"instruction": "x", "seed": 1, "episode_start": True}, OBS)
    assert kind == "error" and "used_seed" in fields["message"]
    sock.close()


def test_missing_required_key_does_not_start(tmp_path):
    path = _adapter(tmp_path, """
        class Adapter:
            def info(self):
                return {"model": "m", "uses_seed": False}
            def act(self, obs, instruction, seed, episode_start):
                return np.zeros((1, 7))
        """)
    out = subprocess.run([sys.executable, str(KIT / "serve_adapter.py"), "--adapter", path, "--port", "0"],
                         capture_output=True, text=True, timeout=60, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert out.returncode != 0 and "ready on" not in out.stdout and "checkpoint" in out.stderr


def test_reconnect_after_disconnect(server):
    sock, port = server(KIT / "adapters" / "fake_single.py")
    _ask(sock, "hello", {"protocol": 1})
    sock.close()
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    assert _ask(sock, "act", {"instruction": "x", "seed": 9, "episode_start": True}, OBS)[0] == "actions"
    sock.close()


def test_broken_frame_drops_only_that_connection(server):
    sock, port = server(KIT / "adapters" / "fake_single.py")
    sock.sendall(b"\0\0\0\x05" + b"\0" * 8 + b"nojso")
    assert sock.recv(1) == b""  # the server closed this connection
    sock.close()
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    assert _ask(sock, "hello", {"protocol": 1})[0] == "info"
    sock.close()


def _check(adapter):
    return subprocess.run([sys.executable, str(KIT / "serve_adapter.py"), "--adapter", str(adapter), "--check"],
                          capture_output=True, text=True, timeout=120,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def test_check_passes_for_the_fake_adapters():
    for name, n in (("fake_single.py", 1), ("fake_chunk.py", 8)):
        out = _check(KIT / "adapters" / name)
        assert out.returncode == 0, out.stdout + out.stderr
        assert "check ok" in out.stdout and "{} actions".format(n) in out.stdout and " ms" in out.stdout


def test_check_fails_on_wrong_shape_and_wrong_seed(tmp_path):
    for body, needle in (("return np.zeros((2, 6)), seed", "(N, 7)"), ("return np.zeros((1, 7)), seed + 1", "seed")):
        path = _adapter(tmp_path, "class Adapter:\n"
                                  "    def info(self):\n"
                                  "        return {'model': 'm', 'checkpoint': '-', 'uses_seed': True}\n"
                                  "    def act(self, obs, instruction, seed, episode_start):\n"
                                  "        " + body + "\n")
        out = _check(path)
        assert out.returncode == 1 and needle in out.stdout + out.stderr, out.stdout + out.stderr


def _kit_sha(adapter_path):
    import hashlib
    h = hashlib.sha256()
    for p in (adapter_path, KIT / "serve_adapter.py", KIT / "wire.py"):
        h.update(os.path.basename(str(p)).encode("utf-8") + b"\0" + open(str(p), "rb").read())
    return h.hexdigest()


def test_info_carries_the_adapter_and_server_code_hash(server):
    adapter = KIT / "adapters" / "fake_single.py"
    sock, _ = server(adapter)
    info = _ask(sock, "hello", {"protocol": 1})[1]["info"]
    assert info["kit_adapter_sha256"] == _kit_sha(adapter)
    sock.close()
    out = _check(adapter)
    assert _kit_sha(adapter) in out.stdout


def test_adapter_may_not_set_the_hash_key_itself(tmp_path):
    path = _adapter(tmp_path, "class Adapter:\n"
                              "    def info(self):\n"
                              "        return {'model': 'm', 'checkpoint': '-', 'uses_seed': False,"
                              " 'kit_adapter_sha256': 'x'}\n"
                              "    def act(self, obs, instruction, seed, episode_start):\n"
                              "        return np.zeros((1, 7))\n")
    out = _check(path)
    assert out.returncode != 0 and "kit_adapter_sha256" in out.stderr


def test_malformed_header_drops_the_connection_not_the_server(server):
    import json
    import struct
    sock, port = server(KIT / "adapters" / "fake_single.py")
    head = json.dumps({"type": "act", "fields": {}, "arrays": 5}).encode()
    sock.sendall(struct.pack(">IQ", len(head), 0) + head)
    assert sock.recv(1) == b""
    sock.close()
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    assert _ask(sock, "hello", {"protocol": 1})[0] == "info"
    sock.close()


def test_check_requires_the_seed_to_fix_the_actions(tmp_path):
    path = _adapter(tmp_path, "class Adapter:\n"
                              "    def info(self):\n"
                              "        return {'model': 'm', 'checkpoint': '-', 'uses_seed': True}\n"
                              "    def act(self, obs, instruction, seed, episode_start):\n"
                              "        return np.random.default_rng().normal(size=(2, 7)) * 0.1, seed\n")
    out = _check(path)
    assert out.returncode == 1 and "uses_seed" in out.stdout and "seed" in out.stdout, out.stdout + out.stderr
    ok = _check(KIT / "adapters" / "fake_single.py")
    assert ok.returncode == 0 and "seed check passed" in ok.stdout


@pytest.mark.parametrize("used", ["5.0", "True", "'5'"])
def test_used_seed_that_is_not_an_integer_is_an_error(server, tmp_path, used):
    sock, _ = server(_adapter(tmp_path, "class Adapter:\n"
                                        "    def info(self):\n"
                                        "        return {'model': 'm', 'checkpoint': '-', 'uses_seed': True}\n"
                                        "    def act(self, obs, instruction, seed, episode_start):\n"
                                        "        return np.zeros((1, 7)), " + used + "\n"))
    kind, fields, _ = _ask(sock, "act", {"instruction": "x", "seed": 5, "episode_start": True}, OBS)
    assert kind == "error" and "used_seed" in fields["message"]
    sock.close()


@pytest.mark.parametrize("dtype,name", [("'V4'", "V4"), ("bool", "bool"), ("complex", "complex")])
def test_actions_that_are_not_real_numbers_get_an_error_naming_the_dtype(server, tmp_path, dtype, name):
    sock, _ = server(_adapter(tmp_path, "class Adapter:\n"
                                        "    def info(self):\n"
                                        "        return {'model': 'm', 'checkpoint': '-', 'uses_seed': False}\n"
                                        "    def act(self, obs, instruction, seed, episode_start):\n"
                                        "        return np.zeros((1, 7), dtype=" + dtype + ")\n"))
    kind, fields, _ = _ask(sock, "act", {"instruction": "x", "seed": 5, "episode_start": True}, OBS)
    assert kind == "error" and name in fields["message"], fields
    sock.close()
