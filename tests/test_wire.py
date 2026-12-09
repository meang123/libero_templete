"""wire.py: frames keep every array bit for bit and refuse frames that break the protocol (adapter-protocol 2)."""

import json
import socket
import struct

import numpy as np
import pytest

import wire


@pytest.fixture
def pair():
    a, b = socket.socketpair()
    yield a, b
    a.close()
    b.close()


def _raw(sock, head: dict, body: bytes = b"") -> None:
    h = json.dumps(head).encode("utf-8")
    sock.sendall(struct.pack(">IQ", len(h), len(body)) + h + body)


def test_arrays_round_trip_bit_for_bit(pair):
    rng = np.random.default_rng(0)
    arrays = {
        "image": rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8),
        "chunk": rng.normal(size=(10, 7)),
        "f32": rng.normal(size=(4, 3)).astype(np.float32),
        "i64": np.arange(-3, 3, dtype=np.int64),
        "scalar": np.array(2.5),
        "empty": np.zeros((0, 7)),
        "strided": rng.normal(size=(6, 8))[::2, ::-3],
        "big_endian": np.arange(5, dtype=">f8"),
    }
    assert not arrays["strided"].flags.c_contiguous
    wire.send(pair[0], "act", {}, arrays)
    kind, fields, got = wire.recv(pair[1])
    assert kind == "act" and fields == {}
    assert list(got) == list(arrays)
    for name, a in arrays.items():
        assert got[name].dtype == a.dtype and got[name].shape == a.shape, name
        assert got[name].tobytes() == a.tobytes(), name
    got["image"][0, 0, 0] = 1  # received arrays are writable (an adapter may change them in place)


def test_fields_round_trip(pair):
    fields = {"instruction": "알파벳 수프를 바구니에", "seed": 2 ** 31 - 1, "episode_start": True, "used_seed": None,
              "info": {"model": "m", "uses_seed": False, "sizes": [1, 2]}}
    wire.send(pair[0], "hello", fields, None)
    assert wire.recv(pair[1]) == ("hello", fields, {})


def test_nbytes_that_do_not_fit_the_shape(pair):
    _raw(pair[0], {"type": "act", "fields": {}, "arrays": [{"name": "a", "dtype": "<f8", "shape": [2], "nbytes": 8}]},
         b"\0" * 8)
    with pytest.raises(wire.WireError):
        wire.recv(pair[1])


def test_nbytes_sum_unlike_body_length(pair):
    _raw(pair[0], {"type": "act", "fields": {}, "arrays": [{"name": "a", "dtype": "<f8", "shape": [1], "nbytes": 8}]},
         b"\0" * 16)
    with pytest.raises(wire.WireError):
        wire.recv(pair[1])


def test_object_dtype_is_refused_both_ways(pair):
    with pytest.raises(wire.WireError):
        wire.send(pair[0], "act", {}, {"a": np.array([1, "x"], dtype=object)})
    _raw(pair[0], {"type": "act", "fields": {}, "arrays": [{"name": "a", "dtype": "|O", "shape": [1], "nbytes": 8}]},
         b"\0" * 8)
    with pytest.raises(wire.WireError):
        wire.recv(pair[1])


def test_frame_over_one_gib_is_refused_before_reading_it(pair):
    pair[0].sendall(struct.pack(">IQ", 10, 2 ** 30))
    with pytest.raises(wire.WireError):
        wire.recv(pair[1])


def test_stream_cut_mid_frame(pair):
    h = json.dumps({"type": "act", "fields": {}, "arrays": [{"name": "a", "dtype": "|u1", "shape": [100],
                                                            "nbytes": 100}]}).encode()
    pair[0].sendall(struct.pack(">IQ", len(h), 100) + h + b"\0" * 40)
    pair[0].close()
    with pytest.raises(wire.WireError):
        wire.recv(pair[1])


def test_closed_before_any_frame(pair):
    pair[0].close()
    with pytest.raises(wire.WireError):
        wire.recv(pair[1])


def test_check_info():
    assert wire.check_info({"model": "m", "checkpoint": "c", "uses_seed": True, "extra": [1]}) == ""
    assert "checkpoint" in wire.check_info({"model": "m", "uses_seed": True})
    assert "uses_seed" in wire.check_info({"model": "m", "checkpoint": "c", "uses_seed": "yes"})
    assert wire.check_info({"model": "m", "checkpoint": "c", "uses_seed": True, "x": np.float32(1)}) != ""
    assert wire.check_info(["model"]) != ""


def test_check_actions():
    ok = np.zeros((3, 7))
    assert wire.check_actions(ok, 5, 5, True) == ""
    assert wire.check_actions(ok, None, 5, False) == ""
    assert wire.check_actions(np.zeros((3, 6)), 5, 5, True) != ""
    assert wire.check_actions(np.zeros(7), 5, 5, True) != ""
    assert wire.check_actions(np.zeros((0, 7)), 5, 5, True) != ""
    bad = ok.copy()
    bad[1, 2] = np.nan
    assert wire.check_actions(bad, 5, 5, True) != ""
    assert wire.check_actions(ok, 6, 5, True) != ""
    assert wire.check_actions(ok, None, 5, True) != ""
    assert wire.check_actions(ok.astype(bool), None, 5, False) != ""


@pytest.mark.parametrize("head", [
    {"type": "act", "fields": {}, "arrays": 5},
    {"type": "act", "fields": {}, "arrays": None},
    {"type": "act", "fields": [], "arrays": []},
    {"type": 3, "fields": {}, "arrays": []},
    {"type": "act", "fields": {}, "arrays": [5]},
    ["act", {}, []],
])
def test_malformed_header_is_a_wire_error(pair, head):
    _raw(pair[0], head)
    with pytest.raises(wire.WireError):
        wire.recv(pair[1])
