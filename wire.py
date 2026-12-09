"""Frames between the runner and an adapter server (contracts/adapter-protocol.md, protocol 1).

A frame is a 4-byte header length H and an 8-byte body length B (unsigned big-endian), H bytes of UTF-8 JSON
{"type", "fields", "arrays"}, then the raw C-order bytes of the arrays in list order. Arrays keep their dtype and every
bit. Standard library and numpy only, Python 3.8 or later: the adapter side runs in the model's own environment.
"""

import json
import math
import struct

import numpy as np

PROTOCOL = 1
MAX_FRAME = 1 << 30  # bytes of header + body
REQUIRED_INFO = (("model", str), ("checkpoint", str), ("uses_seed", bool))
_PREFIX = struct.Struct(">IQ")


class WireError(Exception):
    """A frame that breaks the protocol, or a connection that ended before a whole frame arrived."""


def _sendable(name, a):
    if a.dtype.hasobject or a.dtype.kind == "V" or a.dtype.itemsize == 0:
        raise WireError("array {} has dtype {}, which the protocol does not carry".format(name, a.dtype))
    return a


def send(sock, kind, fields, arrays=None):
    """Sends one frame. `fields` must be JSON values; `arrays` maps names to numpy arrays."""
    specs, blobs = [], []
    for name, a in (arrays or {}).items():
        a = _sendable(name, np.asarray(a))
        blob = a.tobytes(order="C")
        specs.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape), "nbytes": len(blob)})
        blobs.append(blob)
    head = json.dumps({"type": kind, "fields": fields, "arrays": specs}, ensure_ascii=False).encode("utf-8")
    body = sum(len(b) for b in blobs)
    if len(head) + body > MAX_FRAME:
        raise WireError("frame of {} bytes is over the {} byte limit".format(len(head) + body, MAX_FRAME))
    sock.sendall(b"".join([_PREFIX.pack(len(head), body), head] + blobs))


def _read(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:])
        if k == 0:
            raise WireError("connection closed after {} of {} bytes".format(got, n))
        got += k
    return buf


def _layout(spec):
    try:
        name, dtype = str(spec["name"]), np.dtype(spec["dtype"])
        shape, nbytes = tuple(int(n) for n in spec["shape"]), int(spec["nbytes"])
    except (KeyError, TypeError, ValueError) as e:
        raise WireError("bad array entry {!r}: {}".format(spec, e))
    _sendable(name, np.empty(0, dtype))
    if any(n < 0 for n in shape) or nbytes != dtype.itemsize * math.prod(shape):
        raise WireError("array {}: {} bytes do not fit dtype {} and shape {}".format(name, nbytes, dtype, shape))
    return name, dtype, shape, nbytes


def recv(sock):
    """Receives one frame -> (type, fields, arrays). Received arrays are writable."""
    h, b = _PREFIX.unpack(bytes(_read(sock, _PREFIX.size)))
    if h + b > MAX_FRAME:
        raise WireError("frame of {} bytes is over the {} byte limit".format(h + b, MAX_FRAME))
    try:
        head = json.loads(bytes(_read(sock, h)).decode("utf-8"))
        kind, fields, specs = head["type"], head["fields"], head["arrays"]
        if not (isinstance(kind, str) and isinstance(fields, dict) and isinstance(specs, list)):
            raise TypeError("type must be a string, fields an object and arrays a list")
    except (ValueError, KeyError, TypeError) as e:
        raise WireError("bad frame header: {}".format(e))
    layout = [_layout(s) for s in specs]
    if sum(entry[3] for entry in layout) != b:
        raise WireError("array sizes add up to {} bytes but the body has {}".format(sum(e[3] for e in layout), b))
    body = _read(sock, b)
    arrays, offset = {}, 0
    for name, dtype, shape, nbytes in layout:
        count = nbytes // dtype.itemsize
        arrays[name] = np.frombuffer(body, dtype=dtype, count=count, offset=offset).reshape(shape)
        offset += nbytes
    return kind, fields, arrays


def check_info(info) -> str:
    """'' if an adapter's info() has the required keys and is JSON, else what is wrong (adapter-protocol 1)."""
    if not isinstance(info, dict):
        return "info() must return a dict, got {}".format(type(info).__name__)
    for key, kind in REQUIRED_INFO:
        if not isinstance(info.get(key), kind):
            return "info() needs {!r} of type {}, got {!r}".format(key, kind.__name__, info.get(key))
    try:
        json.dumps(info)
    except (TypeError, ValueError) as e:
        return "info() must hold JSON values only: {}".format(e)
    return ""


def check_actions(actions, used_seed, seed, uses_seed) -> str:
    """'' if an adapter's answer follows adapter-protocol 4, else what is wrong."""
    if not isinstance(actions, np.ndarray) or actions.ndim != 2 or actions.shape[1] != 7:
        return "actions must have shape (N, 7), got {}".format(getattr(actions, "shape", type(actions).__name__))
    if actions.shape[0] == 0:
        return "the adapter returned no actions (N = 0)"
    if actions.dtype.kind not in "iuf":
        return "actions must be real numbers, got dtype {}".format(actions.dtype)
    if not np.all(np.isfinite(actions)):
        return "actions hold values that are not finite"
    if uses_seed and used_seed != seed:
        return "the adapter says uses_seed but used seed {!r}, not the seed {} it was sent".format(used_seed, seed)
    return ""
