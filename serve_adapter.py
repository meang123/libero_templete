"""Adapter server: loads one adapter file and answers the runner (contracts/adapter-protocol.md 5, contracts/cli.md).

Runs in the model's environment. Imports only wire.py next to it, the standard library and numpy.
Usage: python serve_adapter.py --adapter <file> [--host 127.0.0.1] [--port 8400]
       python serve_adapter.py --adapter <file> --check   (one act() on a fake observation, then exit 0 or 1)
"""

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import sys
import time
import traceback

import numpy as np

import wire

# What LIBERO gives the runner at 256 px (keys, shapes, dtypes), used only by --check.
CHECK_OBS = {
    "agentview_image": ((256, 256, 3), np.uint8),
    "robot0_eye_in_hand_image": ((256, 256, 3), np.uint8),
    "robot0_joint_pos": ((7,), np.float64),
    "robot0_joint_pos_cos": ((7,), np.float64),
    "robot0_joint_pos_sin": ((7,), np.float64),
    "robot0_joint_vel": ((7,), np.float64),
    "robot0_eef_pos": ((3,), np.float64),
    "robot0_eef_quat": ((4,), np.float64),
    "robot0_gripper_qpos": ((2,), np.float64),
    "robot0_gripper_qvel": ((2,), np.float64),
    "robot0_proprio-state": ((39,), np.float64),
}
CHECK_INSTRUCTION = "pick up the alphabet soup and place it in the basket"
CHECK_SEED = 12345
HASH_KEY = "kit_adapter_sha256"  # added to info() by this server; an adapter may not set it


def load_adapter(path: str):
    spec = importlib.util.spec_from_file_location("kit_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Adapter()


def adapter_sha256(adapter_path: str) -> str:
    """One sha256 over the adapter file, this file and wire.py (each: base name, NUL, bytes): an edit changes info()."""
    h = hashlib.sha256()
    for path in (adapter_path, os.path.abspath(__file__), wire.__file__):
        with open(path, "rb") as f:
            h.update(os.path.basename(path).encode("utf-8") + b"\0" + f.read())
    return h.hexdigest()


def split_result(result, uses_seed: bool):
    """act()'s return value -> (actions array, used seed or None)."""
    if uses_seed:
        if not (isinstance(result, tuple) and len(result) == 2):
            raise ValueError("info() says uses_seed, so act() must return (actions, used_seed)")
        actions, used = result
        if used is not None and (isinstance(used, (bool, np.bool_)) or not isinstance(used, (int, np.integer))):
            raise ValueError("act() returned used_seed {!r} of type {}; it must be an integer".format(
                used, type(used).__name__))
        used = None if used is None else int(used)
    else:
        actions, used = result, None
    actions = np.asarray(actions)
    if actions.dtype.kind not in "iuf":
        raise ValueError("act() returned actions of dtype {}; return real numbers, for example "
                         "np.asarray(actions, dtype=np.float32)".format(actions.dtype))
    return actions, used


def reply(adapter, info: dict, kind: str, fields: dict, arrays: dict):
    """The message that answers one request."""
    if kind == "hello":
        return "info", {"protocol": wire.PROTOCOL, "info": info}, None
    if kind != "act":
        return "error", {"message": "unknown message type {!r}".format(kind)}, None
    try:
        result = adapter.act(arrays, fields["instruction"], fields["seed"], fields["episode_start"])
        actions, used = split_result(result, info["uses_seed"])
    except Exception as e:  # the adapter's failure goes back to the runner; the server stays up
        traceback.print_exc()
        return "error", {"message": "{}: {}".format(type(e).__name__, e)}, None
    return "actions", {"used_seed": used}, {"actions": actions}


def serve(adapter, info: dict, host: str, port: int) -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(1)
    print("ready on {}:{}".format(host, server.getsockname()[1]), flush=True)
    while True:
        conn, peer = server.accept()
        with conn:
            try:
                while True:
                    message = wire.recv(conn)
                    wire.send(conn, *reply(adapter, info, *message))
            except (wire.WireError, OSError) as e:
                print("connection from {} ended: {}".format(peer, e), file=sys.stderr, flush=True)
            except Exception:  # anything else ends this connection only; the server keeps serving
                print("connection from {} dropped after an unexpected error:".format(peer), file=sys.stderr)
                traceback.print_exc()


def check(adapter, info: dict) -> int:
    rng = np.random.default_rng(0)
    obs = {k: (rng.integers(0, 256, size=shape, dtype=dtype) if dtype == np.uint8 else np.zeros(shape, dtype))
           for k, (shape, dtype) in CHECK_OBS.items()}
    obs["robot0_eef_quat"][3] = 1.0
    answers = []
    for _ in range(2 if info["uses_seed"] else 1):  # with uses_seed, the same seed must give the same actions
        start = time.monotonic()
        try:
            fresh = {k: v.copy() for k, v in obs.items()}
            answers.append(split_result(adapter.act(fresh, CHECK_INSTRUCTION, CHECK_SEED, True), info["uses_seed"]))
        except Exception as e:
            traceback.print_exc()
            print("check failed: {}: {}".format(type(e).__name__, e))
            return 1
        ms = (time.monotonic() - start) * 1000
        problem = wire.check_actions(answers[-1][0], answers[-1][1], CHECK_SEED, info["uses_seed"])
        if problem:
            print("check failed: " + problem)
            return 1
    actions = answers[0][0]
    if info["uses_seed"]:
        again = answers[1][0]
        if not (again.shape == actions.shape and again.dtype == actions.dtype and again.tobytes() == actions.tobytes()):
            print("seed가 표본 추출을 고정하지 않는다: 같은 seed로 두 번 물었는데 행동이 다르다. 고정할 수 없으면 uses_seed를 False로 둔다.\n"
                  "check failed: the seed does not fix the sampling (two act() calls with seed {} returned different "
                  "actions); set uses_seed to False if it cannot be fixed".format(CHECK_SEED))
            return 1
    print("check ok: {} actions per request, dtype {}, act() took {:.1f} ms, {}; info {}".format(
        len(actions), actions.dtype, ms,
        "seed check passed (the same seed gave the same actions twice)" if info["uses_seed"]
        else "seed check skipped (uses_seed is False)", json.dumps(info, ensure_ascii=False)))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--adapter", required=True, help="adapter file with an Adapter class")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8400, help="0 picks a free port (printed in the ready line)")
    p.add_argument("--check", action="store_true", help="call act() once on a fake observation and exit")
    args = p.parse_args(argv)
    adapter = load_adapter(args.adapter)
    info = adapter.info()
    problem = wire.check_info(info) or (
        "info() must not set {!r}: serve_adapter.py adds it".format(HASH_KEY) if HASH_KEY in info else "")
    if problem:
        print("어댑터의 info()가 규약에 맞지 않아 서버를 열지 않는다.\n" + problem, file=sys.stderr)
        return 2
    info = dict(info, **{HASH_KEY: adapter_sha256(args.adapter)})
    if args.check:
        return check(adapter, info)
    try:
        serve(adapter, info, args.host, args.port)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
