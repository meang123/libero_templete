"""Puts the kit folder on sys.path, keeps bytecode out of the kit; adapter servers and a fake LIBERO env for tests."""

import os
import pathlib
import select
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True  # no __pycache__ in the kit from the modules the tests import

TESTS = pathlib.Path(__file__).resolve().parent
KIT = TESTS.parent
for p in (KIT, TESTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def start_server(adapter, *extra, timeout=60.0):
    """serve_adapter.py on a free port in this Python -> (process, port). The caller kills the process."""
    proc = subprocess.Popen(
        [sys.executable, str(KIT / "serve_adapter.py"), "--adapter", str(adapter), "--port", "0"] + list(extra),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    line = proc.stdout.readline() if ready else ""
    if not line.startswith("ready on "):
        proc.kill()
        out, err = proc.communicate()
        raise AssertionError("server did not start: {!r} {} {}".format(line, out, err))
    return proc, int(line.strip().rsplit(":", 1)[1])


class FakeProblem:
    """The parts of LIBERO's problem env (`env.env`) that the runner reads."""

    def __init__(self, objects, goal_state):
        self.parsed_problem = {"goal_state": goal_state}
        self.objects_dict = {o: SimpleNamespace(root_body=o + "_main") for o in objects}
        ids = {o + "_main": i for i, o in enumerate(objects)}
        self.sim = SimpleNamespace(model=SimpleNamespace(body_name2id=ids.__getitem__),
                                   data=SimpleNamespace(body_xpos=np.zeros((len(objects), 3)),
                                                        body_xquat=np.tile([1.0, 0.0, 0.0, 0.0], (len(objects), 1))))
        self.inside = set()

    def _eval_predicate(self, atom):
        return atom[0] == "in" and atom[1] in self.inside

    def _check_success(self):  # LIBERO's official rule: every goal atom holds
        return all(self._eval_predicate(a) for a in self.parsed_problem["goal_state"])


class FakeEnv:
    """Stand-in for LIBERO's OffScreenRenderEnv that records every call.

    `events` maps the index of an env.step call (counted from set_init_state) to ("put", object) = the object is now
    in the basket, ("move", object, dx) = the object moves dx along x, or ("raise", message) = the simulator raises.
    done is `env.env._check_success()` after each step, as in LIBERO, so the runner's or-over-copies override applies.
    """

    def __init__(self, objects, goal_state, events=None, language="pick the alphabet soup and place it in the basket"):
        self.env = FakeProblem(objects, goal_state)
        self.objects = list(objects)
        self.events = dict(events or {})
        self.language_instruction = language
        self.calls = []
        self.n = 0

    def obs(self):
        k = self.n
        return {"agentview_image": np.full((256, 256, 3), k % 256, np.uint8),
                "robot0_eye_in_hand_image": np.full((256, 256, 3), (k + 1) % 256, np.uint8),
                "robot0_eef_pos": np.array([float(k), 0.0, 0.0]), "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.zeros(2), "robot0_proprio-state": np.full(39, float(k)),
                "alphabet_soup_1_pos": np.zeros(3), "object-state": np.zeros(98)}

    def seed(self, seed):
        self.calls.append(("seed", seed))

    def reset(self):
        self.calls.append(("reset",))
        self.n = 0

    def set_init_state(self, state):
        self.calls.append(("set_init_state",))
        return self.obs()

    def step(self, action):
        self.calls.append(("step", action))
        event = self.events.get(self.n, ())
        self.n += 1
        if event[:1] == ("raise",):
            raise RuntimeError(event[1])
        if event[:1] == ("put",):
            self.env.inside.add(event[1])
        if event[:1] == ("move",):
            self.env.sim.data.body_xpos[self.objects.index(event[1]), 0] += event[2]
        return self.obs(), 0.0, self.env._check_success(), {}

    def close(self):
        self.calls.append(("close",))
