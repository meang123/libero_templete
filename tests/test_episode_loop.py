"""episode_loop.py with a fake env (no simulator): 003's episode rules with the adapter's batch size (research R1)."""

import numpy as np
import pytest

import episode_loop as L
from conftest import FakeEnv

GOAL = [["in", "alphabet_soup_1", "basket_1_contain_region"]]
OBJECTS = ["alphabet_soup_1", "basket_1"]
WAIT = 10


class Client:
    """Records each request with the env step count at that moment; answers n actions per request."""

    def __init__(self, env, n=1, uses_seed=True, seed_shift=0, answer=None):
        self.env, self.n, self.uses_seed, self.seed_shift, self.answer = env, n, uses_seed, seed_shift, answer
        self.requests = []

    def act(self, obs, instruction, seed, episode_start):
        self.requests.append({"t": self.env.n, "obs": obs, "instruction": instruction, "seed": seed,
                              "episode_start": episode_start})
        if self.answer is not None:
            return self.answer
        actions = np.full((self.n, 7), 0.01 * len(self.requests))
        actions[:, 6] = -1.0
        return actions, (seed + self.seed_shift if self.uses_seed else None)


def _run(env, client, max_steps=20, uses_seed=True):
    seeds = L.request_seeds(0, 3000, 0, 0, max_steps)
    return L.run_episode(env, env.env, client, OBJECTS, np.zeros(4), "pick up the alphabet soup", seeds,
                         max_steps=max_steps, num_steps_wait=WAIT, env_seed=7, uses_seed=uses_seed)


def _steps(env):
    return [c[1] for c in env.calls if c[0] == "step"]


def test_wait_steps_then_first_request():
    env = FakeEnv(OBJECTS, GOAL)
    client = Client(env)
    _run(env, client)
    assert env.calls[:3] == [("seed", 7), ("reset",), ("set_init_state",)]
    assert _steps(env)[:WAIT] == [[0.0] * 6 + [-1.0]] * WAIT
    assert client.requests[0]["t"] == WAIT
    assert [r["episode_start"] for r in client.requests] == [True] + [False] * (len(client.requests) - 1)
    assert {r["instruction"] for r in client.requests} == {"pick up the alphabet soup"}


@pytest.mark.parametrize("n,asked_at", [(1, list(range(10, 30))), (8, [10, 18, 26])])
def test_every_returned_action_runs_before_the_next_request(n, asked_at):
    env = FakeEnv(OBJECTS, GOAL)
    client = Client(env, n=n)
    result = _run(env, client, max_steps=20)
    assert [r["t"] for r in client.requests] == asked_at
    assert result["termination"] == "max_steps" and result["success"] is False and result["steps"] == 20
    assert result["chunks"] == len(asked_at) and result["actions_per_request"] == [n, n]
    assert len(_steps(env)) == WAIT + 20  # the last batch's 4 leftover actions (n = 8) are not executed


def test_kth_request_gets_kth_seed():
    env = FakeEnv(OBJECTS, GOAL)
    client = Client(env, n=3)
    _run(env, client, max_steps=20)
    seeds = L.request_seeds(0, 3000, 0, 0, 20)
    assert [r["seed"] for r in client.requests] == [int(s) for s in seeds[:len(client.requests)]]


def test_success_stops_mid_batch():
    env = FakeEnv(OBJECTS, GOAL, events={13: ("put", "alphabet_soup_1")})
    client = Client(env, n=8)
    result = _run(env, client)
    assert result["success"] is True and result["termination"] == "success"
    assert result["steps"] == 4 and result["chunks"] == 1 and len(_steps(env)) == 14


def test_first_step_in_the_basket_is_kept_per_goal_object():
    goal = GOAL + [["in", "alphabet_soup_2", "basket_1_contain_region"]]
    env = FakeEnv(OBJECTS + ["alphabet_soup_2"], goal, events={12: ("put", "alphabet_soup_2")})
    result = _run(env, Client(env))
    assert result["success"] is False and result["first_in"] == {"alphabet_soup_1": None, "alphabet_soup_2": 3}


def test_env_exception_is_a_failure_with_the_old_termination():
    env = FakeEnv(OBJECTS, GOAL, events={12: ("raise", "mujoco went unstable")})
    result = _run(env, Client(env))
    assert result["success"] is False and result["termination"] == "env_exception: mujoco went unstable"
    assert result["steps"] == 2 and result["chunks"] == 3


def test_env_exception_in_the_wait_steps():
    env = FakeEnv(OBJECTS, GOAL, events={3: ("raise", "early")})
    client = Client(env)
    result = _run(env, client)
    assert result == {"success": False, "termination": "env_exception: early", "steps": 0, "chunks": 0,
                      "actions_per_request": None, "objects_start": None, "first_in": {"alphabet_soup_1": None}}
    assert client.requests == []


def test_objects_start_is_taken_after_the_wait_and_before_the_first_action():
    env = FakeEnv(OBJECTS, GOAL, events={5: ("move", "alphabet_soup_1", 0.5), 10: ("move", "basket_1", 0.5)})
    result = _run(env, Client(env))
    assert result["objects_start"]["alphabet_soup_1"][0] == 0.5
    assert result["objects_start"]["basket_1"][0] == 0.0
    end = L.object_poses(env.env, OBJECTS)
    assert end["basket_1"][:4] == [0.5, 0.0, 0.0, 1.0]
    assert L.classify(result["objects_start"], end) == ["basket_1"]
    assert L.classify(None, end) == []


def test_adapter_sees_only_the_two_images_and_robot_state():
    env = FakeEnv(OBJECTS, GOAL)
    client = Client(env)
    _run(env, client, max_steps=3)
    first = client.requests[0]["obs"]
    assert set(first) == {"agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat",
                          "robot0_gripper_qpos", "robot0_proprio-state"}
    env.n = WAIT  # the observation the env returned after the last wait step
    for key, value in env.obs().items():
        if key in first:
            assert first[key].dtype == value.dtype and np.array_equal(first[key], value), key


@pytest.mark.parametrize("answer", [
    (np.zeros((3, 6)), None), (np.zeros((0, 7)), None), (np.full((2, 7), np.nan), None), (np.zeros(7), None)])
def test_malformed_actions_raise_adapter_error(answer):
    env = FakeEnv(OBJECTS, GOAL)
    with pytest.raises(L.AdapterError):
        _run(env, Client(env, answer=answer), uses_seed=False)


def test_seed_mismatch_raises_adapter_error_only_when_the_adapter_uses_seeds():
    env = FakeEnv(OBJECTS, GOAL)
    with pytest.raises(L.AdapterError):
        _run(env, Client(env, seed_shift=1))
    env = FakeEnv(OBJECTS, GOAL)
    assert _run(env, Client(env, uses_seed=False), uses_seed=False)["steps"] == 20


def test_rows_reach_the_env_as_tolist_without_a_cast():
    actions = np.array([[0.1, -0.2, 0.3, 0.0, 0.0, 0.05, 1.0]] * 2, dtype=np.float32)
    env = FakeEnv(OBJECTS, GOAL)
    _run(env, Client(env, answer=(actions, None)), max_steps=2, uses_seed=False)
    sent = _steps(env)[WAIT:]
    assert sent == [row.tolist() for row in actions]
    assert sent[0][0] == float(np.float32(0.1)) != 0.1


def test_request_seeds_match_the_003_rule_and_do_not_depend_on_n():
    want = (np.random.SeedSequence([0, 3004, 2, 0]).generate_state(280, dtype=np.uint32)
            & np.uint32(0x7FFFFFFF)).astype(np.int64)
    for n in (1, 56, 280):
        got = L.request_seeds(0, 3004, 2, 0, n)
        assert got.dtype == np.int64 and np.array_equal(got, want[:n])
    assert int(want.max()) < 2 ** 31
