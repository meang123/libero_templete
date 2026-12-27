"""Episode rules of the runner, the same for every model (research R1).

Ported from 003's loop (m2_hooks/libero_record.py `_run_episode` as m9_template/template_record.py ran it): reseed the
env, reset, set the start state, 10 waiting steps with the dummy action, then at most max_steps policy steps, stop on
success; a simulator exception ends the episode as a failure with termination "env_exception: <message>".
Moved to the adapter (research R1): the observation preprocessing, the request and response format, and how many
actions run per request: every action the adapter returns runs before the next request, unless the episode ends first.
Dropped (design review): 003's per-step reads of the goal object poses, which the record never used. Kept per goal
object: the first policy step at which it was in the basket, so that a partly done episode can be told from an empty one.
"""

import collections
import logging
import math
from typing import Dict, List, Optional

import numpy as np

import wire

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
POLICY_IMAGES = ("agentview_image", "robot0_eye_in_hand_image")
MOVED_XY = 0.02  # an object counts as moved if its xy changed this much (003 data-model)


class AdapterError(Exception):
    """The adapter failed or broke the protocol (adapter-protocol 4): the run stops and the episode is not recorded."""


def request_seeds(base: int, seed_task_id: int, init_idx: int, repeat: int, n: int) -> np.ndarray:
    """Seeds of the first n requests of one episode: 003's chunk_noise_seeds; the first k do not depend on n."""
    seq = np.random.SeedSequence([base, seed_task_id, init_idx, repeat])
    return (seq.generate_state(n, dtype=np.uint32) & np.uint32(0x7FFFFFFF)).astype(np.int64)


def policy_obs(obs: dict) -> Dict[str, np.ndarray]:
    """What the adapter sees: the two images and the robot's own state, as LIBERO gave them (no object state)."""
    return {k: v for k, v in obs.items() if k in POLICY_IMAGES or k.startswith("robot0_")}


def object_poses(problem, objects: List[str]) -> Dict[str, List[float]]:
    out = {}
    for o in objects:
        bid = problem.sim.model.body_name2id(problem.objects_dict[o].root_body)
        out[o] = [round(float(v), 5) for v in np.concatenate([problem.sim.data.body_xpos[bid],
                                                              problem.sim.data.body_xquat[bid]])]
    return out


def classify(start: Optional[Dict[str, List[float]]], end: Dict[str, List[float]]) -> List[str]:
    if start is None:
        return []
    return sorted(o for o in end if math.hypot(end[o][0] - start[o][0], end[o][1] - start[o][1]) >= MOVED_XY)


def _env_exception(e: Exception) -> str:
    logging.error("simulator raised: %s", e)
    return "env_exception: {}".format(e)


def run_episode(env, problem, client, objects: List[str], init_state, instruction: str, seeds: np.ndarray,
                max_steps: int, num_steps_wait: int, env_seed: int, uses_seed: bool,
                reseed_env_each_episode: bool = True) -> dict:
    """One episode. `client.act(obs, instruction, seed, episode_start)` -> (actions (N, 7), used seed or None)."""
    if reseed_env_each_episode:
        env.seed(env_seed)
    env.reset()
    plan = collections.deque()
    obs = env.set_init_state(init_state)
    start = None
    goal = problem.parsed_problem["goal_state"]
    first_in = {atom[1]: None for atom in goal}
    sizes = []
    steps = 0
    t = 0
    done = False
    termination = "max_steps"
    while t < max_steps + num_steps_wait:
        if t < num_steps_wait:  # the simulator drops the objects; wait for them to fall
            try:
                obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
            except Exception as e:  # MuJoCo instability etc. counts as a failure
                termination, done = _env_exception(e), False
                break
            t += 1
            continue
        if t == num_steps_wait:
            start = object_poses(problem, objects)
        if not plan:
            seed = int(seeds[len(sizes)])
            actions, used_seed = client.act(policy_obs(obs), instruction, seed, not sizes)
            problem_text = wire.check_actions(actions, used_seed, seed, uses_seed)
            if problem_text:
                raise AdapterError(problem_text)
            sizes.append(len(actions))
            plan.extend(actions)
        action = plan.popleft()
        try:
            obs, reward, done, info = env.step(action.tolist())
        except Exception as e:  # MuJoCo instability etc. counts as a failure
            termination, done = _env_exception(e), False
            break
        steps += 1
        for atom in goal:
            if first_in[atom[1]] is None and problem._eval_predicate(atom):
                first_in[atom[1]] = steps
        if done:
            termination = "success"
            break
        t += 1
    return {"success": bool(done), "termination": termination, "steps": steps, "chunks": len(sizes),
            "actions_per_request": [min(sizes), max(sizes)] if sizes else None, "objects_start": start,
            "first_in": first_in}
