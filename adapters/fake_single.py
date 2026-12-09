"""Fake model for tests and the first check: one small action per request, a function of the request's seed.

It ignores the observation and the instruction. uses_seed is True, so the runner checks the seed it returns.
"""

import numpy as np


class Adapter:
    def info(self):
        return {"model": "fake_single", "checkpoint": "none", "uses_seed": True, "actions_per_request": 1}

    def act(self, obs, instruction, seed, episode_start):
        action = np.random.default_rng(seed).uniform(-0.1, 0.1, size=(1, 7))
        action[0, 6] = -1.0  # gripper open
        return action, seed
