"""Fake model for tests: eight actions per request, no seed; the hand drifts along a small circle.

It keeps a step counter and clears it at episode_start, the way a real adapter clears its memory.
"""

import numpy as np

CHUNK = 8


class Adapter:
    def __init__(self):
        self.step = 0

    def info(self):
        return {"model": "fake_chunk", "checkpoint": "none", "uses_seed": False, "actions_per_request": CHUNK}

    def act(self, obs, instruction, seed, episode_start):
        if episode_start:
            self.step = 0
        k = self.step + np.arange(CHUNK)
        self.step += CHUNK
        actions = np.zeros((CHUNK, 7))
        actions[:, 0] = 0.05 * np.cos(k / 10.0)
        actions[:, 1] = 0.05 * np.sin(k / 10.0)
        actions[:, 6] = -1.0  # gripper open
        return actions
