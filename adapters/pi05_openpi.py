"""Example adapter: pi0.5 (pi05_libero) behind an already running openpi websocket policy server.

This is the adapter we used to check the kit against our earlier runner; it is not needed to run other models.
It sends exactly what the 003 runner's episode loop sent (m2_hooks/libero_record.py, _run_episode):
* both images turned 180 degrees ([::-1, ::-1]), then openpi_client.image_tools.resize_with_pad to PI05_RESIZE and
  convert_to_uint8;
* state = robot0_eef_pos (3) + axis-angle of robot0_eef_quat (3) + robot0_gripper_qpos (2);
* keys "observation/image", "observation/wrist_image", "observation/state", "prompt", plus "m2/noise_seed" (the seed
  the runner gives) and "m2/record_features" False, which the server in m2_hooks/serve_features.py reads.
It returns the first PI05_REPLAN_STEPS actions of the reply unchanged and the seed the server says it used.
The server must answer "m2/noise_seed" (serve_features.py does; a stock openpi server does not and this adapter fails).

Settings (environment): PI05_HOST (127.0.0.1), PI05_PORT (8300), PI05_REPLAN_STEPS (5), PI05_RESIZE (224).
Runs in any Python that has numpy and openpi_client (the LIBERO environment of openpi's LIBERO example has both).
"""

import math
import os

import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy

NOISE_SEED_KEY = "m2/noise_seed"
RECORD_KEY = "m2/record_features"


def make_client(host, port):
    """Connects to the policy server (waits until it answers). Tests replace this."""
    return _websocket_client_policy.WebsocketClientPolicy(host, port)


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def preprocess(obs, resize):
    """(image, wrist image, state) as the 003 loop built them from LIBERO's observation."""
    # IMPORTANT: rotate 180 degrees to match train preprocessing
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize, resize))
    wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, resize, resize))
    # np.array copies the quaternion: the clip above writes into it, and arrays from the runner may be read-only
    state = np.concatenate(
        (obs["robot0_eef_pos"], _quat2axisangle(np.array(obs["robot0_eef_quat"])), obs["robot0_gripper_qpos"])
    )
    return img, wrist_img, state


class Adapter:
    def __init__(self):
        self.host = os.environ.get("PI05_HOST", "127.0.0.1")
        self.port = int(os.environ.get("PI05_PORT", "8300"))
        self.replan_steps = int(os.environ.get("PI05_REPLAN_STEPS", "5"))
        self.resize = int(os.environ.get("PI05_RESIZE", "224"))
        self.client = make_client(self.host, self.port)
        self.metadata = self.client.get_server_metadata()

    def info(self):
        features = self.metadata.get("m2_features") or {}
        return {"model": "pi05_libero via openpi", "checkpoint": str(features.get("checkpoint_dir", "unknown")),
                "uses_seed": True, "replan_steps": self.replan_steps, "resize": self.resize,
                "server_metadata": self.metadata}

    def act(self, obs, instruction, seed, episode_start):
        # no memory between requests: the runner executes every returned action before asking again
        img, wrist_img, state = preprocess(obs, self.resize)
        element = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": state,
            "prompt": str(instruction),
            NOISE_SEED_KEY: int(seed),
            RECORD_KEY: False,
        }
        response = self.client.infer(element)
        action_chunk = response["actions"]
        if len(action_chunk) < self.replan_steps:
            raise ValueError("We want to replan every {} steps, but policy only predicts {} steps.".format(
                self.replan_steps, len(action_chunk)))
        return action_chunk[: self.replan_steps], int(response[NOISE_SEED_KEY])
