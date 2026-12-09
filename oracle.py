"""Scripted pick-and-place that knows the object poses: is a start state physically doable? (research R8, D-153 Q75)

Used only while building cells, on the cells whose target lies on its side or stands on a support. Delta OSC actions in
the world frame (robot base is at identity in LIBERO-Object): above the target, down, close, lift, over the basket, open.
Two gripper yaws are tried (0 deg, then 90 deg). Success is LIBERO's own check. Not a policy, never seen by the policy.
LIBERO 3.8 venv.
"""

import math
from typing import Callable, Dict, Optional, Sequence

import numpy as np

import scene_build as S

GRIP_OPEN, GRIP_CLOSE = -1.0, 1.0
WAIT_STEPS = 10  # same as the policy runs
POS_GAIN = 1 / 0.02  # full speed beyond 2 cm
ROT_GAIN = 1 / 0.25
POS_TOL = 0.005
ROT_TOL = 0.05
SEGMENT_STEPS = 80
GRIP_STEPS = 15
YAWS = (0.0, 90.0)
DOWN_XYZW = np.array([1.0, 0.0, 0.0, 0.0])  # gripper pointing down (180 deg about x)


def _xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[3], q[0], q[1], q[2]])


def _rot_error(cur_xyzw: np.ndarray, des_wxyz: np.ndarray) -> np.ndarray:
    """World-frame axis-angle that takes the current orientation to the desired one."""
    r = S.quat_mat(des_wxyz) @ S.quat_mat(_xyzw_to_wxyz(cur_xyzw)).T
    angle = math.acos(float(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0)))
    if angle < 1e-6:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * math.sin(angle))
    return axis * angle


class _Runner:
    def __init__(self, env, success: Callable[[], bool]):
        self.env, self.success, self.obs, self.steps, self.done = env, success, None, 0, False

    def step(self, action: Sequence[float]) -> None:
        self.obs, _, _, _ = self.env.step(list(action))
        self.steps += 1
        self.done = self.done or bool(self.success())

    def move(self, goal: np.ndarray, des_wxyz: np.ndarray, grip: float) -> bool:
        for _ in range(SEGMENT_STEPS):
            dp = goal - self.obs["robot0_eef_pos"]
            dr = _rot_error(self.obs["robot0_eef_quat"], des_wxyz)
            if np.linalg.norm(dp) < POS_TOL and np.linalg.norm(dr) < ROT_TOL:
                return True
            a = np.concatenate([np.clip(dp * POS_GAIN, -1, 1), np.clip(dr * ROT_GAIN, -1, 1), [grip]])
            self.step(a)
        return False

    def grip(self, value: float, des_wxyz: np.ndarray) -> None:
        for _ in range(GRIP_STEPS):
            dr = _rot_error(self.obs["robot0_eef_quat"], des_wxyz)
            self.step(np.concatenate([np.zeros(3), np.clip(dr * ROT_GAIN, -1, 1), [value]]))


def try_pick_place(env, state: np.ndarray, target: str, basket: str, yaw_deg: float,
                   success: Callable[[], bool]) -> Dict[str, object]:
    env.set_init_state(state)
    r = _Runner(env, success)
    for _ in range(WAIT_STEPS):
        r.step(S.DUMMY_ACTION)
    des = S.quat_mul(S.axis_quat("z", yaw_deg), _xyzw_to_wxyz(DOWN_XYZW))
    te, be = S.collision_extent(env, target), S.collision_extent(env, basket)
    c = np.array([(te[0] + te[3]) / 2, (te[1] + te[4]) / 2])
    top, bottom = te[5], te[2]
    grasp_z = max(top - 0.035, (top + bottom) / 2)
    lift_z = max(top, be[5]) + 0.15
    over_basket = np.array([(be[0] + be[3]) / 2, (be[1] + be[4]) / 2, be[5] + 0.12])
    r.move(np.array([c[0], c[1], top + 0.10]), des, GRIP_OPEN)
    r.move(np.array([c[0], c[1], grasp_z]), des, GRIP_OPEN)
    r.grip(GRIP_CLOSE, des)
    r.move(np.array([c[0], c[1], lift_z]), des, GRIP_CLOSE)
    r.move(np.array([over_basket[0], over_basket[1], lift_z]), des, GRIP_CLOSE)
    r.move(over_basket, des, GRIP_CLOSE)
    r.grip(GRIP_OPEN, des)
    for _ in range(20):
        r.step(S.DUMMY_ACTION)
    return {"success": bool(r.done), "steps": r.steps}


def check(env, state: np.ndarray, target: str, basket: str = "basket_1",
          success: Optional[Callable[[], bool]] = None) -> Dict[str, object]:
    """Tries the yaws in order; the first success ends it."""
    success = success or env.env._check_success
    for yaw in YAWS:
        out = try_pick_place(env, state, target, basket, yaw, success)
        if out["success"]:
            return {"tried": True, "success": True, "yaw_used": yaw}
    return {"tried": True, "success": False, "yaw_used": None}
