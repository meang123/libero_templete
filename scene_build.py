"""Start states of a template cell: official state -> cell scene, pose ops, settle check (research R2, R7, R8).

For start state i the official scene is set to the official state i; robot joints and every object that is also in the
cell scene are copied by joint name. Objects whose shape changed (new type, design) keep the official xy and take height
and orientation from the cell scene's own LIBERO sampler; new objects (copies, added distractors, support) are put at the
first free spot of a seeded shuffle of a 1 cm grid over the scene's floor area. The stored state is the one before
settling, like the official ones. LIBERO 3.8 venv, no camera, no GPU.
"""

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from libero.libero.envs.env_wrapper import ControlEnv
import numpy as np

import cell_text
import template_cells as T

DUMMY_ACTION = [0.0] * 6 + [-1.0]
SAMPLER_SEED = 0
SETTLE_STEPS = 50  # 2.5 s at 20 Hz
SUPPORT_DROP_STEPS = 40  # the support alone comes to rest before the target is put on it
AWAY = 10.0  # m; where the target waits while the support drops
SPOT_STEP = 0.01
CLEARANCE = 0.01  # beyond the sum of horizontal radii (LIBERO's sampler uses the plain sum)
LIFT = 0.002  # gap left under a moved object before settling
# Technical defaults for 'usable' (research R8); the raw values are in every report.
MAX_TARGET_DXY = 0.02
MAX_TARGET_DTILT = 10.0
MAX_OTHER_DTILT = 20.0
ROBOT_PREFIXES = ("robot0_", "gripper0_")


# ---------------------------------------------------------------- quaternions (MuJoCo order w, x, y, z)
def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def axis_quat(axis: str, degrees: float) -> np.ndarray:
    h = math.radians(degrees) / 2
    v = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
    return np.array([math.cos(h)] + [math.sin(h) * c for c in v])


def quat_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tilt_change_deg(q0: np.ndarray, q1: np.ndarray) -> float:
    """Angle between the object's axis that pointed up at q0 and world up at q1."""
    local_up = quat_mat(q0).T @ np.array([0.0, 0.0, 1.0])
    return math.degrees(math.acos(float(np.clip((quat_mat(q1) @ local_up)[2], -1.0, 1.0))))


# ---------------------------------------------------------------- simulator access
def make_env(bddl_path: str) -> ControlEnv:
    # ignore_done: one env serves 50 start states without reset, past robosuite's horizon
    env = ControlEnv(bddl_file_name=bddl_path, use_camera_obs=False, has_offscreen_renderer=False, ignore_done=True)
    np.random.seed(SAMPLER_SEED)
    env.seed(SAMPLER_SEED)
    env.reset()
    return env


def joint_state(env: ControlEnv) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    m, d = env.sim.model, env.sim.data
    out = {}
    for j in range(m.njnt):
        name = m.joint_id2name(j)
        qa, va = _addr(m.get_joint_qpos_addr(name)), _addr(m.get_joint_qvel_addr(name))
        out[name] = (np.array(d.qpos[qa[0]:qa[1]]), np.array(d.qvel[va[0]:va[1]]))
    return out


def _addr(a) -> Tuple[int, int]:
    return (a, a + 1) if isinstance(a, (int, np.integer)) else (int(a[0]), int(a[1]))


def flat_state(env: ControlEnv, time: float, joints: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    m = env.sim.model
    state = np.array(env.get_sim_state(), dtype=np.float64)
    state[0] = time
    nq = m.nq
    for name, (qpos, qvel) in joints.items():
        qa, va = _addr(m.get_joint_qpos_addr(name)), _addr(m.get_joint_qvel_addr(name))
        state[1 + qa[0]:1 + qa[1]] = qpos
        state[1 + nq + va[0]:1 + nq + va[1]] = qvel
    return state


def object_joint(env: ControlEnv, obj: str) -> str:
    joints = env.env.objects_dict[obj].joints
    if len(joints) != 1:
        raise ValueError("{} has joints {}".format(obj, joints))
    return joints[0]


def body_pose(env: ControlEnv, obj: str) -> Tuple[np.ndarray, np.ndarray]:
    bid = env.sim.model.body_name2id(env.env.objects_dict[obj].root_body)
    return np.array(env.sim.data.body_xpos[bid]), np.array(env.sim.data.body_xquat[bid])


def _subtree(m, root: int) -> List[int]:
    out = [root]
    for b in range(m.nbody):
        p = b
        while p not in (0, root) and m.body_parentid[p] != p:
            p = m.body_parentid[p]
            if p == root:
                out.append(b)
                break
    return out


def collision_extent(env: ControlEnv, obj: str) -> np.ndarray:
    """World AABB [xmin, ymin, zmin, xmax, ymax, zmax] of the object's collision geoms at the current state."""
    sim = env.sim
    m, d = sim.model, sim.data
    bodies = set(_subtree(m, m.body_name2id(env.env.objects_dict[obj].root_body)))
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies]
    coll = [g for g in geoms if m.geom_contype[g] or m.geom_conaffinity[g]] or geoms
    pts = []
    for g in coll:
        pos, rot = np.array(d.geom_xpos[g]), np.array(d.geom_xmat[g]).reshape(3, 3)
        if m.geom_type[g] == 6:  # box
            s = np.array(m.geom_size[g][:3])
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * s
            pts.append(corners @ rot.T + pos)
        elif m.geom_type[g] == 7:  # mesh
            mid = m.geom_dataid[g]
            adr, num = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            pts.append(np.array(m.mesh_vert[adr:adr + num]) @ rot.T + pos)
        else:
            r = float(m.geom_rbound[g])
            pts.append(np.array([pos - r, pos + r]))
    allp = np.concatenate(pts)
    return np.concatenate([allp.min(0), allp.max(0)])


def footprint_radius(env: ControlEnv, obj: str) -> float:
    """Larger of LIBERO's horizontal radius and half the longest horizontal extent of the collision geoms at the current
    pose. LIBERO's radius alone is too small for some objects (basket: 0.025 m listed, about 0.08 m real)."""
    e = collision_extent(env, obj)
    return max(float(env.env.objects_dict[obj].horizontal_radius), float(max(e[3] - e[0], e[4] - e[1]) / 2))


def _bodies(env: ControlEnv, obj: str) -> set:
    m = env.sim.model
    return set(_subtree(m, m.body_name2id(env.env.objects_dict[obj].root_body)))


def floor_bodies(env: ControlEnv) -> set:
    m = env.sim.model
    return {b for b in range(m.nbody) if b == 0 or "floor" in (m.body_id2name(b) or "")}


def contacts_with(env: ControlEnv, obj: str) -> set:
    """Body ids touching the object (MuJoCo contacts at the current state)."""
    m, d = env.sim.model, env.sim.data
    mine, out = _bodies(env, obj), set()
    for c in d.contact[: d.ncon]:
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 in mine and b2 not in mine:
            out.add(b2)
        elif b2 in mine and b1 not in mine:
            out.add(b1)
    return out


def apply(env: ControlEnv, state: np.ndarray) -> None:
    env.set_init_state(state)


# ---------------------------------------------------------------- one start state
class CellScene:
    """The cell's scene for one task: its env, the official env, and the cell text info."""

    def __init__(self, official_bddl: str, cell_bddl_path: str, info: dict, ops: Sequence[T.Op], cell_name: str,
                 task_idx: int):
        self.official = make_env(official_bddl)
        self.env = make_env(cell_bddl_path)
        self.info = info
        self.ops = list(ops)
        self.cell_name = cell_name
        self.task_idx = task_idx
        self.sampled_joints = joint_state(self.env)
        parsed = cell_text.B.parse(open(cell_bddl_path).read())
        self.workspace = cell_text.workspace_rect(cell_text.B.parse(open(official_bddl).read()))
        self.objects = [n for n, _ in parsed["objects"]]

    def close(self) -> None:
        self.official.close()
        self.env.close()

    def build(self, official_state: np.ndarray, init_idx: int) -> Tuple[np.ndarray, dict]:
        """Cell start state from official start state `init_idx`, and the reasons it may be unusable (before settling)."""
        time = float(official_state[0])
        apply(self.official, official_state)
        off = joint_state(self.official)
        joints = {k: v for k, v in off.items() if k.startswith(ROBOT_PREFIXES)}
        target, support = self.info["target"], self.info["support"]
        for obj in self.objects:
            jn = object_joint(self.env, obj)
            src = self.info["source_of"].get(obj)
            if src is None:  # new object: sampler's height and orientation, xy set below
                joints[jn] = (self.sampled_joints[jn][0].copy(), np.zeros(6))
                continue
            qpos, qvel = off[object_joint(self.official, src)]
            qpos, qvel = qpos.copy(), qvel.copy()
            if obj in self.info["mesh_changed"]:
                qpos[2:7] = self.sampled_joints[jn][0][2:7]
                qvel = np.zeros(6)
            joints[jn] = (qpos, qvel)
        tq = joints[object_joint(self.env, target)][0]
        tq[0] += self.info["shift_dx"]
        joints[object_joint(self.env, target)] = (tq, np.zeros(6))
        apply(self.env, flat_state(self.env, time, joints))
        rotated, placed = set(), {o for o in self.objects if self.info["source_of"].get(o) is not None}
        if support is not None:
            self._put_on_support(joints, time)
            placed.add(support)
        for op in self.ops:
            if op.kind in ("yaw", "tilt"):
                self._rotate(joints, time, "z" if op.kind == "yaw" else "y", op.arg)
                rotated.add(target)
        reasons = []
        rng = random.Random("{}|{}|{}".format(self.cell_name, self.task_idx, init_idx))
        for obj in self.info["new_objects"]:
            if obj == support:
                continue
            spot = self._free_spot(obj, placed, rotated, rng)
            if spot is None:
                reasons.append("no_free_spot:" + obj)
                continue
            q = joints[object_joint(self.env, obj)][0]
            q[0], q[1] = spot
            apply(self.env, flat_state(self.env, time, joints))
            placed.add(obj)
        state = flat_state(self.env, time, joints)
        apply(self.env, state)
        changed = set(self.info["new_objects"]) | set(self.info["mesh_changed"]) | rotated
        if self.info["shift_dx"]:
            changed.add(target)
        reasons += self._overlaps(changed, rotated)
        return state, {"idx": init_idx, "reasons": reasons}

    def _xy_radius(self, obj: str) -> Tuple[np.ndarray, float]:
        e = collision_extent(self.env, obj)
        return np.array([(e[0] + e[3]) / 2, (e[1] + e[4]) / 2]), footprint_radius(self.env, obj)

    def _free_spot(self, obj: str, placed: set, rotated: set, rng: random.Random) -> Optional[Tuple[float, float]]:
        x0, y0, x1, y1 = self.workspace
        r = footprint_radius(self.env, obj)
        xs = np.arange(x0 + r, x1 - r + 1e-9, SPOT_STEP)
        ys = np.arange(y0 + r, y1 - r + 1e-9, SPOT_STEP)
        spots = [(round(float(x), 4), round(float(y), 4)) for x in xs for y in ys]
        rng.shuffle(spots)
        others = [self._xy_radius(o) for o in sorted(placed) if o != obj]
        for sx, sy in spots:
            if all(math.hypot(sx - p[0], sy - p[1]) > r + ro + CLEARANCE for p, ro in others):
                return sx, sy
        return None

    def _put_on_support(self, joints, time: float) -> None:
        """Support under the target's spot, dropped to rest with the target out of the way; target centred on its top."""
        target, support = self.info["target"], self.info["support"]
        tq = joints[object_joint(self.env, target)][0]
        sj = object_joint(self.env, support)
        sq = joints[sj][0]
        te = collision_extent(self.env, target)
        spot = np.array([(te[0] + te[3]) / 2, (te[1] + te[4]) / 2])
        saved = tq.copy()
        tq[0] += AWAY
        apply(self.env, flat_state(self.env, time, joints))
        se = collision_extent(self.env, support)
        sq[0] += spot[0] - (se[0] + se[3]) / 2
        sq[1] += spot[1] - (se[1] + se[4]) / 2
        apply(self.env, flat_state(self.env, time, joints))
        for _ in range(SUPPORT_DROP_STEPS):
            self.env.step(DUMMY_ACTION)
        joints[sj] = (joint_state(self.env)[sj][0].copy(), np.zeros(6))
        tq[:] = saved
        apply(self.env, flat_state(self.env, time, joints))
        se, te = collision_extent(self.env, support), collision_extent(self.env, target)
        tq[0] += (se[0] + se[3]) / 2 - (te[0] + te[3]) / 2
        tq[1] += (se[1] + se[4]) / 2 - (te[1] + te[4]) / 2
        tq[2] += se[5] - te[2] + LIFT
        apply(self.env, flat_state(self.env, time, joints))

    def _rotate(self, joints, time: float, axis: str, degrees: float) -> None:
        target = self.info["target"]
        tq = joints[object_joint(self.env, target)][0]
        bottom_before = collision_extent(self.env, target)[2]
        tq[3:7] = quat_mul(axis_quat(axis, degrees), tq[3:7])
        apply(self.env, flat_state(self.env, time, joints))
        if axis != "z":
            tq[2] += bottom_before - collision_extent(self.env, target)[2] + LIFT
            apply(self.env, flat_state(self.env, time, joints))

    def _overlaps(self, changed: set, rotated: set) -> List[str]:
        """Pairs closer than the sum of footprint radii, among pairs with at least one changed object. The target on a
        support is not compared (it is above the floor); the support is."""
        support = self.info["support"]
        on_floor = [o for o in self.objects if not (support is not None and o == self.info["target"])]
        out = []
        for i, a in enumerate(on_floor):
            for b in on_floor[i + 1:]:
                if a not in changed and b not in changed:
                    continue
                (pa, ra), (pb, rb) = self._xy_radius(a), self._xy_radius(b)
                if math.hypot(*(pa - pb)) <= ra + rb:
                    out.append("overlap:{},{}".format(a, b))
        return out


def settle(env: ControlEnv, objects: Sequence[str], target: str, support: Optional[str]) -> dict:
    """Steps with the dummy action and reports how far things moved and tipped."""
    before = {o: body_pose(env, o) for o in objects}
    for _ in range(SETTLE_STEPS):
        env.step(DUMMY_ACTION)
    after = {o: body_pose(env, o) for o in objects}
    dxy = {o: float(np.linalg.norm(after[o][0][:2] - before[o][0][:2])) for o in objects}
    dtilt = {o: tilt_change_deg(before[o][1], after[o][1]) for o in objects}
    others = [o for o in objects if o != target]
    out = {"target_dxy": round(dxy[target], 5), "target_dtilt_deg": round(dtilt[target], 3),
           "max_other_dxy": round(max([dxy[o] for o in others] or [0.0]), 5),
           "max_other_dtilt_deg": round(max([dtilt[o] for o in others] or [0.0]), 3),
           "target_dz": round(float(after[target][0][2] - before[target][0][2]), 5)}
    if support is not None:
        touching = contacts_with(env, target)
        out["on_support"] = bool(touching & _bodies(env, support)) and not touching & floor_bodies(env)
        out["target_bottom_z"] = round(float(collision_extent(env, target)[2]), 4)
    return out


def settle_reasons(s: dict) -> List[str]:
    out = []
    if s["target_dxy"] > MAX_TARGET_DXY:
        out.append("target_moved")
    if s["target_dtilt_deg"] > MAX_TARGET_DTILT:
        out.append("target_tipped")
    if s["max_other_dtilt_deg"] > MAX_OTHER_DTILT:
        out.append("other_tipped")
    if s.get("on_support") is False:
        out.append("fell_off_support")
    return out
