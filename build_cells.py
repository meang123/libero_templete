"""Builds template cells: per task a BDDL, 50 start states and a report of which start states are usable (US1).

Usage (from first_measure/, LIBERO venv, see contracts/cli.md):
  $LP m9_template/build_cells.py --cells single [--tasks 0,3] [--oracle auto|on|off] [--combo-levels FILE]
  $LP m9_template/build_cells.py --verify            # files still match every cell.json
Writes built/<cell>/<task>/{task.bddl,init.npy,report.json} and built/<cell>/cell.json, each atomically. A cell whose
inputs (official files, LIBERO-PRO files, assets, code, ops) have not changed is skipped. No GPU.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import cell_text  # noqa: E402
import objects_reg  # noqa: E402
import safe_pickle  # noqa: E402
import template_cells as T  # noqa: E402

FM = os.path.dirname(HERE)
LIBERO_PKG = os.path.join(FM, "openpi", "third_party", "libero", "libero", "libero")
OFFICIAL_BDDL = os.path.join(LIBERO_PKG, "bddl_files", "libero_object")
OFFICIAL_INIT = os.path.join(LIBERO_PKG, "init_files", "libero_object")
LIBERO_PRO = os.path.join(HERE, "external", "libero_pro")
DEFAULT_OUT = os.path.join(HERE, "built")
CODE_FILES = ("template_cells.py", "cell_text.py", "bddl_ops.py", "scene_build.py", "oracle.py", "objects_reg.py", "hue.py",
              "safe_pickle.py", "build_cells.py")
COMBO_LEVELS_MISSING_EXIT = 2


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_sha256() -> str:
    h = hashlib.sha256()
    for name in CODE_FILES:
        h.update(name.encode() + b"\0")
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _atomic_write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()


def _npy_bytes(arr: np.ndarray) -> bytes:
    import io

    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr, dtype=np.float64), allow_pickle=False)
    return buf.getvalue()


def official_paths(task: T.Task):
    return (os.path.join(OFFICIAL_BDDL, task.stem + ".bddl"), os.path.join(OFFICIAL_INIT, task.stem + ".pruned_init"))


def shift_paths(task: T.Task) -> Dict[int, str]:
    return {lvl: os.path.join(LIBERO_PRO, "bddl_files", "libero_object_temp_x0.{}".format(lvl), task.stem + ".bddl")
            for lvl in (1, 2, 3)}


def external_paths(cell: T.Cell, task: T.Task):
    return (os.path.join(LIBERO_PRO, "bddl_files", cell.source, task.stem + ".bddl"),
            os.path.join(LIBERO_PRO, "init_files", cell.source, task.stem + ".pruned_init"))


def needs_oracle(cell: T.Cell, ops: List[T.Op]) -> bool:
    return cell.needs_oracle or any(o.kind in ("tilt", "support") for o in ops)


def _ops_json(ops: List[T.Op]) -> List[dict]:
    return [{"kind": o.kind, "arg": o.arg} for o in ops]


def cell_inputs(cell: T.Cell, ops: List[T.Op], tasks: List[int], oracle_mode: str) -> dict:
    files = {}
    for ti in tasks:
        task = T.TASKS[ti]
        if cell.kind == "external":
            paths = external_paths(cell, task)
        else:
            paths = official_paths(task) + (tuple(shift_paths(task).values()) if any(o.kind == "shift" for o in ops)
                                            else ())
        for p in paths:
            files[os.path.relpath(p, FM)] = sha256_file(p)
    return {"cell": cell.name, "ops": _ops_json(ops), "tasks": tasks, "files": files, "code_sha256": code_sha256(),
            "oracle": oracle_mode}


# ---------------------------------------------------------------- one task
def build_task(cell: T.Cell, ops: List[T.Op], task: T.Task, out_dir: str, oracle_mode: str) -> dict:
    import oracle
    import scene_build as S

    if cell.kind == "external":
        bddl_src, init_src = external_paths(cell, task)
        with open(bddl_src, encoding="utf-8") as f:
            text = f.read()
        init_in = safe_pickle.load_init_states(init_src)
        info = None
    else:
        off_bddl, off_init = official_paths(task)
        with open(off_bddl, encoding="utf-8") as f:
            official = f.read()
        shift = None
        if any(o.kind == "shift" for o in ops):
            shift = {lvl: open(p, encoding="utf-8").read() for lvl, p in shift_paths(task).items()}
        text, info = cell_text.cell_bddl(official, task, ops, shift_texts=shift)
        init_in = safe_pickle.load_init_states(off_init)
    if len(init_in) != T.N_INIT:
        raise ValueError("{} task {}: {} start states".format(cell.name, task.idx, len(init_in)))
    registered = objects_reg.ensure_registered(text)
    bddl_path = os.path.join(out_dir, "task.bddl")
    _atomic_write(bddl_path, text.encode())
    use_oracle = oracle_mode == "on" or (oracle_mode == "auto" and needs_oracle(cell, ops))
    container = cell_text.B.container_instance(cell_text.B.parse(text))  # basket_1, or red_basket_1 in LIBERO-PRO Obj
    states, records = [], []
    if cell.kind == "external":
        env = S.make_env(bddl_path)
        target = cell_text.B.target_instance(cell_text.B.parse(text))
        objects = [n for n, _ in cell_text.B.parse(text)["objects"]]
        for i, st in enumerate(init_in):
            if len(st) != len(env.get_sim_state()):
                raise ValueError("{} task {}: state size {} != scene {}".format(cell.name, task.idx, len(st),
                                                                                 len(env.get_sim_state())))
            S.apply(env, st)
            records.append(_record(S, env, i, st, objects, target, None, [], use_oracle, oracle, container,
                                   usable_always=True))
            states.append(st)
        env.close()
    else:
        scene = S.CellScene(official_paths(task)[0], bddl_path, info, ops, cell.name, task.idx)
        for i, st_off in enumerate(init_in):
            st, rep = scene.build(st_off, i)
            records.append(_record(S, scene.env, i, st, scene.objects, info["target"], info["support"], rep["reasons"],
                                   use_oracle, oracle, container, success_objects=info["success_objects"]))
            states.append(st)
        scene.close()
    init = np.stack(states)
    init_bytes = _npy_bytes(init)
    _atomic_write(os.path.join(out_dir, "init.npy"), init_bytes)
    report = {
        "cell": cell.name, "task": task.idx, "task_stem": task.stem, "ops": _ops_json(ops),
        "language": cell_text.B.parse(text)["language"],
        "prompt": info["prompt"] if info else task.prompt,
        "target": info["target"] if info else cell_text.B.target_instance(cell_text.B.parse(text)),
        "success_objects": info["success_objects"] if info else None,
        "success_rule": "or_over_copies" if info and len(info["success_objects"]) > 1 else "official",
        "removed": info["removed"] if info else [], "new_objects": info["new_objects"] if info else [],
        "bddl_sha256": sha256_bytes(text.encode()), "init_sha256": sha256_bytes(init_bytes),
        "asset_sha256": {os.path.relpath(p, HERE): sha256_file(p) for p in objects_reg.asset_files(
            [c for _, c in cell_text.B.parse(text)["objects"]])},
        "registered_categories": registered, "oracle_used": use_oracle,
        "thresholds": {"max_target_dxy": S.MAX_TARGET_DXY, "max_target_dtilt_deg": S.MAX_TARGET_DTILT,
                       "max_other_dtilt_deg": S.MAX_OTHER_DTILT, "settle_steps": S.SETTLE_STEPS},
        "init_states": records,
    }
    _atomic_write(os.path.join(out_dir, "report.json"), _json_bytes(report))
    return {"bddl_sha256": report["bddl_sha256"], "init_sha256": report["init_sha256"],
            "report_sha256": sha256_bytes(_json_bytes(report)), "n_init": len(records),
            "usable": [r["idx"] for r in records if r["usable"]]}


def _record(S, env, idx, state, objects, target, support, reasons, use_oracle, oracle, container, success_objects=None,
            usable_always=False) -> dict:
    S.apply(env, state)
    pos, quat = S.body_pose(env, target)
    settle = S.settle(env, objects, target, support)
    reasons = list(reasons) + S.settle_reasons(settle)
    orc = {"tried": False, "success": None, "yaw_used": None}
    if use_oracle and not reasons:
        orc = oracle.check(env, state, target, basket=container, success=_or_success(env, success_objects))
        if not orc["success"]:
            reasons.append("oracle_failed")
    return {"idx": idx, "usable": True if usable_always else not reasons, "reasons": reasons,
            "target_xyz": [round(float(v), 5) for v in pos], "target_quat": [round(float(v), 6) for v in quat],
            "settle": settle, "oracle": orc}


def _or_success(env, success_objects):
    if not success_objects or len(success_objects) < 2:
        return env.env._check_success
    region = env.env.parsed_problem["goal_state"][0][2]
    return lambda: any(env.env._eval_predicate(["in", o, region]) for o in success_objects)


# ---------------------------------------------------------------- cells
def build_cell(cell: T.Cell, levels: Optional[Dict[str, str]], tasks: Optional[List[int]], out_root: str,
               oracle_mode: str) -> str:
    ops = T.resolve_ops(cell, levels) if cell.kind != "external" else []
    cell_tasks = list(T.combo_tasks(cell, levels) if cell.kind == "combo" else cell.tasks)
    if tasks is not None:
        cell_tasks = [t for t in cell_tasks if t in tasks]
    inputs = cell_inputs(cell, ops, cell_tasks, oracle_mode)
    inputs_sha = sha256_bytes(_json_bytes(inputs))
    cell_dir = os.path.join(out_root, cell.name)
    cell_json = os.path.join(cell_dir, "cell.json")
    if os.path.exists(cell_json):
        with open(cell_json, encoding="utf-8") as f:
            if json.load(f).get("inputs_sha256") == inputs_sha:
                return "skipped (inputs unchanged)"
    per_task = {}
    for ti in cell_tasks:
        t0 = time.time()
        per_task[str(ti)] = build_task(cell, ops, T.TASKS[ti], os.path.join(cell_dir, str(ti)), oracle_mode)
        print("  {} task {}: {}/{} usable ({:.0f}s)".format(cell.name, ti, len(per_task[str(ti)]["usable"]),
                                                            per_task[str(ti)]["n_init"], time.time() - t0), flush=True)
    meta = {"cell": cell.name, "team_axis": cell.team_axis, "kind": cell.kind, "ops": _ops_json(ops),
            "decisions": list(cell.decisions), "compare_id": cell.compare_id, "source": cell.source,
            "combo_levels": levels if cell.kind == "combo" else None, "inputs": inputs, "inputs_sha256": inputs_sha,
            "tasks": per_task}
    _atomic_write(cell_json, _json_bytes(meta))
    return "built {} tasks, {} usable start states".format(len(per_task), sum(len(v["usable"]) for v in per_task.values()))


def verify(out_root: str) -> List[str]:
    """Built files whose bytes no longer match their cell.json."""
    bad = []
    for name in sorted(os.listdir(out_root)):
        cj = os.path.join(out_root, name, "cell.json")
        if not os.path.isfile(cj):
            continue
        with open(cj, encoding="utf-8") as f:
            meta = json.load(f)
        for ti, rec in meta["tasks"].items():
            d = os.path.join(out_root, name, ti)
            for fname, key in (("task.bddl", "bddl_sha256"), ("init.npy", "init_sha256"), ("report.json", "report_sha256")):
                p = os.path.join(d, fname)
                if not os.path.isfile(p) or sha256_file(p) != rec[key]:
                    bad.append(os.path.relpath(p, out_root))
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", default="single", help="single | all | comma-separated names")
    ap.add_argument("--tasks", default=None, help="comma-separated task numbers (default: the cell's tasks); for trials: "
                    "cell.json then lists only these tasks, so build the full cell before running it")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--oracle", default="auto", choices=("auto", "on", "off"))
    ap.add_argument("--combo-levels", default=None, help="JSON: team axis -> single cell name (Q79)")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)
    if a.verify:
        bad = verify(a.out)
        for p in bad:
            print("changed or missing:", p, file=sys.stderr)
        print("verify: {} files differ".format(len(bad)))
        return 1 if bad else 0
    levels = T.load_combo_levels(a.combo_levels)
    tasks = [int(x) for x in a.tasks.split(",")] if a.tasks else None
    if tasks is not None:
        print("note: --tasks {}: each cell.json will list only these tasks".format(tasks), file=sys.stderr)
    missing = []
    for cell in T.select(a.cells):
        if cell.kind == "combo" and levels is None:
            missing.append(cell.name)
            continue
        t0 = time.time()
        print("{}: {} ({:.0f}s)".format(cell.name, build_cell(cell, levels, tasks, a.out, a.oracle), time.time() - t0),
              flush=True)
    if missing:
        print("not built, combo levels needed (Q79, --combo-levels): " + ", ".join(missing), file=sys.stderr)
        return COMBO_LEVELS_MISSING_EXIT
    return 0


if __name__ == "__main__":
    sys.exit(main())
