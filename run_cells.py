"""Runs built template cells against an adapter server; one JSON line per episode (contracts/cli.md, data-model.md).

The record, the resume rules and the cell checks follow 003's m9_template/template_record.py; the episode rules are in
episode_loop.py; the adapter server is reached through wire.py. LIBERO, robosuite and objects_reg (which imports LIBERO)
are imported inside functions, so this module imports without them.
Usage (LIBERO environment, from this folder): python run_cells.py --cells E1-0 --out-dir <run folder> [options]
Exit: 0 done, 10 stopped by --stop-after-unix (rerun to resume), 2 run folder from another setup or locked by another
runner, 3 adapter failure,
4 cell files or recorded episodes unlike cell.json.
"""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

import bddl_ops as B
import episode_loop as L
import template_cells as T
import wire

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAT = "libero_template_kit/1"
CAMERA_SIZE = 256
SIM_HORIZON = 1000  # robosuite refuses to step an env past this
RESEED_ENV_EACH_EPISODE = True
CODE_FILES = ("run_cells.py", "episode_loop.py", "wire.py", "template_cells.py", "objects_reg.py", "bddl_ops.py")
SEED_RULE = ("episode_loop.request_seeds(noise_seed_base, template_cells.seed_task_id(task), init_idx, repeat, "
             "max_steps)[k] for the k-th request of an episode")
DONE, OTHER_RUN, ADAPTER_FAILED, CELL_MISMATCH, STOPPED_EARLY = 0, 2, 3, 4, 10
Episode = Tuple[str, int, int, int]  # cell, task, init_idx, repeat


class RunMismatch(Exception):
    """The run folder holds episodes run with other settings, adapter info, renderer or GPU."""


class RunFolderBusy(Exception):
    """Another runner holds the run folder's lock."""


class CellMismatch(Exception):
    """Cell files, or the files that recorded episodes were made from, differ from cell.json."""


class AdapterClient:
    """One connection to serve_adapter.py; any failure is an episode_loop.AdapterError."""

    def __init__(self, host: str, port: int, timeout_s: float):
        try:
            self.sock = socket.create_connection((host, port), timeout=timeout_s)
        except OSError as e:
            raise L.AdapterError("cannot reach the adapter server at {}:{}: {}".format(host, port, e))

    def _ask(self, kind: str, fields: dict, arrays=None):
        try:
            wire.send(self.sock, kind, fields, arrays)
            answer = wire.recv(self.sock)
        except Exception as e:  # broken frame, closed connection, timeout (an OSError) or anything else
            raise L.AdapterError("{}: {}".format(type(e).__name__, e))
        if answer[0] == "error":
            raise L.AdapterError("the adapter answered with an error: {}".format(answer[1].get("message")))
        return answer

    def hello(self) -> dict:
        kind, fields, _ = self._ask("hello", {"protocol": wire.PROTOCOL})
        if kind != "info" or fields.get("protocol") != wire.PROTOCOL:
            raise L.AdapterError("hello was answered by {!r} with protocol {!r}, not info with protocol {}".format(
                kind, fields.get("protocol"), wire.PROTOCOL))
        problem = wire.check_info(fields.get("info"))
        if problem:
            raise L.AdapterError(problem)
        return fields["info"]

    def act(self, obs, instruction: str, seed: int, episode_start: bool):
        kind, fields, arrays = self._ask("act", {"instruction": instruction, "seed": seed,
                                                 "episode_start": episode_start}, obs)
        if kind != "actions" or "actions" not in arrays:
            raise L.AdapterError("act was answered by {!r} without an actions array".format(kind))
        return arrays["actions"], fields.get("used_seed")


def make_env(bddl_path: str, bddl_text: str):
    """LIBERO env of one cell task with 256 px cameras; registers the cell's extra object categories first."""
    config = os.path.join(os.environ["LIBERO_CONFIG_PATH"], "config.yaml")
    if not os.path.isfile(config):
        raise SystemExit("LIBERO 설정 파일이 없다. 먼저 python libero_config.py 를 돌린다.\n{} is missing".format(config))
    import objects_reg  # imports LIBERO
    from libero.libero.envs import OffScreenRenderEnv

    objects_reg.ensure_registered(bddl_text)
    return OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=CAMERA_SIZE, camera_widths=CAMERA_SIZE)


def read_renderer() -> str:
    """GL_RENDERER of a context made by robosuite's own context class, as the env makes its offscreen context."""
    try:
        from robosuite.utils.binding_utils import GLContext  # first: it sets PyOpenGL's platform from MUJOCO_GL
        from OpenGL import GL

        ctx = GLContext(max_width=64, max_height=64, device_id=-1)
        ctx.make_current()
        name = GL.glGetString(GL.GL_RENDERER)
        ctx.free()
    except Exception as e:  # any GL or import failure only leaves the record without a renderer name
        logging.warning("could not read the renderer: %s", e)
        return "unknown"
    return name.decode() if name else "unknown"


def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    names = out.stdout.strip().splitlines()
    return names[0].strip() if out.returncode == 0 and names else None


def versions() -> dict:
    found = {name: getattr(sys.modules.get(name), "__version__", None) for name in ("mujoco", "robosuite")}
    return dict({"python": platform.python_version(), "numpy": np.__version__}, **found)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_sha256() -> str:
    h = hashlib.sha256()
    for name in CODE_FILES:
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def load_cell(built: str, name: str) -> dict:
    path = os.path.join(built, name, "cell.json")
    if not os.path.isfile(path):
        raise CellMismatch("{}/cell.json is missing: the cell is not built".format(name))
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    for ti, rec in meta["tasks"].items():
        for fname, key in (("task.bddl", "bddl_sha256"), ("init.npy", "init_sha256"), ("report.json", "report_sha256")):
            p = os.path.join(built, name, ti, fname)
            if not os.path.isfile(p) or sha256_file(p) != rec[key]:
                raise CellMismatch("{}/{}/{} does not match cell.json".format(name, ti, fname))
    return meta


def done_episodes(index_path: str) -> Dict[Episode, dict]:
    """Finished episodes -> the cell files they were run from."""
    out = {}
    if not os.path.exists(index_path):
        return out
    with open(index_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:  # a line cut by a crash; that episode runs again
                continue
            out[(r["cell"], r["task"], r["init_idx"], r["repeat"])] = r["cell_sha256"]
    return out


def check_recorded(done: Dict[Episode, dict], metas: Dict[str, dict], built: str) -> None:
    """Resume only on episodes made from the current cell files (a rebuilt cell needs another --out-dir)."""
    for (cell, task, init_idx, rep), sha in sorted(done.items()):
        if cell not in metas:
            metas[cell] = load_cell(built, cell)
        files = metas[cell]["tasks"].get(str(task))
        if files is None or any(sha.get(k) != files[k] for k in ("bddl_sha256", "init_sha256")):
            raise CellMismatch("{} task {} init {} rep {} in this run folder was made from other cell files; "
                               "use another --out-dir".format(cell, task, init_idx, rep))


def end_with_newline(path: str) -> None:
    """A crash mid-write leaves a line without its newline; the next record must not be glued onto it."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
    if last != b"\n":
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n")


def make_run_meta(args, argv: List[str], info: dict) -> dict:
    return {
        "format": FORMAT,
        "settings": {"noise_seed_base": args.noise_seed_base, "max_steps": args.max_steps,
                     "num_steps_wait": args.num_steps_wait, "seed": args.seed,
                     "reseed_env_each_episode": RESEED_ENV_EACH_EPISODE, "camera_size": CAMERA_SIZE},
        "adapter_info": info,
        "machine": {"renderer": read_renderer(), "gpu": gpu_name(), "mujoco_gl": os.environ.get("MUJOCO_GL"),
                    "platform": platform.platform()},
        "versions": versions(),
        "code_sha256": code_sha256(),
        "seed_rule": SEED_RULE,
        "runner_args": argv,
    }


def check_run_meta(path: str, meta: dict) -> None:
    """Writes run_meta.json (.tmp, then rename), or checks that the run being resumed had the same setup."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        bad = {k: [old.get(k), meta[k]] for k in ("settings", "adapter_info") if old.get(k) != meta[k]}
        bad.update({"machine." + k: [old.get("machine", {}).get(k), meta["machine"][k]] for k in ("renderer", "gpu")
                    if old.get("machine", {}).get(k) != meta["machine"][k]})
        if bad:
            raise RunMismatch("{} was run with another setup {}; use another --out-dir".format(
                os.path.dirname(path), json.dumps(bad, ensure_ascii=False)))
        return
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def load_task(args, cell: str, ti_str: str) -> Tuple[dict, str, str, List[str], int]:
    """(report, task file text, container, objects that must go in, step limit) of one cell task, checked."""
    d = os.path.join(args.built, cell, ti_str)
    with open(os.path.join(d, "report.json"), encoding="utf-8") as f:
        report = json.load(f)
    with open(os.path.join(d, "task.bddl"), encoding="utf-8") as f:
        bddl_text = f.read()
    parsed = B.parse(bddl_text)
    targets = report["success_objects"] or [report["target"]]
    if parsed["goal_objects"] != targets:
        raise CellMismatch("{} task {}: the task file's goal names {} but the report's success_objects are {}".format(
            cell, ti_str, parsed["goal_objects"], targets))
    step_limit = args.max_steps * len(targets)
    if args.num_steps_wait + step_limit > SIM_HORIZON:
        raise SystemExit("{} 칸은 대기 {} + 최대 길이 {}스텝이 시뮬레이터의 한도 {}스텝을 넘는다. --max-steps를 줄이거나 "
                         "이 칸을 빼고 돌린다. 에피소드를 돌리지 않았다.".format(cell, args.num_steps_wait, step_limit, SIM_HORIZON))
    return report, bddl_text, B.container_instance(parsed), targets, step_limit


def run_task(args, client: AdapterClient, info: dict, cell: str, ti_str: str, files: dict,
             done: Dict[Episode, dict], index: str) -> int:
    ti = int(ti_str)
    d = os.path.join(args.built, cell, ti_str)
    report, bddl_text, container, targets, step_limit = load_task(args, cell, ti_str)
    init_states = np.load(os.path.join(d, "init.npy"), allow_pickle=False)
    usable = {r["idx"] for r in report["init_states"] if r["usable"]}
    ids = sorted(set(args.init_state_ids)) if args.init_state_ids is not None else list(range(len(init_states)))
    ids = [i for i in ids if args.include_unusable or i in usable]
    todo = [(i, rep) for i in ids for rep in range(args.repeats) if (cell, ti, i, rep) not in done]
    if not todo:
        return DONE
    env = make_env(os.path.join(d, "task.bddl"), bddl_text)
    env.seed(args.seed)
    problem = env.env
    prompt = report["prompt"]
    region = problem.parsed_problem["goal_state"][0][2]
    objects = list(problem.objects_dict.keys())
    if region != container + B.CONTAIN_SUFFIX:
        raise ValueError("{} task {}: goal region {} is not {}'s".format(cell, ti, region, container))
    for init_idx, rep in todo:
        if args.stop_after_unix is not None and time.time() > args.stop_after_unix:
            logging.warning("stop_after_unix reached before %s task %d init %d", cell, ti, init_idx)
            env.close()
            return STOPPED_EARLY
        seeds = L.request_seeds(args.noise_seed_base, T.seed_task_id(ti), init_idx, rep, step_limit)
        start = time.monotonic()
        result = L.run_episode(env, problem, client, objects, init_states[init_idx], prompt, seeds,
                               max_steps=step_limit, num_steps_wait=args.num_steps_wait, env_seed=args.seed,
                               uses_seed=info["uses_seed"], reseed_env_each_episode=RESEED_ENV_EACH_EPISODE)
        end = L.object_poses(problem, objects)
        rec = {
            "cell": cell, "task": ti, "init_idx": init_idx, "repeat": rep,
            "usable": init_idx in usable, "seed_task_id": T.seed_task_id(ti),
            "noise_seed_base": args.noise_seed_base, "success": result["success"],
            "success_rule": report["success_rule"], "termination": result["termination"],
            "steps": result["steps"], "chunks": result["chunks"], "actions_per_request": result["actions_per_request"],
            "prompt": prompt, "bddl_language": str(env.language_instruction),
            "step_limit": step_limit, "target": report["target"], "success_objects": targets,
            "first_in_basket": result["first_in"],
            "objects_start": result["objects_start"], "objects_end": end,
            "moved": L.classify(result["objects_start"], end),
            "container": container,
            "in_basket": sorted(o for o in objects if o != container and problem._eval_predicate(["in", o, region])),
            "cell_sha256": {k: files[k] for k in ("bddl_sha256", "init_sha256")},
            "wall_s": round(time.monotonic() - start, 2),
        }
        with open(index, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        done[(cell, ti, init_idx, rep)] = rec["cell_sha256"]
        logging.info("%s task %d init %d rep %d: %s", cell, ti, init_idx, rep, rec["termination"])
    env.close()
    return DONE


def run(args, argv: List[str]) -> int:
    """Holds an exclusive lock on <run folder>/.lock while it runs, so a second runner cannot append to the folder."""
    out_dir = args.out_dir if args.shard is None else os.path.join(args.out_dir, "p{}".format(args.shard[0]))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, ".lock"), "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RunFolderBusy("{} is locked by another runner ({})".format(out_dir, e))
        return run_locked(args, argv, out_dir)


def _selected(args, ti: int) -> bool:
    return (args.tasks is None or ti in args.tasks) and (args.shard is None or ti % args.shard[1] == args.shard[0])


def run_locked(args, argv: List[str], out_dir: str) -> int:
    index = os.path.join(out_dir, "episodes.jsonl")
    client = AdapterClient(args.host, args.port, args.timeout_s)
    info = client.hello()
    metas = {c.name: load_cell(args.built, c.name) for c in args.cells}
    done = done_episodes(index)
    check_recorded(done, dict(metas), args.built)
    todo = [(c.name, t) for c in args.cells for t in sorted(metas[c.name]["tasks"], key=int) if _selected(args, int(t))]
    for cell, ti_str in todo:
        load_task(args, cell, ti_str)
    meta = make_run_meta(args, argv, info)
    check_run_meta(os.path.join(out_dir, "run_meta.json"), meta)
    end_with_newline(index)
    for cell, ti_str in todo:
        code = run_task(args, client, info, cell, ti_str, metas[cell]["tasks"][ti_str], done, index)
        if code != DONE:
            return code
    return DONE


def _ints(text: str) -> List[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _cells(text: str):
    if text.strip() == "all":
        raise argparse.ArgumentTypeError("'all' would include the combination cells, which are not built; "
                                         "use 'single' or cell names")
    names = [n.strip() for n in text.split(",") if n.strip()]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise argparse.ArgumentTypeError("cell named more than once: {}".format(", ".join(repeated)))
    try:
        return T.select(text)
    except KeyError as e:
        raise argparse.ArgumentTypeError(str(e))


def _shard(text: str) -> Tuple[int, int]:
    i, k = (int(x) for x in text.split("/"))
    if not 0 <= i < k:
        raise argparse.ArgumentTypeError("--shard i/K needs 0 <= i < K, got {}".format(text))
    return i, k


def parse_args(argv: List[str]):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cells", required=True, type=_cells, help="'single' (the 20 single-axis cells) or names a,b")
    p.add_argument("--out-dir", required=True, help="run folder (episodes.jsonl, run_meta.json)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8400)
    p.add_argument("--tasks", type=_ints, default=None, help="task numbers a,b (default: all of the cell's)")
    p.add_argument("--init-state-ids", type=_ints, default=None, help="start states a,b (default: all usable)")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--include-unusable", action="store_true", help="also run start states marked unusable")
    p.add_argument("--shard", type=_shard, default=None, help="i/K: tasks with task %% K == i, into <out-dir>/p<i>")
    p.add_argument("--max-steps", type=int, default=280, help="policy steps for each object that must go in the basket")
    p.add_argument("--num-steps-wait", type=int, default=10)
    p.add_argument("--seed", type=int, default=7, help="env seed")
    p.add_argument("--noise-seed-base", type=int, default=0)
    p.add_argument("--timeout-s", type=float, default=600.0, help="seconds to wait for each adapter answer")
    p.add_argument("--stop-after-unix", type=float, default=None, help="start no episode after this unix time")
    p.add_argument("--built", default=os.path.join(HERE, "built"))
    return p.parse_args(argv)


def _fail(code: int, korean: str, e: Exception) -> int:
    print("{}\n{}: {}".format(korean, type(e).__name__, e), file=sys.stderr)
    return code


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(HERE, "libero_config"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return run(args, argv)
    except RunFolderBusy as e:
        return _fail(OTHER_RUN, "다른 실행기가 이 실행 폴더에 쓰고 있다. 그 실행이 끝난 뒤 다시 돌리거나 다른 --out-dir을 쓴다.", e)
    except RunMismatch as e:
        return _fail(OTHER_RUN, "실행 폴더에 다른 설정·어댑터 정보·렌더러·GPU로 돈 기록이 있다. 다른 --out-dir을 쓴다.", e)
    except L.AdapterError as e:
        return _fail(ADAPTER_FAILED, "어댑터가 실패해 멈췄다. 돌던 에피소드는 기록하지 않았다.", e)
    except CellMismatch as e:
        return _fail(CELL_MISMATCH, "칸 파일이나 기록된 에피소드가 cell.json의 지문과 다르다. 에피소드를 돌리지 않았다.", e)


if __name__ == "__main__":
    sys.exit(main())
