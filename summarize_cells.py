"""Sums run folders into one row per cell (summary.csv) and one per cell and task (summary_by_task.csv).

Usage: python summarize_cells.py <run folder>... --out summary.csv [--built ./built]
Standard library and the kit's template_cells.py only; Python 3.8. Ported from 003's summarize_template.py: the same
columns and computations, with the model and machine columns in front and three more checks.
* A run folder holding p0/, p1/, ... (the runner's --shard output) is read as those shard folders.
* Folders whose run_meta.json differ in `settings`, `adapter_info`, `machine.renderer` or `machine.gpu` are not mixed
  (exit 1 and the differing values); the same (cell, task, start state, repeat) twice is an error, and so is another
  noise_seed_base (cells must stay paired). A folder without episodes.jsonl is skipped with a warning; a folder with
  episodes but no run_meta.json is an error. Unreadable (cut) lines are skipped and reported.
* Every episode's cell files (BDDL and start-state sha256) must match built/<cell>/cell.json.
* Not trials: start states the build marked unusable (counted per cell from cell.json, also if they were run with
  --include-unusable) and episodes the simulator ended with an exception.
* Failure classes: another object in the container, or only other objects moved -> other_object; the target (or a
  copy) moved but is not in the container -> dropped; nothing but the container moved -> no_grasp; some but not all of
  several targets in the container -> partial. fail_timeout counts failures that ran to max_steps, across the classes.
* one_or_more_in: trials in which at least one target was in the container at some step (equal to success when the cell
  has one target).
* planned / complete: usable episodes the cell has (times repeats) and whether all of them are in these runs.
* retention: the cell's rate over the baseline cell's (E1-0) rate, as the spreadsheet's '유지율(E1-0 대비)' column. Left
  empty when it cannot be computed; retention_note says why. retention_same_init: the same, but the baseline rate is
  taken over the cell's own (task, start state, repeat). Left empty when one of the cell's trials has no baseline trial.
"""

import argparse
import csv
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import template_cells as T  # noqa: E402

Z95 = 1.96
ENV_ERROR_PREFIX = "env_exception"
BASELINE = "E1-0"
IDENT_COLUMNS = ("model", "checkpoint", "renderer", "gpu")
COLUMNS = IDENT_COLUMNS + (
    "cell", "n_tasks", "trials", "excluded_unusable", "excluded_env_error", "success", "rate", "wilson_lo",
    "wilson_hi", "fail_other_object", "fail_no_grasp", "fail_dropped", "fail_timeout",
    "planned", "complete", "retention", "retention_note", "retention_same_init", "fail_partial", "one_or_more_in")
BY_TASK_COLUMNS = IDENT_COLUMNS + ("cell", "task", "usable_init", "trials", "success", "rate", "wilson_lo",
                                   "wilson_hi")
SHARD_DIR = re.compile(r"p(\d+)$")


def expand_runs(run_dirs: List[str]) -> List[str]:
    """A folder with p<i>/ shard folders stands for them (and for itself only if it also holds episodes.jsonl)."""
    out = []
    for d in run_dirs:
        shards = []
        if os.path.isdir(d):
            shards = sorted((n for n in os.listdir(d) if SHARD_DIR.match(n) and os.path.isdir(os.path.join(d, n))),
                            key=lambda n: int(n[1:]))
        if not shards or os.path.isfile(os.path.join(d, "episodes.jsonl")):
            out.append(d)
        out.extend(os.path.join(d, n) for n in shards)
    return out


def _compared(meta: dict) -> Dict[str, object]:
    """The run_meta values that must be equal in every merged folder."""
    machine = meta.get("machine") or {}
    return {"settings": meta.get("settings"), "adapter_info": meta.get("adapter_info"),
            "machine.renderer": machine.get("renderer"), "machine.gpu": machine.get("gpu")}


def _check_meta(d: str, state: dict) -> None:
    path = os.path.join(d, "run_meta.json")
    if not os.path.isfile(path):
        raise ValueError("{} has episodes.jsonl but no run_meta.json (model and machine unknown)".format(d))
    with open(path, encoding="utf-8") as f:
        compared = _compared(json.load(f))
    if "compared" not in state:
        state["compared"], state["from"] = compared, d
        return
    diff = {k: (state["compared"][k], v) for k, v in compared.items() if v != state["compared"][k]}
    if diff:
        raise ValueError("{} differs from {} in {}".format(
            d, state["from"], "; ".join("{}: {!r} vs {!r}".format(k, a, b) for k, (a, b) in diff.items())))


def _ident(state: dict) -> Dict[str, Optional[str]]:
    compared = state.get("compared")
    if compared is None:
        return {k: None for k in IDENT_COLUMNS}
    info = compared["adapter_info"] or {}
    return {"model": info.get("model"), "checkpoint": info.get("checkpoint"),
            "renderer": compared["machine.renderer"], "gpu": compared["machine.gpu"]}


def load_runs(run_dirs: List[str]) -> Tuple[List[dict], Dict[str, Optional[str]]]:
    """(episodes of all folders, the shared model/checkpoint/renderer/gpu)."""
    seen: Dict[Tuple[str, int, int, int], str] = {}
    state: dict = {}
    out = []
    for d in run_dirs:
        path = os.path.join(d, "episodes.jsonl")
        if not os.path.isfile(path):
            print("{}: no episodes.jsonl (a shard with no task, or not started); skipped".format(d), file=sys.stderr)
            continue
        _check_meta(d, state)
        bad = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:  # a line cut by a crash; the runner reruns that episode on resume
                    bad += 1
                    continue
                key = (rec["cell"], rec["task"], rec["init_idx"], rec["repeat"])
                if key in seen:
                    raise ValueError("episode {} appears twice ({} and {})".format(key, seen[key], path))
                if state.setdefault("noise_seed_base", rec["noise_seed_base"]) != rec["noise_seed_base"]:
                    raise ValueError("{}: noise_seed_base {} differs from {} (cells would not be paired)".format(
                        path, rec["noise_seed_base"], state["noise_seed_base"]))
                seen[key] = path
                out.append(rec)
        if bad:
            print("{}: {} unreadable line(s) skipped (cut by a crash; rerun the same command to redo them)".format(
                path, bad), file=sys.stderr)
    return out, _ident(state)


def wilson(k: int, n: int, z: float = Z95) -> Tuple[Optional[float], Optional[float]]:
    """Same formula as the spreadsheet's 95% columns."""
    if n == 0:
        return None, None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def fail_class(rec: dict) -> str:
    targets = set(rec["success_objects"])
    container = rec["container"]
    if any(o not in targets for o in rec["in_basket"]):
        return "other_object"
    if rec["in_basket"]:
        return "partial"
    moved = set(rec["moved"]) - {container}
    if moved & targets:
        return "dropped"
    if moved:
        return "other_object"
    return "no_grasp"


def _any_in(rec: dict) -> bool:
    return rec["success"] or any(step is not None for step in rec.get("first_in_basket", {}).values())


def _same_init_retention(trials: List[dict], baseline: Dict[Tuple[int, int, int], bool]) -> Optional[float]:
    pairs = [(r["success"], baseline[k]) for r in trials for k in [(r["task"], r["init_idx"], r["repeat"])]
             if k in baseline]
    wins = sum(b for _, b in pairs)
    return sum(c for c, _ in pairs) / wins if wins and len(pairs) == len(trials) else None


def _load_cell(built: str, cell: str) -> dict:
    path = os.path.join(built, cell, "cell.json")
    if not os.path.isfile(path):
        raise ValueError("episodes of {} but {} is missing".format(cell, path))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _cell_order(name: str) -> Tuple[int, str]:
    names = [c.name for c in T.CELLS]
    return (names.index(name) if name in names else len(names), name)


def _checked_cells(records: List[dict], built: str) -> List[Tuple[str, dict, List[dict]]]:
    """(cell, cell.json, episodes) in the spreadsheet's cell order; every episode's cell files must match cell.json."""
    by_cell: Dict[str, List[dict]] = {}
    for r in records:
        by_cell.setdefault(r["cell"], []).append(r)
    out = []
    for cell in sorted(by_cell, key=_cell_order):
        meta = _load_cell(built, cell)
        for r in by_cell[cell]:
            if r.get("success_rule", "official") != "official":
                raise ValueError("{} task {} init {}: scored by the old rule {!r}, where one copy was enough".format(
                    cell, r["task"], r["init_idx"], r["success_rule"]))
            files = meta["tasks"].get(str(r["task"]))
            if files is None or any(r["cell_sha256"][k] != files[k] for k in ("bddl_sha256", "init_sha256")):
                raise ValueError("{} task {} init {}: episode was run from other cell files than {}".format(
                    cell, r["task"], r["init_idx"], os.path.join(built, cell, "cell.json")))
        out.append((cell, meta, by_cell[cell]))
    return out


def _split(eps: List[dict]) -> Tuple[List[dict], List[dict]]:
    """(trials, env_error): unusable start states are neither; simulator exceptions are not trials."""
    env_error = [r for r in eps if r["usable"] and r["termination"].startswith(ENV_ERROR_PREFIX)]
    trials = [r for r in eps if r["usable"] and not r["termination"].startswith(ENV_ERROR_PREFIX)]
    return trials, env_error


def _add_retention(rows: List[dict]) -> None:
    base = next((r for r in rows if r["cell"] == BASELINE), None)
    if base is None:
        why = "{} not in these runs".format(BASELINE)
    elif base["rate"] is None:
        why = "{} has no trials".format(BASELINE)
    elif base["success"] == 0:
        why = "{} has 0 successes".format(BASELINE)
    else:
        why = ""
    for r in rows:
        if why:
            r["retention"], r["retention_note"] = None, why
        elif r["rate"] is None:
            r["retention"], r["retention_note"] = None, "no trials in this cell"
        else:
            r["retention"], r["retention_note"] = r["rate"] / base["rate"], ""


def summarize(records: List[dict], built: str, ident: Optional[Dict[str, Optional[str]]] = None) -> List[dict]:
    ident = ident or {k: None for k in IDENT_COLUMNS}
    rows = []
    baseline = {(r["task"], r["init_idx"], r["repeat"]): r["success"]
                for r in _split([r for r in records if r["cell"] == BASELINE])[0]}
    for cell, meta, eps in _checked_cells(records, built):
        tasks = sorted({r["task"] for r in eps})
        unusable = sum(meta["tasks"][str(t)]["n_init"] - len(meta["tasks"][str(t)]["usable"]) for t in tasks)
        trials, env_error = _split(eps)
        wins = sum(1 for r in trials if r["success"])
        fails = [r for r in trials if not r["success"]]
        classes = [fail_class(r) for r in fails]
        lo, hi = wilson(wins, len(trials))
        repeats = 1 + max(r["repeat"] for r in eps)
        planned = repeats * sum(len(v["usable"]) for v in meta["tasks"].values())
        if len(trials) + len(env_error) < planned:
            print("{}: {} of {} usable episodes in these runs (incomplete)".format(
                cell, len(trials) + len(env_error), planned), file=sys.stderr)
        rows.append(dict(ident, **{
            "cell": cell, "n_tasks": len(tasks), "trials": len(trials), "excluded_unusable": unusable,
            "excluded_env_error": len(env_error), "success": wins,
            "rate": wins / len(trials) if trials else None, "wilson_lo": lo, "wilson_hi": hi,
            "fail_other_object": classes.count("other_object"), "fail_no_grasp": classes.count("no_grasp"),
            "fail_dropped": classes.count("dropped"),
            "fail_timeout": sum(1 for r in fails if r["termination"] == "max_steps"),
            "planned": planned, "complete": len(trials) + len(env_error) >= planned,
            "retention_same_init": _same_init_retention(trials, baseline),
            "fail_partial": classes.count("partial"), "one_or_more_in": sum(1 for r in trials if _any_in(r)),
        }))
    _add_retention(rows)
    return rows


def summarize_by_task(records: List[dict], built: str,
                      ident: Optional[Dict[str, Optional[str]]] = None) -> List[dict]:
    """One row per (cell, task) over the same trials as summarize(); usable_init is the task's usable start states."""
    ident = ident or {k: None for k in IDENT_COLUMNS}
    rows = []
    for cell, meta, eps in _checked_cells(records, built):
        trials, _ = _split(eps)
        for task in sorted({r["task"] for r in eps}):
            mine = [r for r in trials if r["task"] == task]
            wins = sum(1 for r in mine if r["success"])
            lo, hi = wilson(wins, len(mine))
            rows.append(dict(ident, **{
                "cell": cell, "task": task, "usable_init": len(meta["tasks"][str(task)]["usable"]),
                "trials": len(mine), "success": wins, "rate": wins / len(mine) if mine else None,
                "wilson_lo": lo, "wilson_hi": hi}))
    return rows


def by_task_path(out: str) -> str:
    stem, ext = os.path.splitext(out)
    return stem + "_by_task" + (ext or ".csv")


def write_csv(rows: List[dict], out: str, columns: Tuple[str, ...] = COLUMNS) -> None:
    with open(out + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else round(r[k], 5) if isinstance(r[k], float) else r[k]) for k in columns})
    os.replace(out + ".tmp", out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run folders holding episodes.jsonl (or p<i>/ shard folders)")
    ap.add_argument("--built", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "built"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        records, ident = load_runs(expand_runs(a.runs))
        rows = summarize(records, a.built, ident)
        by_task = summarize_by_task(records, a.built, ident)
    except ValueError as e:
        print("요약을 멈춘다: 실행 폴더끼리 설정·모델·기계가 다르거나, 같은 에피소드가 두 번 있거나, 기록이 칸 파일과 맞지 않는다.",
              file=sys.stderr)
        print("{}: {}".format(type(e).__name__, e), file=sys.stderr)
        return 1
    write_csv(rows, a.out)
    write_csv(by_task, by_task_path(a.out), BY_TASK_COLUMNS)
    for r in rows:
        print("{cell}: {success}/{trials} (unusable {excluded_unusable}, env errors {excluded_env_error})".format(**r)
              + ("" if r["complete"] else " incomplete {}".format(r["planned"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
