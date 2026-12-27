"""summarize_cells.py: counts, exclusions, Wilson interval, failure classes, model/machine columns, baseline-relative
value, incomplete cells, shard folders, and the checks that stop a bad sum (ported from the 003 summary test)."""

import csv
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import summarize_cells as S  # noqa: E402

SHA = {"bddl_sha256": "b" * 64, "init_sha256": "i" * 64}
META = {"format": "libero_template_kit/1",
        "settings": {"noise_seed_base": 0, "max_steps": 280, "num_steps_wait": 10, "seed": 7},
        "adapter_info": {"model": "fake model", "checkpoint": "ckpt-1", "uses_seed": True},
        "machine": {"renderer": "llvmpipe (LLVM 15.0.7, 256 bits)", "gpu": None, "mujoco_gl": "egl", "platform": "x"}}


def _cell_json(root, cell, tasks):
    """tasks: {task: (n_init, usable list)}"""
    os.makedirs(os.path.join(root, cell), exist_ok=True)
    meta = {"cell": cell, "tasks": {str(t): dict(SHA, n_init=n, usable=u) for t, (n, u) in tasks.items()}}
    with open(os.path.join(root, cell, "cell.json"), "w") as f:
        json.dump(meta, f)


def _ep(cell, task, init, success, moved=(), in_basket=(), termination=None, usable=True, target="soup_1",
        success_objects=None, rep=0, sha=None):
    return {"cell": cell, "task": task, "init_idx": init, "repeat": rep, "usable": usable, "success": success,
            "noise_seed_base": 0,
            "termination": termination or ("success" if success else "max_steps"), "target": target,
            "success_objects": success_objects or [target], "container": "basket_1", "moved": list(moved),
            "in_basket": list(in_basket), "cell_sha256": sha or dict(SHA)}


def _meta(d, **changes):
    """Writes run_meta.json; changes: settings=..., adapter_info=..., renderer=..., gpu=..., platform=..."""
    meta = json.loads(json.dumps(META))
    for k in ("settings", "adapter_info"):
        if k in changes:
            meta[k] = changes[k]
    for k in ("renderer", "gpu", "platform"):
        if k in changes:
            meta["machine"][k] = changes[k]
    with open(os.path.join(d, "run_meta.json"), "w") as f:
        json.dump(meta, f)


def _run(root, name, eps, meta=True):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "episodes.jsonl"), "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    if meta:
        _meta(d)
    return d


def _records(dirs):
    return S.load_runs(dirs)[0]


def test_failure_classes():
    assert S.fail_class(_ep("c", 0, 0, False, moved=["ketchup_1"], in_basket=["ketchup_1"])) == "other_object"
    assert S.fail_class(_ep("c", 0, 0, False, moved=["soup_1", "ketchup_1"], in_basket=["ketchup_1"])) == "other_object"
    assert S.fail_class(_ep("c", 0, 0, False, moved=["soup_1"])) == "dropped"
    assert S.fail_class(_ep("c", 0, 0, False, moved=["soup_1", "ketchup_1"])) == "dropped"
    assert S.fail_class(_ep("c", 0, 0, False, moved=["ketchup_1"])) == "other_object"
    assert S.fail_class(_ep("c", 0, 0, False, moved=["basket_1"])) == "no_grasp"  # the container moving is not a grasp
    assert S.fail_class(_ep("c", 0, 0, False)) == "no_grasp"
    copy = _ep("c", 0, 0, False, moved=["soup_2"], success_objects=["soup_1", "soup_2"])
    assert S.fail_class(copy) == "dropped"  # a copy of the target is the target
    assert S.fail_class(dict(copy, in_basket=["soup_2"])) == "partial"
    assert S.fail_class(dict(copy, in_basket=["ketchup_1", "soup_2"])) == "other_object"


def test_partly_filled_basket_is_a_failure_that_is_counted_apart(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "N-same-2", {0: (4, [0, 1, 2, 3])})
    two = dict(success_objects=["soup_1", "soup_2"])
    eps = [dict(_ep("N-same-2", 0, 0, True, in_basket=["soup_1", "soup_2"], **two), first_in_basket={"soup_1": 90, "soup_2": 300}),
           dict(_ep("N-same-2", 0, 1, False, moved=["soup_1"], in_basket=["soup_1"], **two), first_in_basket={"soup_1": 90, "soup_2": None}),
           dict(_ep("N-same-2", 0, 2, False, moved=["soup_1"], **two), first_in_basket={"soup_1": 80, "soup_2": None}),  # fell out again
           dict(_ep("N-same-2", 0, 3, False, **two), first_in_basket={"soup_1": None, "soup_2": None})]
    r, = S.summarize(_records([_run(str(tmp_path), "r", eps)]), built)
    assert (r["trials"], r["success"], r["one_or_more_in"]) == (4, 1, 3)
    assert (r["fail_partial"], r["fail_dropped"], r["fail_no_grasp"], r["fail_other_object"]) == (1, 1, 1, 0)


def test_records_made_before_first_in_basket_was_kept_still_sum(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (2, [0, 1])})
    r, = S.summarize(_records([_run(str(tmp_path), "r", [_ep("E1-0", 0, 0, True), _ep("E1-0", 0, 1, False)])]), built)
    assert (r["success"], r["one_or_more_in"], r["fail_partial"]) == (1, 1, 0)


def test_retention_compares_the_cell_with_the_baseline_on_the_cells_own_start_states(tmp_path):
    """The baseline fails on task 0 and wins on task 1; a cell with task 1 only must not look better than its baseline."""
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (2, [0, 1]), 1: (2, [0, 1])})
    _cell_json(built, "A-design", {1: (2, [0, 1])})
    base = [_ep("E1-0", 0, i, False) for i in (0, 1)] + [_ep("E1-0", 1, i, True) for i in (0, 1)]
    cell = [_ep("A-design", 1, i, i == 0) for i in (0, 1)]
    rows = {r["cell"]: r for r in S.summarize(_records([_run(str(tmp_path), "r", base + cell)]), built)}
    assert (rows["A-design"]["baseline_success"], rows["A-design"]["retention"]) == (2, pytest.approx(0.5))
    assert (rows["E1-0"]["baseline_success"], rows["E1-0"]["retention"]) == (2, 1.0)


def test_retention_is_empty_with_a_reason_when_the_baseline_lacks_the_start_states(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (2, [0, 1])})
    _cell_json(built, "P-xy-1", {0: (2, [0, 1])})
    eps = [_ep("E1-0", 0, 0, True), _ep("P-xy-1", 0, 0, True), _ep("P-xy-1", 0, 1, True)]
    rows = {r["cell"]: r for r in S.summarize(_records([_run(str(tmp_path), "r", eps)]), built)}
    assert rows["P-xy-1"]["retention"] is None and rows["P-xy-1"]["baseline_success"] is None
    assert "E1-0" in rows["P-xy-1"]["retention_note"] and "1 of 2" in rows["P-xy-1"]["retention_note"]


def test_a_simulator_exception_is_a_failed_trial(tmp_path):
    """A model whose actions break the simulator must not gain from it, in its rate or in its baseline (D-179)."""
    built = str(tmp_path / "built")
    for c in ("E1-0", "P-xy-1"):
        _cell_json(built, c, {0: (2, [0, 1])})
    broken = dict(termination="env_exception: mujoco unstable simulation", moved=["soup_1"])
    eps = [_ep("E1-0", 0, 0, True), _ep("E1-0", 0, 1, False, **broken),
           _ep("P-xy-1", 0, 0, True), _ep("P-xy-1", 0, 1, False, **broken)]
    rows = {r["cell"]: r for r in S.summarize(_records([_run(str(tmp_path), "r", eps)]), built)}
    r = rows["P-xy-1"]
    assert (r["trials"], r["success"], r["rate"], r["fail_env_error"], r["fail_dropped"]) == (2, 1, 0.5, 1, 0)
    assert r["complete"] and r["retention"] == 1.0


def test_records_of_the_old_any_copy_rule_are_refused_even_with_their_own_cell_files(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "N-same-2", {0: (1, [0])})
    old = dict(_ep("N-same-2", 0, 0, True), success_rule="or_over_copies")
    with pytest.raises(ValueError, match="or_over_copies"):
        S.summarize(_records([_run(str(tmp_path), "r", [old])]), built)


def test_wilson_matches_the_spreadsheet_formula():
    lo, hi = S.wilson(493, 500)
    assert lo == pytest.approx(0.97136, abs=1e-4) and hi == pytest.approx(0.99321, abs=1e-4)
    assert S.wilson(0, 0) == (None, None)
    lo, hi = S.wilson(0, 50)
    assert lo == 0.0 and 0.07 < hi < 0.08


def test_summary_counts_excludes_and_classifies(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (3, [0, 1, 2]), 1: (3, [0, 1])})
    eps = [_ep("E1-0", 0, 0, True), _ep("E1-0", 0, 1, False, moved=["ketchup_1"]),
           _ep("E1-0", 0, 2, False, termination="env_exception: mujoco unstable simulation"),
           _ep("E1-0", 1, 0, False, moved=["soup_1"]), _ep("E1-0", 1, 1, False, termination="max_steps"),
           _ep("E1-0", 1, 2, True, usable=False)]  # ran with --include-unusable: not a trial
    rows = S.summarize(_records([_run(str(tmp_path), "r1", eps)]), built)
    assert len(rows) == 1
    r = rows[0]
    assert (r["cell"], r["n_tasks"], r["trials"], r["success"]) == ("E1-0", 2, 5, 1)
    assert (r["excluded_unusable"], r["fail_env_error"]) == (1, 1)
    assert (r["fail_other_object"], r["fail_dropped"], r["fail_no_grasp"], r["fail_timeout"]) == (1, 1, 1, 3)
    assert r["rate"] == pytest.approx(0.2)


def test_rows_follow_the_cell_order_and_runs_merge(tmp_path):
    built = str(tmp_path / "built")
    for c in ("E1-0", "P-xy-1", "AN-Pos"):
        _cell_json(built, c, {0: (2, [0, 1])})
    a = _run(str(tmp_path), "a", [_ep("P-xy-1", 0, 0, True), _ep("E1-0", 0, 0, True)])
    b = _run(str(tmp_path), "b", [_ep("AN-Pos", 0, 0, False), _ep("E1-0", 0, 1, True)])
    rows = S.summarize(_records([a, b]), built)
    assert [r["cell"] for r in rows] == ["E1-0", "AN-Pos", "P-xy-1"]
    assert rows[0]["trials"] == 2


def test_duplicate_episode_is_an_error(tmp_path):
    a = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    b = _run(str(tmp_path), "b", [_ep("E1-0", 0, 0, False)])
    with pytest.raises(ValueError, match="twice"):
        S.load_runs([a, b])


def test_episode_from_other_cell_files_is_an_error(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (1, [0])})
    stale = _ep("E1-0", 0, 0, True, sha={"bddl_sha256": "x" * 64, "init_sha256": "i" * 64})
    with pytest.raises(ValueError, match="cell files"):
        S.summarize(_records([_run(str(tmp_path), "a", [stale])]), built)


def test_cut_last_line_is_skipped(tmp_path):
    d = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    with open(os.path.join(d, "episodes.jsonl"), "a") as f:
        f.write('{"cell": "E1-0", "task"')
    assert len(_records([d])) == 1


def test_cli_writes_csv_with_model_and_machine_columns(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (1, [0])})
    run = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    out = str(tmp_path / "summary.csv")
    assert S.main([run, "--built", built, "--out", out]) == 0
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0]) == list(S.COLUMNS) and rows[0]["cell"] == "E1-0" and rows[0]["success"] == "1"
    assert list(S.COLUMNS[:4]) == ["model", "checkpoint", "renderer", "gpu"]
    assert (rows[0]["model"], rows[0]["checkpoint"]) == ("fake model", "ckpt-1")
    assert (rows[0]["renderer"], rows[0]["gpu"]) == ("llvmpipe (LLVM 15.0.7, 256 bits)", "")  # gpu null -> empty
    by_task = list(csv.DictReader(open(str(tmp_path / "summary_by_task.csv"))))
    assert list(by_task[0]) == list(S.BY_TASK_COLUMNS) and (by_task[0]["task"], by_task[0]["success"]) == ("0", "1")
    assert list(S.BY_TASK_COLUMNS[:4]) == ["model", "checkpoint", "renderer", "gpu"]
    assert by_task[0]["model"] == "fake model"


def test_003_columns_are_kept_in_order():
    old = ("cell", "n_tasks", "trials", "excluded_unusable", "success", "rate", "wilson_lo", "wilson_hi",
           "fail_other_object", "fail_no_grasp", "fail_dropped", "fail_timeout", "fail_env_error", "baseline_success")
    assert S.COLUMNS[4:4 + len(old)] == old
    assert S.BY_TASK_COLUMNS[4:] == ("cell", "task", "usable_init", "trials", "success", "rate", "wilson_lo",
                                     "wilson_hi")


def test_by_task_rows_use_the_same_trials_as_the_cell_row(tmp_path):
    """Q82 (가), D-159: the cell rate pools all usable start states, and each task's rate is written beside it."""
    built = str(tmp_path / "built")
    _cell_json(built, "P-tilt", {2: (50, [0, 1, 2, 3, 4]), 4: (50, list(range(9)))})
    eps = [_ep("P-tilt", 2, 0, True), _ep("P-tilt", 2, 1, False),
           _ep("P-tilt", 4, 0, True), _ep("P-tilt", 4, 1, False, termination="env_exception: mujoco unstable simulation"),
           _ep("P-tilt", 4, 2, True, usable=False)]  # not a trial, as in the cell row
    records = _records([_run(str(tmp_path), "r", eps)])
    rows = S.summarize_by_task(records, built)
    got = [(r["cell"], r["task"], r["usable_init"], r["trials"], r["success"]) for r in rows]
    assert got == [("P-tilt", 2, 5, 2, 1), ("P-tilt", 4, 9, 2, 1)]
    assert rows[0]["rate"] == pytest.approx(0.5) and rows[0]["wilson_lo"] == pytest.approx(S.wilson(1, 2)[0])
    cell = S.summarize(records, built)[0]
    assert (cell["trials"], cell["success"]) == (sum(r["trials"] for r in rows), sum(r["success"] for r in rows))


def test_by_task_checks_cell_files_too(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (1, [0])})
    stale = _ep("E1-0", 0, 0, True, sha={"bddl_sha256": "x" * 64, "init_sha256": "i" * 64})
    with pytest.raises(ValueError, match="cell files"):
        S.summarize_by_task(_records([_run(str(tmp_path), "a", [stale])]), built)


def test_folder_without_episodes_is_skipped(tmp_path, capsys):
    a = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    empty = str(tmp_path / "b")
    os.makedirs(empty)
    assert len(_records([a, empty])) == 1
    assert "no episodes.jsonl" in capsys.readouterr().err


def test_episodes_without_run_meta_is_an_error(tmp_path):
    d = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)], meta=False)
    with pytest.raises(ValueError, match="run_meta.json"):
        S.load_runs([d])


def test_cut_lines_are_reported(tmp_path, capsys):
    d = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    with open(os.path.join(d, "episodes.jsonl"), "a") as f:
        f.write('{"cell": "E1-0", "ta\n')
    S.load_runs([d])
    assert "1 unreadable line" in capsys.readouterr().err


def test_mixed_noise_seed_base_is_an_error(tmp_path):
    a = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    other = dict(_ep("E1-0", 0, 1, True), noise_seed_base=1)
    b = _run(str(tmp_path), "b", [other])
    with pytest.raises(ValueError, match="noise_seed_base"):
        S.load_runs([a, b])


@pytest.mark.parametrize("change, what", [
    ({"settings": dict(META["settings"], max_steps=300)}, "settings"),
    ({"adapter_info": dict(META["adapter_info"], checkpoint="ckpt-2")}, "adapter_info"),
    ({"renderer": "NVIDIA GeForce RTX 5070/PCIe/SSE2"}, "machine.renderer"),
    ({"gpu": "NVIDIA B200"}, "machine.gpu"),
])
def test_runs_that_differ_are_not_mixed(tmp_path, change, what):
    a = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    b = _run(str(tmp_path), "b", [_ep("E1-0", 0, 1, True)])
    _meta(b, **change)
    with pytest.raises(ValueError, match=what.replace(".", r"\.")):
        S.load_runs([a, b])
    _meta(b)
    assert len(_records([a, b])) == 2


def test_other_platform_alone_is_not_a_difference(tmp_path):
    a = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    b = _run(str(tmp_path), "b", [_ep("E1-0", 0, 1, True)])
    _meta(b, platform="another")
    assert len(_records([a, b])) == 2


def test_cli_exits_1_and_says_what_differs(tmp_path, capsys):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (2, [0, 1])})
    a = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    b = _run(str(tmp_path), "b", [_ep("E1-0", 0, 1, True)])
    _meta(b, adapter_info=dict(META["adapter_info"], model="other model"))
    out = str(tmp_path / "summary.csv")
    assert S.main([a, b, "--built", built, "--out", out]) == 1
    err = capsys.readouterr().err
    assert "adapter_info" in err and "other model" in err
    assert not os.path.exists(out)


def test_cli_exits_1_on_a_duplicate_episode(tmp_path, capsys):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (1, [0])})
    a = _run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])
    b = _run(str(tmp_path), "b", [_ep("E1-0", 0, 0, True)])
    assert S.main([a, b, "--built", built, "--out", str(tmp_path / "s.csv")]) == 1
    assert "twice" in capsys.readouterr().err


def test_incomplete_cell_is_marked(tmp_path, capsys):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (3, [0, 1, 2]), 1: (3, [0, 1, 2])})
    rows = S.summarize(_records([_run(str(tmp_path), "a", [_ep("E1-0", 0, 0, True)])]), built)
    assert rows[0]["trials"] == 1
    assert (rows[0]["planned"], rows[0]["complete"]) == (6, False)
    assert "E1-0: 1 of 6 usable episodes" in capsys.readouterr().err


def test_complete_cell_is_marked_complete(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {0: (2, [0, 1])})
    eps = [_ep("E1-0", 0, 0, True), _ep("E1-0", 0, 1, False, termination="env_exception: X")]
    rows = S.summarize(_records([_run(str(tmp_path), "a", eps)]), built)
    assert (rows[0]["planned"], rows[0]["complete"]) == (2, True)  # an env exception still ran the episode


def test_retention_is_the_rate_over_the_baseline_rate(tmp_path):
    built = str(tmp_path / "built")
    for c in ("E1-0", "P-xy-1"):
        _cell_json(built, c, {0: (4, [0, 1, 2, 3])})
    eps = [_ep("E1-0", 0, i, i < 2) for i in range(4)] + [_ep("P-xy-1", 0, i, i < 1) for i in range(4)]
    rows = {r["cell"]: r for r in S.summarize(_records([_run(str(tmp_path), "a", eps)]), built)}
    assert rows["E1-0"]["retention"] == pytest.approx(1.0) and rows["E1-0"]["retention_note"] == ""
    assert rows["P-xy-1"]["retention"] == pytest.approx(0.5) and rows["P-xy-1"]["retention_note"] == ""


def test_retention_is_empty_with_a_reason_when_the_baseline_has_no_success(tmp_path):
    built = str(tmp_path / "built")
    for c in ("E1-0", "P-xy-1"):
        _cell_json(built, c, {0: (2, [0, 1])})
    eps = [_ep("E1-0", 0, 0, False), _ep("E1-0", 0, 1, False), _ep("P-xy-1", 0, 0, True), _ep("P-xy-1", 0, 1, False)]
    run = _run(str(tmp_path), "a", eps)
    rows = S.summarize(_records([run]), built)
    assert all(r["retention"] is None for r in rows)
    assert all("E1-0" in r["retention_note"] and "0 success" in r["retention_note"] for r in rows)
    out = str(tmp_path / "summary.csv")
    assert S.main([run, "--built", built, "--out", out]) == 0
    written = list(csv.DictReader(open(out)))
    assert all(r["retention"] == "" and "0 success" in r["retention_note"] for r in written)


def test_retention_is_empty_with_a_reason_when_the_baseline_was_not_run(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "P-xy-1", {0: (1, [0])})
    rows = S.summarize(_records([_run(str(tmp_path), "a", [_ep("P-xy-1", 0, 0, True)])]), built)
    assert rows[0]["retention"] is None and "E1-0" in rows[0]["retention_note"]


def test_shard_folders_are_merged(tmp_path):
    built = str(tmp_path / "built")
    _cell_json(built, "E1-0", {t: (1, [0]) for t in range(3)})
    run = str(tmp_path / "run")
    _run(run, "p0", [_ep("E1-0", 0, 0, True)])
    _run(run, "p1", [_ep("E1-0", 1, 0, False)])
    _run(run, "p2", [_ep("E1-0", 2, 0, True)])
    assert S.expand_runs([run]) == [os.path.join(run, "p0"), os.path.join(run, "p1"), os.path.join(run, "p2")]
    rows = S.summarize(_records(S.expand_runs([run])), built)
    assert (rows[0]["trials"], rows[0]["success"], rows[0]["complete"]) == (3, 2, True)
    out = str(tmp_path / "summary.csv")
    assert S.main([run, "--built", built, "--out", out]) == 0
    assert list(csv.DictReader(open(out)))[0]["trials"] == "3"


def test_shard_folders_sort_by_number_and_duplicates_across_shards_stop(tmp_path):
    run = str(tmp_path / "run")
    for i in (10, 2):
        _run(run, "p{}".format(i), [_ep("E1-0", 0, 0, True)])
    assert S.expand_runs([run]) == [os.path.join(run, "p2"), os.path.join(run, "p10")]
    with pytest.raises(ValueError, match="twice"):
        S.load_runs(S.expand_runs([run]))
