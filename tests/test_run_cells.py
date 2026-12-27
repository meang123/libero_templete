"""run_cells.py with a fake env factory and a real adapter server (no simulator): record, resume, exit codes."""

import json
import os
import re
import shutil

import pytest

import bddl_ops as B
import run_cells as R
from conftest import KIT, FakeEnv, start_server

RECORD_KEYS = {"cell", "task", "init_idx", "repeat", "usable", "seed_task_id", "noise_seed_base", "success",
               "success_rule", "termination", "steps", "chunks", "actions_per_request", "prompt", "bddl_language",
               "target", "success_objects", "objects_start", "objects_end", "moved", "container", "in_basket",
               "first_in_basket", "step_limit", "cell_sha256", "wall_s"}
FAST = ["--max-steps", "4", "--num-steps-wait", "2"]


@pytest.fixture
def kit(monkeypatch, tmp_path):
    """Fake envs (events per cell name), fake renderer and GPU strings, adapter servers on free ports."""
    state = {"envs": [], "events": {}, "renderer": "fake renderer", "gpu": "fake gpu", "procs": []}

    def make_env(bddl_path, bddl_text):
        objects = [name for name, _ in B.parse(bddl_text)["objects"]]
        goal = [["in", o, region] for o, region in re.findall(r"\(In ([^\s)]+) ([^\s)]+)\)", bddl_text)]
        cell = os.path.basename(os.path.dirname(os.path.dirname(bddl_path)))
        env = FakeEnv(objects, goal, state["events"].get(cell))
        state["envs"].append(env)
        return env

    def run(adapter, *argv):
        proc, port = start_server(KIT / "adapters" / adapter if "/" not in str(adapter) else adapter)
        state["procs"].append(proc)
        return R.main(["--port", str(port), "--out-dir", str(tmp_path / "run")] + list(argv))

    monkeypatch.setattr(R, "make_env", make_env)
    monkeypatch.setattr(R, "read_renderer", lambda: state["renderer"])
    monkeypatch.setattr(R, "gpu_name", lambda: state["gpu"])
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "libero_config"))
    state["run"], state["out"] = run, tmp_path / "run"
    yield state
    for p in state["procs"]:
        p.kill()
        p.communicate()


def _lines(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if os.path.exists(path) else []


def test_records_every_key_and_resumes(kit):
    assert kit["run"]("fake_single.py", "--cells", "E1-0", "--tasks", "0", "--init-state-ids", "1,0,1", *FAST) == 0
    lines = _lines(kit["out"] / "episodes.jsonl")
    assert [(r["cell"], r["task"], r["init_idx"], r["repeat"]) for r in lines] == [("E1-0", 0, 0, 0), ("E1-0", 0, 1, 0)]
    for r in lines:
        assert set(r) == RECORD_KEYS
        assert r["termination"] == "max_steps" and r["steps"] == 4 and r["chunks"] == 4
        assert r["actions_per_request"] == [1, 1] and r["seed_task_id"] == 3000 and r["usable"] is True
        assert r["prompt"] == "pick up the alphabet soup and place it in the basket" and r["container"] == "basket_1"
    meta = json.loads((kit["out"] / "run_meta.json").read_text())
    assert not os.path.exists(str(kit["out"] / "run_meta.json") + ".tmp")
    assert meta["format"] == "libero_template_kit/1"
    assert meta["settings"] == {"noise_seed_base": 0, "max_steps": 4, "num_steps_wait": 2, "seed": 7,
                                "reseed_env_each_episode": True, "camera_size": 256}
    assert meta["adapter_info"]["model"] == "fake_single"
    assert meta["machine"]["renderer"] == "fake renderer" and meta["machine"]["gpu"] == "fake gpu"
    assert {"python", "numpy", "mujoco", "robosuite"} <= set(meta["versions"]) and len(meta["code_sha256"]) == 64

    made = len(kit["envs"])
    assert kit["run"]("fake_single.py", "--cells", "E1-0", "--tasks", "0", "--init-state-ids", "0,1", *FAST) == 0
    assert len(_lines(kit["out"] / "episodes.jsonl")) == 2 and len(kit["envs"]) == made  # nothing left to run


@pytest.mark.parametrize("change", ["settings", "adapter", "renderer", "gpu"])
def test_resume_refuses_another_setup(kit, change, capsys):
    args = ["--cells", "E1-0", "--tasks", "0", "--init-state-ids", "0"] + FAST
    assert kit["run"]("fake_single.py", *args) == 0
    adapter = "fake_chunk.py" if change == "adapter" else "fake_single.py"
    if change == "settings":
        args += ["--noise-seed-base", "1"]
    kit[change] = "other" if change in ("renderer", "gpu") else None
    assert kit["run"](adapter, *args[:5], "1", *args[6:]) == 2  # init state 1 is new work
    assert len(_lines(kit["out"] / "episodes.jsonl")) == 1
    assert "--out-dir" in capsys.readouterr().err


def test_changed_cell_file_stops_before_any_episode(kit, tmp_path, capsys):
    built = tmp_path / "built"
    shutil.copytree(str(KIT / "built" / "E1-0"), str(built / "E1-0"))
    with open(str(built / "E1-0" / "3" / "task.bddl"), "a") as f:
        f.write("\n")
    assert kit["run"]("fake_single.py", "--cells", "E1-0", "--built", str(built), *FAST) == 4
    assert "E1-0/3/task.bddl" in capsys.readouterr().err
    assert kit["envs"] == [] and _lines(kit["out"] / "episodes.jsonl") == []


def test_recorded_line_from_other_cell_files_stops_before_any_episode(kit, capsys):
    args = ["--cells", "E1-0", "--tasks", "0", "--init-state-ids", "0"] + FAST
    assert kit["run"]("fake_single.py", *args) == 0
    index = kit["out"] / "episodes.jsonl"
    line = _lines(index)[0]
    line["cell_sha256"]["bddl_sha256"] = "0" * 64
    index.write_text(json.dumps(line) + "\n")
    made = len(kit["envs"])
    assert kit["run"]("fake_single.py", "--cells", "E1-0", "--tasks", "1", "--init-state-ids", "0", *FAST) == 4
    assert "E1-0" in capsys.readouterr().err and len(kit["envs"]) == made


def test_cut_last_line_is_kept_apart_and_rerun(kit):
    args = ["--cells", "E1-0", "--tasks", "0", "--init-state-ids", "0"] + FAST
    assert kit["run"]("fake_single.py", *args) == 0
    with open(str(kit["out"] / "episodes.jsonl"), "a") as f:
        f.write('{"cell": "E1-0", "task"')
    assert kit["run"]("fake_single.py", "--cells", "E1-0", "--tasks", "0", "--init-state-ids", "0,1", *FAST) == 0
    raw = (kit["out"] / "episodes.jsonl").read_text().splitlines()
    assert len(raw) == 3 and json.loads(raw[2])["init_idx"] == 1


def test_shard_runs_its_tasks_into_its_own_folder(kit):
    assert kit["run"]("fake_chunk.py", "--cells", "E1-0", "--init-state-ids", "0", "--shard", "1/3", *FAST) == 0
    lines = _lines(kit["out"] / "p1" / "episodes.jsonl")
    assert [r["task"] for r in lines] == [1, 4, 7]
    assert all(r["actions_per_request"] == [8, 8] and r["chunks"] == 1 for r in lines)
    assert not (kit["out"] / "episodes.jsonl").exists()


def test_stop_after_unix(kit):
    assert kit["run"]("fake_single.py", "--cells", "E1-0", "--tasks", "0", "--stop-after-unix", "0", *FAST) == 10
    assert _lines(kit["out"] / "episodes.jsonl") == []


def test_adapter_failure_exits_3_without_a_line_for_that_episode(kit, tmp_path, capsys):
    adapter = tmp_path / "flaky.py"
    adapter.write_text(
        "import numpy as np\n"
        "class Adapter:\n"
        "    calls = 0\n"
        "    def info(self):\n"
        "        return {'model': 'flaky', 'checkpoint': '-', 'uses_seed': False}\n"
        "    def act(self, obs, instruction, seed, episode_start):\n"
        "        Adapter.calls += 1\n"
        "        if Adapter.calls == 6:\n"
        "            raise RuntimeError('out of memory')\n"
        "        return np.zeros((1, 7))\n")
    assert kit["run"](adapter, "--cells", "E1-0", "--tasks", "0", "--init-state-ids", "0,1", *FAST) == 3
    assert [r["init_idx"] for r in _lines(kit["out"] / "episodes.jsonl")] == [0]
    err = capsys.readouterr().err
    assert "어댑터" in err and "out of memory" in err


def test_hello_without_required_info_exits_3(kit, monkeypatch, capsys):
    monkeypatch.setattr(R.wire, "PROTOCOL", 2)  # the server answers protocol 1
    assert kit["run"]("fake_single.py", "--cells", "E1-0", "--tasks", "0", *FAST) == 3
    assert "protocol" in capsys.readouterr().err


def test_unusable_start_states_are_skipped_unless_asked(kit):
    args = ["--cells", "N-same-2", "--tasks", "2", "--init-state-ids", "37,38"] + FAST
    assert kit["run"]("fake_single.py", *args) == 0
    assert [(r["init_idx"], r["usable"]) for r in _lines(kit["out"] / "episodes.jsonl")] == [(37, True)]
    assert kit["run"]("fake_single.py", *args, "--include-unusable") == 0
    assert [(r["init_idx"], r["usable"]) for r in _lines(kit["out"] / "episodes.jsonl")] == [(37, True), (38, False)]


def test_one_copy_in_the_basket_is_not_a_success(kit):
    kit["events"] = {"N-same-2": {3: ("put", "alphabet_soup_2")}, "E1-0": {3: ("put", "salad_dressing_1")}}
    assert kit["run"]("fake_single.py", "--cells", "N-same-2,E1-0", "--tasks", "0", "--init-state-ids", "0",
                      *FAST) == 0
    same, base = _lines(kit["out"] / "episodes.jsonl")
    assert same["success"] is False and same["termination"] == "max_steps"
    assert same["success_objects"] == ["alphabet_soup_1", "alphabet_soup_2"] and same["in_basket"] == ["alphabet_soup_2"]
    assert same["first_in_basket"] == {"alphabet_soup_1": None, "alphabet_soup_2": 2}
    assert same["step_limit"] == same["steps"] == 8  # --max-steps 4 for each of the two copies
    assert same["prompt"] == "put both alphabet soups in the basket"
    assert base["success"] is False and base["success_objects"] == ["alphabet_soup_1"]
    assert base["step_limit"] == base["steps"] == 4 and base["first_in_basket"] == {"alphabet_soup_1": None}


def test_the_episode_ends_when_the_last_copy_is_in(kit):
    kit["events"] = {"N-same-3": {3: ("put", "alphabet_soup_3"), 5: ("put", "alphabet_soup_1"),
                                  9: ("put", "alphabet_soup_2")}}
    assert kit["run"]("fake_single.py", "--cells", "N-same-3", "--tasks", "0", "--init-state-ids", "0", *FAST) == 0
    r, = _lines(kit["out"] / "episodes.jsonl")
    assert r["success"] is True and r["termination"] == "success" and r["steps"] == 8 and r["step_limit"] == 12
    assert r["first_in_basket"] == {"alphabet_soup_1": 4, "alphabet_soup_2": 8, "alphabet_soup_3": 2}
    assert r["prompt"] == "put all three alphabet soups in the basket"


def test_a_cell_whose_goal_names_fewer_objects_than_the_report_is_refused(kit, tmp_path, capsys):
    """Cells built under the old rule (one copy is enough) have one object in the goal and two in success_objects."""
    built = tmp_path / "built"
    shutil.copytree(str(KIT / "built" / "N-same-2"), str(built / "N-same-2"))
    d, cell_json = built / "N-same-2" / "0", built / "N-same-2" / "cell.json"
    text = (d / "task.bddl").read_text()
    (d / "task.bddl").write_text(text.replace(" (In alphabet_soup_2 basket_1_contain_region)", ""))
    assert (d / "task.bddl").read_text() != text
    meta = json.loads(cell_json.read_text())
    meta["tasks"]["0"]["bddl_sha256"] = R.sha256_file(str(d / "task.bddl"))
    cell_json.write_text(json.dumps(meta))
    shutil.copytree(str(KIT / "built" / "E1-0"), str(built / "E1-0"))
    assert kit["run"]("fake_single.py", "--cells", "E1-0,N-same-2", "--tasks", "0", "--built", str(built), *FAST) == 4
    assert "alphabet_soup_2" in capsys.readouterr().err
    assert kit["envs"] == [] and _lines(kit["out"] / "episodes.jsonl") == []  # E1-0 is not started either


def test_a_step_limit_past_the_simulators_horizon_is_refused_before_any_episode(kit):
    """robosuite ends an env after 1000 steps; 10 + 3 x 331 would turn every long N-same-3 episode into an env error."""
    argv = ["--cells", "E1-0,N-same-3", "--tasks", "0", "--init-state-ids", "0", "--max-steps", "331"]
    with pytest.raises(SystemExit, match="1000"):
        kit["run"]("fake_single.py", *argv)
    assert kit["envs"] == [] and _lines(kit["out"] / "episodes.jsonl") == []


def test_cells_option_takes_single_or_names_only(kit):
    with pytest.raises(SystemExit):
        R.parse_args(["--cells", "all", "--out-dir", "x"])
    with pytest.raises(SystemExit):
        R.parse_args(["--cells", "E1-0,NOPE", "--out-dir", "x"])
    assert len(R.parse_args(["--cells", "single", "--out-dir", "x"]).cells) == 20


def test_edited_adapter_file_is_another_setup_for_resume_and_summary(kit, tmp_path, capsys):
    import summarize_cells
    adapter = tmp_path / "my_adapter.py"
    shutil.copy(str(KIT / "adapters" / "fake_single.py"), str(adapter))
    one = ["--cells", "E1-0", "--tasks", "0"] + FAST
    assert kit["run"](adapter, *one, "--init-state-ids", "0") == 0
    with open(str(adapter), "a") as f:
        f.write("# edited, info() unchanged\n")
    assert kit["run"](adapter, *one, "--init-state-ids", "1") == 2
    assert "kit_adapter_sha256" in capsys.readouterr().err
    other = tmp_path / "run_edited"
    assert kit["run"](adapter, *one, "--init-state-ids", "1", "--out-dir", str(other)) == 0
    assert (kit["out"] / ".lock").exists()  # the runner's lock file does not disturb the summary
    assert summarize_cells.main([str(kit["out"]), "--out", str(tmp_path / "s1.csv")]) == 0
    capsys.readouterr()
    assert summarize_cells.main([str(kit["out"]), str(other), "--out", str(tmp_path / "s2.csv")]) == 1
    assert "kit_adapter_sha256" in capsys.readouterr().err


def test_repeated_cell_name_is_a_usage_error():
    with pytest.raises(SystemExit):
        R.parse_args(["--cells", "E1-0,P-yaw-90,E1-0", "--out-dir", "x"])


def test_an_episode_written_in_this_run_is_not_run_again(kit, monkeypatch):
    monkeypatch.setattr(R, "_cells", R.T.select)  # let a repeated name through to reach run_task twice
    assert kit["run"]("fake_single.py", "--cells", "E1-0,E1-0", "--tasks", "0", "--init-state-ids", "0", *FAST) == 0
    assert len(_lines(kit["out"] / "episodes.jsonl")) == 1 and len(kit["envs"]) == 1


def test_second_runner_on_the_same_folder_exits_2(kit, capsys):
    import fcntl
    os.makedirs(str(kit["out"] / "p1"))
    with open(str(kit["out"] / "p1" / ".lock"), "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert kit["run"]("fake_single.py", "--cells", "E1-0", "--shard", "1/3", "--init-state-ids", "0", *FAST) == 2
    assert "다른 실행기" in capsys.readouterr().err and kit["envs"] == []
    assert kit["run"]("fake_single.py", "--cells", "E1-0", "--shard", "1/3", "--init-state-ids", "0", *FAST) == 0


def test_any_failure_of_the_exchange_exits_3(kit, monkeypatch, capsys):
    def broken(sock):
        raise KeyError("arrays")
    monkeypatch.setattr(R.wire, "recv", broken)
    assert kit["run"]("fake_single.py", "--cells", "E1-0", "--tasks", "0", *FAST) == 3
    assert "KeyError" in capsys.readouterr().err
