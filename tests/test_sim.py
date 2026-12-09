"""Simulator checks in the LIBERO Python (sim_harness): one real episode through the adapter server, resume, and
env creation for a copies cell and a recoloured-asset cell. Skipped with the reason when LIBERO cannot be imported.

Rendering follows MUJOCO_GL (default egl) and the machine's EGL settings, passed through the environment.
"""

import json

import pytest

import sim_harness
from conftest import KIT, start_server


@pytest.fixture
def adapter_port():
    proc, port = start_server(KIT / "adapters" / "fake_single.py")
    yield port
    proc.kill()
    proc.communicate()


def test_one_episode_records_and_resumes(adapter_port, tmp_path):
    sim_harness.require_libero()
    out = tmp_path / "run"
    argv = ["run_cells.py", "--cells", "E1-0", "--tasks", "0", "--init-state-ids", "0", "--max-steps", "20",
            "--port", str(adapter_port), "--out-dir", str(out)]
    first = sim_harness.run_script(argv, timeout=1200)
    assert first.returncode == 0, first.stdout[-3000:] + first.stderr[-3000:]
    lines = [json.loads(line) for line in open(str(out / "episodes.jsonl"))]
    assert len(lines) == 1
    r = lines[0]
    assert r["termination"] == "max_steps" and r["steps"] == 20 and r["chunks"] == 20
    assert r["actions_per_request"] == [1, 1] and r["success"] is False
    assert set(r["objects_start"]) == set(r["objects_end"]) and "alphabet_soup_1" in r["objects_start"]
    meta = json.loads((out / "run_meta.json").read_text())
    renderer = meta["machine"]["renderer"]
    assert isinstance(renderer, str) and renderer
    print("renderer recorded:", renderer)
    again = sim_harness.run_script(argv, timeout=1200)
    assert again.returncode == 0, again.stderr[-3000:]
    assert len(open(str(out / "episodes.jsonl")).readlines()) == 1


CODE = """
import json, os, numpy as np
import run_cells as R
for cell in ("N-same-2", "A-color-1"):
    d = os.path.join("built", cell, "0")
    text = open(os.path.join(d, "task.bddl")).read()
    env = R.make_env(os.path.join(d, "task.bddl"), text)
    env.seed(7)
    env.reset()
    obs = env.set_init_state(np.load(os.path.join(d, "init.npy"), allow_pickle=False)[0])
    objects = sorted(env.env.objects_dict)
    print(json.dumps({"cell": cell, "objects": objects, "image": list(obs["agentview_image"].shape)}))
    env.close()
"""


def test_copies_and_colour_cells_build_their_envs():
    sim_harness.require_libero()
    out = sim_harness.run(CODE, timeout=1200)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    got = {r["cell"]: r for r in (json.loads(line) for line in out.stdout.splitlines() if line.startswith("{"))}
    assert {"alphabet_soup_1", "alphabet_soup_2"} <= set(got["N-same-2"]["objects"])
    assert "alphabet_soup_1" in got["A-color-1"]["objects"]
    assert got["N-same-2"]["image"] == got["A-color-1"]["image"] == [256, 256, 3]
