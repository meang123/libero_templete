"""adapters/template_adapter.py: unfilled blanks say which blank they are; the guide text is in the file (US2)."""

import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import KIT

TEMPLATE = KIT / "adapters" / "template_adapter.py"
BLANKS = ("채울 곳 1", "채울 곳 2", "채울 곳 3", "채울 곳 4")
NAMES = ("모델 불러오기", "관측 바꾸기", "행동 내기", "모델 정보")


def _module():
    spec = importlib.util.spec_from_file_location("template_adapter", str(TEMPLATE))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_blank_raises_naming_itself():
    m = _module()
    with pytest.raises(NotImplementedError, match="채울 곳 1"):
        m.Adapter()
    unfilled = m.Adapter.__new__(m.Adapter)
    with pytest.raises(NotImplementedError, match="채울 곳 4"):
        unfilled.info()
    obs = {"agentview_image": np.zeros((256, 256, 3), np.uint8)}
    with pytest.raises(NotImplementedError, match="채울 곳 2"):
        unfilled.act(obs, "pick up the alphabet soup", 7, True)
    with pytest.raises(NotImplementedError, match="채울 곳 3"):
        unfilled.predict(None, 7)


def test_guide_text_names_blanks_observation_and_action_rules():
    text = TEMPLATE.read_text(encoding="utf-8")
    for blank, name in zip(BLANKS, NAMES):
        assert blank in text and name in text, blank
    for key in ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat",
                "robot0_gripper_qpos", "episode_start", "uses_seed", "(N, 7)", "-1", "+1"):
        assert key in text, key
    assert "TODO" not in text


def test_unfilled_template_fails_the_check_with_blank_1():
    out = subprocess.run([sys.executable, str(KIT / "serve_adapter.py"), "--adapter", str(TEMPLATE), "--check"],
                         capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert out.returncode != 0 and "채울 곳 1" in out.stderr


@pytest.mark.parametrize("name", ["fake_single.py", "fake_chunk.py"])
def test_fake_adapters_pass_the_check(name):
    out = subprocess.run([sys.executable, str(KIT / "serve_adapter.py"), "--adapter", str(KIT / "adapters" / name),
                          "--check"], capture_output=True, text=True, timeout=120,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert out.returncode == 0 and "check ok" in out.stdout, out.stdout + out.stderr
