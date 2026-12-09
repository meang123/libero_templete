"""Runs simulator code in the LIBERO Python as a subprocess, so pytest itself needs no LIBERO (research R7).

The LIBERO Python is KIT_LIBERO_PY, or the Python running the tests. Simulator tests call `require_libero()` first and
are skipped, with the reason, when that Python cannot import `libero.libero.envs`.
"""

import functools
import os
import pathlib
import subprocess
import sys

import pytest

KIT = pathlib.Path(__file__).resolve().parent.parent


def libero_python() -> str:
    return os.environ.get("KIT_LIBERO_PY") or sys.executable


def sim_env() -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("LIBERO_CONFIG_PATH", str(KIT / "libero_config"))
    return env


def run_script(argv, timeout: float) -> subprocess.CompletedProcess:
    """`<LIBERO python> argv...` in the kit folder."""
    return subprocess.run([libero_python()] + list(argv), cwd=str(KIT), env=sim_env(), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=timeout)


def run(code: str, timeout: float) -> subprocess.CompletedProcess:
    """`<LIBERO python> -c code` in the kit folder (the kit's modules import by bare name)."""
    return run_script(["-c", code], timeout)


@functools.lru_cache(maxsize=None)
def skip_reason() -> str:
    """'' when the LIBERO Python imports libero.libero.envs, else why it does not."""
    try:
        out = run("import libero.libero.envs", timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "LIBERO Python {} did not run: {}".format(libero_python(), e)
    if out.returncode == 0:
        return ""
    last = (out.stderr.strip().splitlines() or ["no output"])[-1]
    return ("{} cannot import libero.libero.envs ({}); set KIT_LIBERO_PY to the LIBERO Python and run "
            "libero_config.py first".format(libero_python(), last))


def require_libero() -> None:
    reason = skip_reason()
    if reason:
        pytest.skip(reason)
