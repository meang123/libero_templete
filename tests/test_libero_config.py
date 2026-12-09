"""libero_config.py: finds LIBERO on sys.path without importing it and writes the five paths (contracts/cli.md)."""

import json
import sys

import libero_config

KEYS = {"assets", "bddl_files", "benchmark_root", "datasets", "init_states"}


def _fake_libero(tmp_path):
    """A LIBERO checkout layout (namespace `libero`, package `libero.libero`) whose import would fail loudly."""
    pkg = tmp_path / "site" / "libero" / "libero"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("raise RuntimeError('libero.libero must not be imported')\n")
    return pkg


def _read(path):
    """The written file is YAML made of `key: "json string"` lines."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split(": ", 1)
        out[key] = json.loads(value)
    return out


def test_writes_paths_without_importing_libero(tmp_path, monkeypatch):
    pkg = _fake_libero(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    out = tmp_path / "kit" / "libero_config"
    assert libero_config.main([], out_dir=str(out)) == 0
    cfg = _read(out / "config.yaml")
    assert set(cfg) == KEYS
    assert cfg["benchmark_root"] == str(pkg)
    assert cfg["bddl_files"] == str(pkg / "bddl_files") and cfg["init_states"] == str(pkg / "init_files")
    assert cfg["assets"] == str(pkg / "assets") and cfg["datasets"] == str(pkg.parent / "datasets")
    assert "libero.libero" not in sys.modules


def test_does_not_overwrite_without_force(tmp_path, monkeypatch, capsys):
    _fake_libero(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    out = tmp_path / "libero_config"
    out.mkdir()
    (out / "config.yaml").write_text("mine\n")
    assert libero_config.main([], out_dir=str(out)) == 1
    assert (out / "config.yaml").read_text() == "mine\n"
    assert "--force" in capsys.readouterr().err
    assert libero_config.main(["--force"], out_dir=str(out)) == 0
    assert set(_read(out / "config.yaml")) == KEYS


def test_libero_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(libero_config, "find_benchmark_root", lambda: "")
    assert libero_config.main([], out_dir=str(tmp_path / "libero_config")) == 1
    assert "PYTHONPATH" in capsys.readouterr().err
    assert not (tmp_path / "libero_config").exists()
