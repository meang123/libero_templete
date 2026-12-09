"""verify_cells.py on a small fake kit in a temporary folder (contracts/cli.md, data-model MANIFEST.sha256)."""

import hashlib
import json

import verify_cells as V


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fake_kit(root):
    files = {"README.md": b"read me\n", "run_cells.py": b"print('x')\n", "adapters/fake_single.py": b"a\n",
             "adapters/pi05_openpi.py": b"pi\n", "tests/test_pi05_adapter.py": b"t\n",
             "built/E1-0/0/task.bddl": b"(define)\n", "built/E1-0/0/init.npy": b"\x93NUMPY",
             "built/E1-0/0/report.json": b"{}\n",
             "libero_config/config.yaml": b"machine: path\n", "__pycache__/x.pyc": b"\0", "tests/__pycache__/y.pyc": b"\0",
             ".hidden": b"h"}
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    cell = {"tasks": {"0": {"bddl_sha256": _sha(files["built/E1-0/0/task.bddl"]),
                            "init_sha256": _sha(files["built/E1-0/0/init.npy"]),
                            "report_sha256": _sha(files["built/E1-0/0/report.json"])}}}
    (root / "built/E1-0/cell.json").write_text(json.dumps(cell))
    return root


def test_written_manifest_verifies(tmp_path, capsys):
    root = _fake_kit(tmp_path)
    assert V.main(["--write-manifest"], root=str(root)) == 0
    listed = [line.split("  ", 1)[1] for line in (root / "MANIFEST.sha256").read_text().splitlines()]
    assert listed == sorted(listed)
    assert "built/E1-0/cell.json" in listed and "adapters/fake_single.py" in listed
    assert not [p for p in listed if "__pycache__" in p or p.startswith((".", "libero_config/")) or p.startswith(
        "MANIFEST")]
    capsys.readouterr()
    assert V.main([], root=str(root)) == 0
    assert "ok" in capsys.readouterr().out


def test_changed_or_missing_file_is_named(tmp_path, capsys):
    root = _fake_kit(tmp_path)
    V.main(["--write-manifest"], root=str(root))
    (root / "run_cells.py").write_text("print('y')\n")
    (root / "README.md").unlink()
    capsys.readouterr()
    assert V.main([], root=str(root)) == 1
    out = capsys.readouterr().out
    assert "run_cells.py" in out and "README.md" in out


def test_new_file_only_warns(tmp_path, capsys):
    root = _fake_kit(tmp_path)
    V.main(["--write-manifest"], root=str(root))
    (root / "notes.txt").write_text("new\n")
    capsys.readouterr()
    assert V.main([], root=str(root)) == 0
    assert "notes.txt" in capsys.readouterr().err


def test_cell_file_unlike_cell_json_is_caught(tmp_path, capsys):
    root = _fake_kit(tmp_path)
    (root / "built/E1-0/0/report.json").write_text('{"changed": 1}\n')
    V.main(["--write-manifest"], root=str(root))  # the manifest agrees with the changed file; cell.json does not
    capsys.readouterr()
    assert V.main([], root=str(root)) == 1
    assert "built/E1-0/0/report.json" in capsys.readouterr().out


def test_removed_pi05_example_is_a_note(tmp_path, capsys):
    root = _fake_kit(tmp_path)
    V.main(["--write-manifest"], root=str(root))
    (root / "adapters/pi05_openpi.py").unlink()
    (root / "tests/test_pi05_adapter.py").unlink()
    capsys.readouterr()
    assert V.main([], root=str(root)) == 0
    assert "pi05_openpi.py" in capsys.readouterr().err


def test_missing_manifest_fails(tmp_path, capsys):
    root = _fake_kit(tmp_path)
    assert V.main([], root=str(root)) == 1
    assert "MANIFEST.sha256" in capsys.readouterr().out
