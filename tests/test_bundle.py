"""make_bundle.sh packs the manifest's files and nothing else. KIT_SLOW=1 builds and unpacks the real archive."""

import os
import subprocess
import sys
import tarfile

import pytest

from conftest import KIT

SCRIPT = KIT / "make_bundle.sh"


def packed_paths():
    out = subprocess.run(["sh", str(SCRIPT), "--list"], check=True, stdout=subprocess.PIPE, universal_newlines=True)
    return out.stdout.splitlines()


def test_list_is_manifest_files_plus_manifest():
    listed = {line.split("  ", 1)[1] for line in (KIT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines() if line}
    paths = packed_paths()
    assert len(paths) == len(set(paths))
    assert set(paths) == listed | {"MANIFEST.sha256"}


def test_list_has_no_run_output_or_hidden_files():
    for rel in packed_paths():
        parts = rel.split("/")
        assert not any(p.startswith(".") for p in parts), rel
        assert "__pycache__" not in parts and "libero_config" not in parts and "runs" not in parts, rel
        assert (KIT / rel).is_file(), rel


def test_script_has_no_machine_paths():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "/ho" + "me/" not in text and "first" + "_measure" not in text


def test_refuses_without_argument():
    assert subprocess.run(["sh", str(SCRIPT)], stderr=subprocess.PIPE).returncode == 1


@pytest.mark.skipif(os.environ.get("KIT_SLOW") != "1", reason="builds the whole archive; set KIT_SLOW=1")
def test_archive_unpacks_and_verifies(tmp_path):
    archive = tmp_path / "kit.tar.gz"
    env = dict(os.environ, KIT_PY=sys.executable)
    done = subprocess.run(["sh", str(SCRIPT), str(archive)], env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, universal_newlines=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "size:" in done.stdout and "sha256:" in done.stdout
    dest = tmp_path / "unpacked"
    dest.mkdir()
    with tarfile.open(str(archive)) as tar:
        names = tar.getnames()
        tar.extractall(str(dest))
    assert sorted(n[len("libero_template_kit/"):] for n in names) == sorted(packed_paths())
    check = subprocess.run([sys.executable, "verify_cells.py"], cwd=str(dest / "libero_template_kit"),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert check.returncode == 0, check.stdout + check.stderr
