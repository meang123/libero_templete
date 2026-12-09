"""The kit does not depend on the authors' machine or on pi0.5 code outside its one example adapter."""

import ast
import importlib.util
import sys
import sysconfig

from conftest import KIT

COPIED = {"bddl_ops.py", "build_cells.py", "cell_text.py", "fetch_libero_pro.py", "hue.py", "objects_reg.py",
          "oracle.py", "safe_pickle.py", "scene_build.py", "template_cells.py"}
PI05 = {"adapters/pi05_openpi.py", "tests/test_pi05_adapter.py"}
MODEL_SIDE = {"openpi", "openpi_client", "tyro", "imageio", "torch"}
STDLIB_ONLY = {"wire.py", "serve_adapter.py"}
SKIP_DIRS = {"built", "assets_gen", "external", "libero_config", "__pycache__"}
ABSENT = ["first" + "_measure", "/ho" + "me/"]


def kit_sources(suffixes):
    out = []
    for path in sorted(KIT.rglob("*")):
        rel = path.relative_to(KIT)
        if path.is_file() and path.suffix in suffixes and not (set(rel.parts[:-1]) & SKIP_DIRS):
            out.append(rel.as_posix())
    return out


def imported_roots(rel):
    tree = ast.parse((KIT / rel).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_model_side_packages_only_in_pi05_example():
    files = [r for r in kit_sources({".py"}) if r not in PI05]
    assert "wire.py" in files and "adapters/fake_single.py" in files
    for rel in files:
        assert not (imported_roots(rel) & MODEL_SIDE), (rel, imported_roots(rel) & MODEL_SIDE)


def is_stdlib(name):
    if name in sys.builtin_module_names:
        return True
    spec = importlib.util.find_spec(name)
    origin = spec.origin if spec else None
    if origin in ("built-in", "frozen"):
        return True
    stdlib = sysconfig.get_paths()["stdlib"]
    return bool(origin) and origin.startswith(stdlib) and "site-packages" not in origin


def test_wire_and_server_use_only_stdlib_and_numpy():
    kit_modules = {p.stem for p in KIT.glob("*.py")}
    for rel in STDLIB_ONLY:
        for root in imported_roots(rel):
            assert root == "numpy" or root in kit_modules or is_stdlib(root), (rel, root)


def test_new_files_name_no_machine_or_old_tree():
    files = [r for r in kit_sources({".py", ".sh"}) if r.split("/")[-1] not in COPIED]
    assert "make_bundle.sh" in files and "tests/test_independence.py" in files
    for rel in files:
        text = (KIT / rel).read_text(encoding="utf-8")
        for needle in ABSENT:
            assert needle not in text, (rel, needle)
