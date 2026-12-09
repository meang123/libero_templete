"""Writes libero_config/config.yaml next to this file, pointing at the LIBERO found on sys.path (contracts/cli.md).

LIBERO stops to ask for its paths on first import when its config file is missing, so this finds the package without
importing it. The keys and paths are those of LIBERO's own default (`libero.libero.get_default_path_dict`). The runner
and the tests use this file through LIBERO_CONFIG_PATH; ~/.libero is not touched.
Usage (LIBERO environment, from this folder): python libero_config.py [--force]
"""

import argparse
import importlib.util
import json
import os
import sys

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libero_config")


def find_benchmark_root() -> str:
    """Folder of the `libero.libero` package, or '' when `libero` is not on sys.path."""
    spec = importlib.util.find_spec("libero")
    for location in (spec.submodule_search_locations or []) if spec else []:
        root = os.path.join(location, "libero")
        if os.path.isfile(os.path.join(root, "__init__.py")):
            return os.path.abspath(root)
    return ""


def main(argv=None, out_dir: str = OUT_DIR) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--force", action="store_true", help="overwrite an existing config.yaml")
    args = p.parse_args(argv)
    path = os.path.join(out_dir, "config.yaml")
    if os.path.exists(path) and not args.force:
        print("설정 파일이 이미 있어 그대로 둔다. 다시 쓰려면 --force를 준다.\n{} exists; pass --force to overwrite it"
              .format(path), file=sys.stderr)
        return 1
    root = find_benchmark_root()
    if not root:
        print("LIBERO를 찾지 못했다. LIBERO 저장소 폴더를 PYTHONPATH에 넣거나 설치한다.\n"
              "no `libero` package on sys.path; add the LIBERO checkout to PYTHONPATH or install it", file=sys.stderr)
        return 1
    paths = {
        "assets": os.path.join(root, "assets"),
        "bddl_files": os.path.join(root, "bddl_files"),
        "benchmark_root": root,
        "datasets": os.path.normpath(os.path.join(root, "..", "datasets")),
        "init_states": os.path.join(root, "init_files"),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for key in sorted(paths):  # a JSON string is a valid YAML double-quoted scalar
            f.write("{}: {}\n".format(key, json.dumps(paths[key], ensure_ascii=False)))
    os.replace(path + ".tmp", path)
    print("wrote {} (benchmark_root {})".format(path, root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
