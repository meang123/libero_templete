"""Checks the kit's files against MANIFEST.sha256 and every built cell against its cell.json (contracts/cli.md).

Usage (from this folder): python verify_cells.py                    -> exit 0 all match, 1 a file differs or is missing
                          python verify_cells.py --write-manifest   -> rewrite the list (the sending side only)
The list holds every file of the folder except itself, libero_config/, __pycache__ and hidden files. Files not in the
list only bring a warning. The pi0.5 example may be removed (FR-012): its two files missing is a note, not a failure.
"""

import argparse
import glob
import hashlib
import json
import os
import sys
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = "MANIFEST.sha256"
REMOVABLE = ("adapters/pi05_openpi.py", "tests/test_pi05_adapter.py")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def kit_files(root: str) -> List[str]:
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if not x.startswith(".") and x != "__pycache__"
                   and not (d == root and x == "libero_config")]
        for name in files:
            rel = os.path.relpath(os.path.join(d, name), root).replace(os.sep, "/")
            if not name.startswith(".") and rel != MANIFEST:
                out.append(rel)
    return sorted(out)


def write_manifest(root: str) -> int:
    path = os.path.join(root, MANIFEST)
    files = kit_files(root)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for rel in files:
            f.write("{}  {}\n".format(sha256_file(os.path.join(root, rel)), rel))
    os.replace(path + ".tmp", path)
    return len(files)


def read_manifest(root: str) -> Dict[str, str]:
    with open(os.path.join(root, MANIFEST), encoding="utf-8") as f:
        return {rel: sha for sha, rel in (line.rstrip("\n").split("  ", 1) for line in f if line.strip())}


def check(root: str) -> Tuple[List[str], List[str]]:
    """-> (problems, notes). A problem fails the check; a note does not."""
    problems, notes = [], []
    if os.path.isfile(os.path.join(root, MANIFEST)):
        listed = read_manifest(root)
        for rel, sha in sorted(listed.items()):
            path = os.path.join(root, rel)
            if not os.path.isfile(path):
                (notes if rel in REMOVABLE else problems).append("missing: " + rel)
            elif sha256_file(path) != sha:
                problems.append("changed: " + rel)
        notes += ["not in {}: {}".format(MANIFEST, rel) for rel in kit_files(root) if rel not in listed]
    else:
        problems.append("missing: " + MANIFEST)
    for cell_json in sorted(glob.glob(os.path.join(root, "built", "*", "cell.json"))):
        cell_dir = os.path.dirname(cell_json)
        with open(cell_json, encoding="utf-8") as f:
            tasks = json.load(f)["tasks"]
        for ti, rec in sorted(tasks.items()):
            for fname, key in (("task.bddl", "bddl_sha256"), ("init.npy", "init_sha256"),
                               ("report.json", "report_sha256")):
                path = os.path.join(cell_dir, ti, fname)
                if not os.path.isfile(path) or sha256_file(path) != rec[key]:
                    problems.append("does not match cell.json: " + os.path.relpath(path, root).replace(os.sep, "/"))
    return problems, notes


def main(argv=None, root: str = HERE) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--write-manifest", action="store_true", help="rewrite MANIFEST.sha256 from the files as they are")
    args = p.parse_args(argv)
    if args.write_manifest:
        print("wrote {} ({} files)".format(MANIFEST, write_manifest(root)))
        return 0
    problems, notes = check(root)
    for note in notes:
        print("note: " + note, file=sys.stderr)
    if problems:
        print("어긋나거나 없는 파일이 {}개 있다.".format(len(problems)))
        for line in problems:
            print(line)
        return 1
    print("ok: every file matches {} and every cell matches its cell.json".format(MANIFEST))
    return 0


if __name__ == "__main__":
    sys.exit(main())
