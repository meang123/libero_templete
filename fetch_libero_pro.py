"""Downloads the LIBERO-PRO files the template's reference cells need, pinned to fixed revisions (research R3).

- Hugging Face `zhouxueyang/LIBERO-Pro` at `HF_REV`: BDDL and start states of `libero_object_swap` (AN-Pos) and
  `libero_object_object` (AN-Obj), 10 + 10 each.
- GitHub `Zxy-MLlab/LIBERO-PRO` at `GH_COMMIT`: the 10 object assets those files use; with `--with-shift` also the planar
  shift files `libero_object_temp_x0.1..0.3` (optional cells AN-x7/14/21 and the shift-rule test).

Every file is checked against the git blob hash (or LFS sha256) that the pinned tree lists, then written atomically.
`manifest.json` records path, size, sha256, URL and revisions. Standard library only, Python 3.8 syntax.
Usage: python fetch_libero_pro.py [--out m9_template/external/libero_pro] [--with-shift] [--verify]
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from typing import Dict, Iterable, List, Tuple

GH_REPO = "Zxy-MLlab/LIBERO-PRO"
GH_COMMIT = "eafdb809426b13153aa1e4c42d6601844217dfec"
HF_REPO = "zhouxueyang/LIBERO-Pro"
HF_REV = "c86fc3b8293185a6f373677018ff3e37f8391602"  # dataset head on 2026-12-04

ASSETS = (
    "stable_hope_objects/bigger_alphabet_soup", "stable_hope_objects/blue_ketchup", "stable_hope_objects/green_bbq_sauce",
    "stable_hope_objects/green_butter", "stable_hope_objects/green_chocolate_pudding",
    "stable_hope_objects/red_cream_cheese", "stable_hope_objects/red_salad_dressing", "stable_hope_objects/yellow_milk",
    "stable_hope_objects/yellow_tomato_sauce", "stable_scanned_objects/red_basket",
)
SHIFT_DIRS = tuple("{}/libero_object_temp_x0.{}".format(kind, lvl) for kind in ("bddl_files", "init_files")
                   for lvl in (1, 2, 3))
HF_DIRS = tuple("{}/libero_object_{}".format(kind, which) for kind in ("bddl_files", "init_files")
                for which in ("swap", "object"))
GH_PREFIX = "libero/libero/"
USER_AGENT = "m9-template-fetch"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def select_github(tree: dict, with_shift: bool) -> List[Tuple[str, str, str]]:
    """(dest path, repo path, blob sha1) for each needed blob of the pinned tree."""
    if tree.get("sha") != GH_COMMIT:
        raise ValueError("tree is from {} not {}".format(tree.get("sha"), GH_COMMIT))
    if tree.get("truncated"):
        raise ValueError("GitHub returned a truncated tree")
    wanted = ["assets/" + a + "/" for a in ASSETS] + ([d + "/" for d in SHIFT_DIRS] if with_shift else [])
    out = []
    for item in tree["tree"]:
        if item["type"] != "blob" or not item["path"].startswith(GH_PREFIX):
            continue
        rel = item["path"][len(GH_PREFIX):]
        if any(rel.startswith(w) for w in wanted):
            out.append((rel, item["path"], item["sha"]))
    return out


def check_hf_entry(entry: dict, data: bytes) -> bool:
    if "lfs" in entry:
        return sha256(data) == entry["lfs"]["oid"]
    return git_blob_sha1(data) == entry["oid"]


def write_manifest(root: str, files: List[dict], revisions: Dict[str, object]) -> None:
    path = os.path.join(root, "manifest.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"revisions": revisions, "files": sorted(files, key=lambda r: r["path"])}, f, indent=1)
    os.replace(path + ".tmp", path)


def verify_manifest(root: str) -> List[str]:
    """Paths whose bytes no longer match the manifest (missing files count)."""
    with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    bad = []
    for rec in man["files"]:
        p = os.path.join(root, rec["path"])
        if not os.path.isfile(p):
            bad.append(rec["path"])
            continue
        with open(p, "rb") as fh:
            if sha256(fh.read()) != rec["sha256"]:
                bad.append(rec["path"])
    return bad


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _save(root: str, rel: str, data: bytes) -> None:
    dst = os.path.join(root, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".tmp", "wb") as f:
        f.write(data)
    os.replace(dst + ".tmp", dst)


def _existing(root: str, rel: str) -> bytes:
    p = os.path.join(root, rel)
    if not os.path.isfile(p):
        return b""
    with open(p, "rb") as f:
        return f.read()


def _hf_jobs() -> Iterable[Tuple[str, str, dict]]:
    for d in HF_DIRS:
        url = "https://huggingface.co/api/datasets/{}/tree/{}/{}".format(HF_REPO, HF_REV, d)
        entries = [e for e in json.loads(_get(url)) if e["type"] == "file"]
        if len(entries) != 10:
            raise ValueError("{}: expected 10 files, got {}".format(d, len(entries)))
        for e in entries:
            yield e["path"], "https://huggingface.co/datasets/{}/resolve/{}/{}".format(HF_REPO, HF_REV, e["path"]), e


def fetch(root: str, with_shift: bool) -> int:
    os.makedirs(root, exist_ok=True)
    records, failed = [], []
    tree = json.loads(_get("https://api.github.com/repos/{}/git/trees/{}?recursive=1".format(GH_REPO, GH_COMMIT)))
    gh = select_github(tree, with_shift)
    expected_assets = len(set(rel.split("/")[2] for rel, _, _ in gh if rel.startswith("assets/")))
    if expected_assets != len(ASSETS):
        raise ValueError("found {} of {} asset folders in the tree".format(expected_assets, len(ASSETS)))
    for rel, repo_path, blob in gh:
        url = "https://raw.githubusercontent.com/{}/{}/{}".format(GH_REPO, GH_COMMIT, repo_path)
        data = _existing(root, rel)
        if git_blob_sha1(data) != blob:
            data = _get(url)
            if git_blob_sha1(data) != blob:
                failed.append(rel)
                continue
            _save(root, rel, data)
        records.append({"path": rel, "size": len(data), "sha256": sha256(data), "url": url, "source": "github"})
    for rel, url, entry in _hf_jobs():
        data = _existing(root, rel)
        if not check_hf_entry(entry, data):
            data = _get(url)
            if not check_hf_entry(entry, data):
                failed.append(rel)
                continue
            _save(root, rel, data)
        records.append({"path": rel, "size": len(data), "sha256": sha256(data), "url": url, "source": "huggingface"})
    write_manifest(root, records, {"github": {"repo": GH_REPO, "commit": GH_COMMIT},
                                   "huggingface": {"repo": HF_REPO, "revision": HF_REV}, "with_shift": with_shift})
    total = sum(r["size"] for r in records)
    print("fetched {} files, {:.1f} MB, {} failed".format(len(records), total / 1e6, len(failed)))
    for rel in failed:
        print("  hash mismatch:", rel, file=sys.stderr)
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "libero_pro"))
    ap.add_argument("--with-shift", action="store_true")
    ap.add_argument("--verify", action="store_true", help="only check the files against manifest.json")
    a = ap.parse_args(argv)
    if a.verify:
        bad = verify_manifest(a.out)
        for rel in bad:
            print("changed or missing:", rel, file=sys.stderr)
        return 1 if bad else 0
    return fetch(a.out, a.with_shift)


if __name__ == "__main__":
    sys.exit(main())
