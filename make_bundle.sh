#!/bin/sh
# Packs the kit into one tar.gz after verify_cells.py passes (contracts/cli.md).
# Usage: ./make_bundle.sh <out.tar.gz>   exit 0 packed, 1 check failed or error
#        ./make_bundle.sh --list         print the paths that would be packed (no check, no archive)
# Env:   KIT_PY  Python that runs verify_cells.py (default python3)
# Packs exactly the files named in MANIFEST.sha256 plus MANIFEST.sha256, under a top folder libero_template_kit/.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${KIT_PY:-python3}

list_files() {
    sed 's/^[0-9a-f]*  //' "$HERE/MANIFEST.sha256" | grep -v '^$'
    echo MANIFEST.sha256
}

if [ "$#" -ne 1 ]; then
    echo "usage: $0 <out.tar.gz>" >&2
    exit 1
fi
if [ "$1" = "--list" ]; then
    list_files
    exit 0
fi

case "$1" in /*) OUT=$1 ;; *) OUT=$(pwd)/$1 ;; esac
if ! "$PY" "$HERE/verify_cells.py"; then
    echo "verify_cells.py failed: nothing was packed" >&2
    exit 1
fi

LIST=$(mktemp)
trap 'rm -f "$LIST"' EXIT
list_files | LC_ALL=C sort > "$LIST"
cd "$HERE"
tar --owner=0 --group=0 --numeric-owner --transform 's,^,libero_template_kit/,' -czf "$OUT" -T "$LIST"
echo "files:  $(wc -l < "$LIST")"
echo "size:   $(wc -c < "$OUT") bytes"
echo "sha256: $(sha256sum "$OUT" | cut -d' ' -f1)"
