#!/usr/bin/env python
"""Put the files of a downloaded run .zip into their repository folders.

Usage:  python scripts/import_server_results.py path/to/server_checks_run.zip [--overwrite] [--dry-run]

Only destinations under results/ and outputs/ are accepted, every file is checked against its SHA-256 in
manifest.json, and nothing is copied if any check fails. Existing, different files are kept unless --overwrite.
Weights and logs land in git-ignored folders under outputs/.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = ("results/", "outputs/")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(base, rel):
    p = (base / rel).resolve()
    if not p.is_relative_to(base.resolve()):
        raise SystemExit(f"refused: path leaves its folder: {rel}")
    return p


def main(argv=None, root=ROOT):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("zip")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(args.zip) as z:
            for name in z.namelist():
                inside(tmp, name)
            z.extractall(tmp)
        files = json.loads((tmp / "manifest.json").read_text())["files"]
        plan, kept = [], []
        for f in files:
            src = inside(tmp, f["path"])
            dest = inside(root, f["dest"])
            if not dest.relative_to(root.resolve()).as_posix().startswith(ALLOWED):
                raise SystemExit(f"refused: destination outside results/ and outputs/: {f['dest']}")
            if sha256(src) != f["sha256"]:
                raise SystemExit(f"refused: checksum mismatch: {f['path']}")
            if dest.exists() and sha256(dest) != f["sha256"] and not args.overwrite:
                kept.append(f["dest"])
            else:
                plan.append((src, dest))
        if not args.dry_run:
            for src, dest in plan:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
    print(f"{'would copy' if args.dry_run else 'copied'} {len(plan)} files; kept {len(kept)} existing files that differ")
    for d in kept[:20]:
        print("  kept:", d)
    if kept:
        print("Run again with --overwrite to replace them.")
    print("Next: python scripts/export_traceable_results.py   (refreshes results/MANIFEST.csv)")


if __name__ == "__main__":
    main()
