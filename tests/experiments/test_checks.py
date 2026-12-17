import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.experiments import intervals, splits

ROOT = Path(__file__).resolve().parents[2]


def _importer():
    spec = importlib.util.spec_from_file_location("importer", ROOT / "scripts/import_server_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_split_keeps_each_group_in_one_partition():
    groups = np.random.default_rng(1).integers(0, 80, size=1000)
    part = splits.make_split(groups, seed=0)
    for g in np.unique(groups):
        assert len(set(part[groups == g])) == 1
    assert set(part) == set(splits.PARTITIONS)


def test_halfwidth_uses_the_finite_sample_rank():
    y = np.arange(1, 20, dtype=float)          # residuals 1..19: ceil(0.9 * 20) = 18th smallest
    assert intervals.halfwidth(y, np.zeros_like(y)) == 18.0


def _zip(tmp_path, dest, content=b"a,b\n1,2\n", digest=None):
    path = tmp_path / "run.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("t.csv", content)
        z.writestr("manifest.json", json.dumps({"files": [
            {"path": "t.csv", "dest": dest, "sha256": digest or hashlib.sha256(content).hexdigest()}]}))
    return str(path)


def test_import_copies_and_keeps_differing_files(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    importer = _importer()
    importer.main([_zip(tmp_path, "results/t.csv")], root=root)
    assert (root / "results/t.csv").read_bytes() == b"a,b\n1,2\n"
    importer.main([_zip(tmp_path, "results/t.csv", b"new")], root=root)
    assert (root / "results/t.csv").read_bytes() == b"a,b\n1,2\n"
    importer.main([_zip(tmp_path, "results/t.csv", b"new"), "--overwrite"], root=root)
    assert (root / "results/t.csv").read_bytes() == b"new"


@pytest.mark.parametrize("dest,digest", [("../evil.csv", None), ("src/evil.py", None),
                                         ("results/../src/evil.py", None), ("results/t.csv", "0" * 64)])
def test_import_refuses_bad_manifest(tmp_path, dest, digest):
    root = tmp_path / "repo"
    root.mkdir()
    with pytest.raises(SystemExit):
        _importer().main([_zip(tmp_path, dest, digest=digest)], root=root)
    assert not [p for p in root.rglob("*") if p.is_file()]
