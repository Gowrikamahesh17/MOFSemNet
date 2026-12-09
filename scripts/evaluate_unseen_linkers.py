#!/usr/bin/env python
"""Unseen-linker evaluation with separately calibrated 90% intervals.

Two split types, same partition sizes and same procedure, five seeds each:
  linker : every MOF with the same linker is in the same partition (no linker overlap)
  random : MOFs assigned at random (reference)

Partitions: train (fit), validation (early stopping only), calibration (interval half-width only), test (scores only).
Linker identity: RDKit canonical SMILES without stereochemistry, of the SMILES the model actually receives.
Models and settings are those already chosen in MOFSemNet_server_save_models.ipynb; nothing is tuned here.
The model code, features and graphs are taken from that notebook. Input and target scaling use TRAIN only.
Graphs are built from linker similarity over all MOFs (transductive: test inputs are visible, test PLD values are not).

Usage:  PYTHONPATH=. python scripts/evaluate_unseen_linkers.py
Writes  results/generalisation_checks/{split_assignments,split_counts,results_per_seed,results_summary}.csv
"""
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from rdkit import Chem

from export_model_predictions import load_notebook_setup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/generalisation_checks")
SEEDS = range(5)
FRACTIONS = {"test": 0.15, "calibration": 0.15, "validation": 0.10}   # train = the rest (about 60%)
TREES = ["extra_trees", "random_forest"]          # strongest tree with pore columns / without them
GRAPHS = [("residual_gcn", "semantic_molt5", 10),  # strongest graph model with pore columns
          ("graphsage", "hybrid_chemberta", 3)]    # strongest graph model without them
ALPHA = 0.10


def linker_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return smiles if mol is None else Chem.MolToSmiles(mol, isomericSmiles=False)


def make_split(groups, seed):
    """Shuffles the groups and fills test, calibration and validation up to their share of MOFs; the rest is train."""
    rng = np.random.default_rng(seed)
    members = pd.Series(np.arange(len(groups))).groupby(np.asarray(groups)).indices
    keys = sorted(members)
    rng.shuffle(keys)
    part = np.full(len(groups), "train", dtype=object)
    todo = [[name, int(round(f * len(groups)))] for name, f in FRACTIONS.items()]
    for key in keys:
        for slot in todo:
            if slot[1] >= len(members[key]):      # a group too big for the space left goes on to the next partition
                part[members[key]] = slot[0]
                slot[1] -= len(members[key])
                break
    return part


def halfwidth(y, p):
    r = np.sort(np.abs(y - p))
    return float(r[min(len(r) - 1, int(np.ceil((len(r) + 1) * (1 - ALPHA))) - 1)])


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        for sub in ("graphs", "features"):
            os.makedirs(os.path.join(scratch, sub), exist_ok=True)
        ns = load_notebook_setup(os.path.join(ROOT, "MOFSemNet_server_save_models.ipynb"),
                                 os.path.join(ROOT, "data/raw/MOFCSD.csv"), os.path.join(ROOT, "data/embeddings"), scratch)
        graphs = {(g, k): ns["get_graph"](g, k, "none")[:2] for _, g, k in GRAPHS}
    df, y, features = ns["df"], ns["LABELS"], ns["FEATURES"]
    keys = df["linker_smiles"].map({s: linker_key(s) for s in df["linker_smiles"].unique()})

    assign = pd.DataFrame({"refcode": df["refcode"], "linker_id": keys})
    counts, rows = [], []
    for split_type in ("linker", "random"):
        for seed in SEEDS:
            part = make_split(keys if split_type == "linker" else np.arange(len(df)), seed)
            assign[f"{split_type}_seed{seed}"] = part
            idx = {p: np.where(part == p)[0] for p in ("train", "validation", "calibration", "test")}
            seen = set(keys.iloc[idx["train"]])
            for p, i in idx.items():
                counts.append({"split": split_type, "seed": seed, "partition": p, "mofs": len(i),
                               "unique_linkers": keys.iloc[i].nunique(),
                               "linkers_also_in_train": 0 if p == "train" else len(set(keys.iloc[i]) & seen)})
            if split_type == "linker":
                sets = [set(keys.iloc[i]) for i in idx.values()]
                assert sum(map(len, sets)) == len(set().union(*sets)), "linker overlap between partitions"
            ns["TRAIN"], ns["VAL"] = idx["train"], idx["validation"]   # used by the notebook's training functions

            for mode in ("with_pore", "chemistry_only"):
                X = features[mode]
                scaled = X.copy()
                if mode == "with_pore":
                    cols = [1024, 1025]
                    mu, sd = X[idx["train"]][:, cols].mean(0), X[idx["train"]][:, cols].std(0)
                    scaled[:, cols] = (X[:, cols] - mu) / sd

                def record(family, model, graph, k, pred):
                    q = halfwidth(y[idx["calibration"]], pred[idx["calibration"]])
                    yt, pt = y[idx["test"]], pred[idx["test"]]
                    covered = np.abs(yt - pt) <= q
                    row = {"split": split_type, "seed": seed, "mode": mode, "family": family, "model": model, "graph": graph, "k": k,
                           **ns["metrics"](yt, pt), "coverage_90": float(covered.mean()), "width_90_A": 2 * q}
                    cat = df["pld_category"].values[idx["test"]]
                    for c in ("nonporous", "small pore", "medium pore", "large pore"):
                        row[f"coverage_{c.split()[0]}"] = float(covered[cat == c].mean())
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_per_seed.csv"), index=False, float_format="%.4f")
                    print(f"{split_type} s{seed} {mode:14s} {model:13s} {graph:18s} r2={row['r2']:.3f} mae={row['mae']:.3f} "
                          f"cov={row['coverage_90']:.3f} width={row['width_90_A']:.2f} ({time.time() - t0:.0f}s)", flush=True)

                for name in TREES:
                    m = ns["fit_tree"](name, ns["make_tree"](name, ns["TREE_SETTINGS"][name], seed), X)
                    record("tree", name, "-", 0, m.predict(X))
                for kind, graph, k in GRAPHS:
                    ei, ew = graphs[(graph, k)]
                    _, _, pred = ns["train_gnn"](kind, ns["GNN_SETTINGS"][kind], scaled, ei, ew, seed)
                    record("gnn", kind, graph, k, pred)
                    assert ns["GNN_SETTINGS"][kind] == ns["GNN_SETTINGS_NO_EDGE"][kind], "no-edge settings differ"
                    _, _, pred = ns["train_gnn"](kind, ns["GNN_SETTINGS"][kind], scaled,
                                                 np.zeros((2, 0), np.int64), np.zeros(0, np.float32), seed)
                    record("no_edge", kind, f"none (vs {graph})", 0, pred)

            assign.to_csv(os.path.join(OUT, "split_assignments.csv"), index=False)
            pd.DataFrame(counts).to_csv(os.path.join(OUT, "split_counts.csv"), index=False)

    res = pd.DataFrame(rows)
    summary = res.drop(columns=["seed", "k"]).groupby(["split", "mode", "family", "model", "graph"]).agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(os.path.join(OUT, "results_summary.csv"), index=False, float_format="%.4f")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
