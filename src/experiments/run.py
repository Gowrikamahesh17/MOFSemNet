"""Runs every stage and writes one self-describing run folder (see manifest.json inside it).

    python -m src.experiments.run --data data/raw/MOFCSD.csv --emb-dir data/embeddings --out outputs/server_checks_run

Finished fits are skipped when it is run again with the same --out.
"""
import argparse
import json
import os
import platform
import sys
import time
import zipfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch

from . import config, data, graphs, intervals, models, splits
from .columns import check_columns

KEY = ["split", "seed", "mode", "model", "graph"]
# run-folder prefix -> repository folder
DESTINATIONS = {"column_check/": "results/1_column_check/", "unseen_linkers/": "results/2_unseen_linkers/",
                "mofgalaxynet/": "results/3_mofgalaxynet_baseline/", "weights/": "outputs/models/server_checks/",
                "logs/": "outputs/logs/server_checks/"}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def environment():
    import rdkit, sklearn, torch_geometric
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__, "scikit-learn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "rdkit": rdkit.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def collect_predictions(res, out):
    """One file with a row per (fit, MOF): the per-fit files in work/ are only there so that a run can be resumed."""
    parts = []
    for r in res.itertuples():
        f = os.path.join(out, f"work/predictions/{r.split}_s{r.seed}_{r.mode}_{r.model}_{r.graph}.csv.gz")
        d = pd.read_csv(f)
        d.insert(0, "graph", r.graph); d.insert(0, "model", r.model); d.insert(0, "family", r.family)
        d.insert(0, "mode", r.mode); d.insert(0, "seed", r.seed); d.insert(0, "split", r.split)
        parts.append(d)
    pd.concat(parts).to_csv(os.path.join(out, "unseen_linkers/predictions.csv.gz"), index=False)


def summarise(res, out):
    collect_predictions(res, out)
    num = res.drop(columns=["seed", "data_sha256", "script", "configuration", "device", "finished_at"])
    s = num.groupby(["split", "mode", "family", "model", "graph", "k"]).agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.reset_index().to_csv(os.path.join(out, "unseen_linkers/results_summary.csv"), index=False, float_format="%.4f")

    # MOFGalaxyNet-regression (cs2 graph) against MOFSemNet: same GNN, k, split and seed
    mg = os.path.join(out, "mofgalaxynet")
    gnn = res[(res.family == "gnn")].copy()
    gnn["system"] = np.where(gnn.graph == "cs2", "MOFGalaxyNet-regression", "MOFSemNet")
    gnn.to_csv(os.path.join(mg, "split_comparison_per_seed.csv"), index=False, float_format="%.6f")
    on = ["split", "seed", "mode", "model", "k"]
    pair = gnn[gnn.system == "MOFSemNet"].merge(gnn[gnn.system != "MOFSemNet"], on=on, suffixes=("", "_baseline"))
    for m in ("r2", "mae", "rmse"):
        pair[f"{m}_minus_baseline"] = pair[m] - pair[f"{m}_baseline"]
    cols = [f"{m}_minus_baseline" for m in ("r2", "mae", "rmse")]
    p = pair.groupby(["split", "mode", "model", "k", "graph"])[cols].agg(["mean", "std"])
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    p.reset_index().to_csv(os.path.join(mg, "split_comparison_paired.csv"), index=False, float_format="%.4f")


def package(out):
    """Writes manifest.json (file -> destination, SHA-256) and zips the run folder."""
    files = []
    for folder, _, names in os.walk(out):
        for name in sorted(names):
            rel = os.path.relpath(os.path.join(folder, name), out).replace(os.sep, "/")
            for prefix, dest in DESTINATIONS.items():
                if rel.startswith(prefix):
                    files.append({"path": rel, "dest": dest + rel[len(prefix):], "sha256": data.file_sha256(os.path.join(out, rel))})
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump({"files": files}, fh, indent=1)
    path = os.path.abspath(out).rstrip("/") + ".zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(os.path.join(out, f["path"]), f["path"])
        z.write(os.path.join(out, "manifest.json"), "manifest.json")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/raw/MOFCSD.csv")
    ap.add_argument("--emb-dir", default="data/embeddings")
    ap.add_argument("--out", default="outputs/server_checks_run")
    ap.add_argument("--smoke", action="store_true", help="one seed, tiny models: only checks that everything runs")
    ap.add_argument("--save-all-forests", action="store_true", help="keep forest weights for every seed (several GB)")
    args = ap.parse_args(argv)
    if args.smoke:
        for name, value in config.SMOKE.items():
            setattr(config, name, value)
    out = args.out
    for sub in ("column_check", "unseen_linkers", "mofgalaxynet", "weights", "logs", "work/predictions"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    log = open(os.path.join(out, "logs/run.log"), "a")
    stdout = sys.stdout
    sys.stdout = Tee(stdout, log)
    try:
        t0 = time.time()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        env = environment()
        sha = data.file_sha256(args.data)
        settings = {k: getattr(config, k) for k in dir(config) if k.isupper() and k != "SMOKE"}
        with open(os.path.join(out, "logs/environment.json"), "w") as fh:
            json.dump(env, fh, indent=1)
        with open(os.path.join(out, "unseen_linkers/run_config.json"), "w") as fh:
            json.dump({"settings": settings, "data_sha256": sha, "smoke": args.smoke, "environment": env}, fh, indent=1)
        print(f"start {datetime.now(timezone.utc).isoformat()} | {env['device']} | data {sha[:16]}")

        check_columns(args.data, os.path.join(out, "column_check"))
        df = data.load_data(args.data)
        y = df["pld_value"].values.astype(np.float32)
        fp = data.morgan_matrix(df["linker_smiles"])
        features = data.build_features(df, fp)
        keys = data.linker_keys(df)
        categories = df["pld_category"].values
        emb = {g.split("_", 1)[1] for _, g, _ in config.GRAPHS}
        emb = {lm: data.get_embeddings(df, lm, args.emb_dir, device) for lm in sorted(emb)}
        edges = {}
        for _, graph, k in config.GRAPHS:
            for g in (graph, "cs2"):
                edges[(g, k)] = graphs.knn_graph(graphs.similarity_fn(g, fp, df["metal"].values, emb), len(df), k)
                print(f"graph {g} k={k}: {edges[(g, k)][0].shape[1] // 2} edges")
        no_edges = (np.zeros((2, 0), np.int64), np.zeros(0, np.float32))

        results_csv = os.path.join(out, "unseen_linkers/results_per_seed.csv")
        rows = pd.read_csv(results_csv).to_dict("records") if os.path.exists(results_csv) else []
        done = {tuple(r[c] for c in KEY) for r in rows}
        assign = pd.DataFrame({"refcode": df["refcode"], "linker_id": keys})
        counts = []
        for split_type in config.SPLIT_TYPES:
            for seed in config.SEEDS:
                part = splits.make_split(keys if split_type == "linker" else np.arange(len(df)), seed)
                assign[f"{split_type}_seed{seed}"] = part
                idx = {p: np.where(part == p)[0] for p in splits.PARTITIONS}
                seen = set(keys.iloc[idx["train"]])
                for p, i in idx.items():
                    counts.append({"split": split_type, "seed": seed, "partition": p, "mofs": len(i),
                                   "unique_linkers": keys.iloc[i].nunique(),
                                   "linkers_also_in_train": 0 if p == "train" else len(set(keys.iloc[i]) & seen)})
                if split_type == "linker":
                    sets = [set(keys.iloc[i]) for i in idx.values()]
                    assert sum(map(len, sets)) == len(set().union(*sets)), "linker overlap between partitions"
                train, val, cal, test = (idx[p] for p in splits.PARTITIONS)

                for mode in config.MODES:
                    X = features[mode]
                    scaled = data.scale_pore(X, mode, train)

                    def record(family, model, graph, k, pred):
                        row = {"split": split_type, "seed": seed, "mode": mode, "family": family, "model": model, "graph": graph,
                               "k": k, **models.metrics(y[test], pred[test]),
                               **intervals.evaluate(y, pred, categories, cal, test), "data_sha256": sha[:16],
                               "script": "src/experiments/run.py", "configuration": "run_config.json", "device": env["device"],
                               "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                        keep = np.concatenate([cal, test])
                        pd.DataFrame({"refcode": df["refcode"].values[keep], "partition": part[keep], "true_pld": y[keep],
                                      "predicted_pld": pred[keep].round(4)}).to_csv(
                            os.path.join(out, f"work/predictions/{split_type}_s{seed}_{mode}_{model}_{graph}.csv.gz"), index=False)
                        rows.append(row)
                        pd.DataFrame(rows).to_csv(results_csv, index=False, float_format="%.6f")
                        print(f"{split_type} s{seed} {mode:14s} {model:13s} {graph:16s} r2={row['r2']:.3f} mae={row['mae']:.3f} "
                              f"cov={row['coverage_90']:.3f} width={row['width_90_A']:.2f} ({time.time() - t0:.0f}s)")

                    weight = lambda model, graph: os.path.join(out, f"weights/{split_type}_s{seed}_{mode}_{model}_{graph}")
                    for name in config.TREES:
                        if (split_type, seed, mode, name, "-") in done:
                            continue
                        m = models.make_tree(name, seed).fit(X[train], y[train])
                        if seed == config.SEEDS[0] or args.save_all_forests:
                            joblib.dump(m, weight(name, "tree") + ".joblib", compress=3)
                        record("tree", name, "-", 0, m.predict(X))
                    for kind, graph, k in config.GRAPHS:
                        for g in (graph, "cs2", "none"):
                            if (split_type, seed, mode, kind, g) in done:
                                continue
                            ei, ew = no_edges if g == "none" else edges[(g, k)]
                            net, info, pred = models.train_gnn(kind, scaled, y, ei, ew, train, val, seed, device)
                            torch.save({"state_dict": net.state_dict(), "model": kind, "graph": g, "k": 0 if g == "none" else k,
                                        "d_in": scaled.shape[1], **info}, weight(kind, g) + ".pt")
                            record("no_edge" if g == "none" else "gnn", kind, g, 0 if g == "none" else k, pred)

        assign.to_csv(os.path.join(out, "unseen_linkers/split_assignments.csv"), index=False)
        pd.DataFrame(counts).to_csv(os.path.join(out, "unseen_linkers/split_counts.csv"), index=False)
        summarise(pd.DataFrame(rows), out)
        print(f"done in {time.time() - t0:.0f}s")
    finally:
        sys.stdout = stdout
        log.close()
    print("zip:", package(out))


if __name__ == "__main__":
    main()
