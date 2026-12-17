"""Compare the three pore columns: near-identical values, correlations, scatter plots."""
import itertools
import os

import matplotlib
import numpy as np
import pandas as pd

COLS = ["Pore Limiting Diameter", "Largest Free Sphere", "Largest Cavity Diameter"]


def check_columns(data_path, out):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(data_path)
    df[COLS].describe().T.to_csv(os.path.join(out, "column_summary.csv"), float_format="%.4f")
    rows = []
    for a, b in itertools.combinations(COLS, 2):
        d = df[a] - df[b]
        row = {"column_a": a, "column_b": b, "pearson": df[a].corr(df[b]), "spearman": df[a].corr(df[b], method="spearman"),
               "pct_exactly_equal": 100 * (d == 0).mean()}
        row.update({f"pct_within_{t}_A": 100 * (d.abs() <= t + 1e-9).mean() for t in (0.01, 0.1, 0.5)})
        row.update({"pct_a_below_b": 100 * (d < 0).mean(), "pct_a_above_b": 100 * (d > 0).mean(),
                    "median_abs_diff_A": d.abs().median(), "max_abs_diff_A": d.abs().max()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "column_pairs.csv"), index=False, float_format="%.4f")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (a, b) in zip(axes, itertools.combinations(COLS, 2)):
        ax.scatter(df[a], df[b], s=3, alpha=0.25)
        top = float(np.nanmax(df[[a, b]].values))
        ax.plot([0, top], [0, top], color="black", lw=0.8)
        ax.set_xlabel(f"{a} (Å)")
        ax.set_ylabel(f"{b} (Å)")
        ax.set_title(f"Pearson r = {df[a].corr(df[b]):.3f}")
    fig.suptitle(f"Pore columns, {len(df):,} MOFs (black line: equal values)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "column_scatter.png"), dpi=150)
    plt.close(fig)
