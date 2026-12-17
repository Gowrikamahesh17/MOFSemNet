# Dataset column check and unseen-linker evaluation

Reproduce from the repository root:

```
PYTHONPATH=. python scripts/check_dataset_columns.py
PYTHONPATH=. python scripts/evaluate_unseen_linkers.py    # under an hour on a laptop CPU
python scripts/import_server_results.py outputs/server_checks_run.zip --overwrite
```

## 1. Pore columns (14,296 MOFs)

| Pair | Pearson | Spearman | Exactly equal | Within 0.1 Å | First below second | Median absolute difference (Å) |
|---|---|---|---|---|---|---|
| Pore Limiting Diameter / Largest Free Sphere | 0.872 | 0.910 | 0.00% | 0.5% | 99.99% | 1.220 |
| Pore Limiting Diameter / Largest Cavity Diameter | 0.867 | 0.907 | 0.00% | 0.5% | 100.00% | 1.304 |
| Largest Free Sphere / Largest Cavity Diameter | 0.995 | 0.995 | 37.15% | 84.7% | 62.85% | 0.005 |

Scatter plots: [column_scatter.png](../1_column_check/column_scatter.png). Value ranges: `column_summary.csv`, in the same folder.

- The target (Pore Limiting Diameter) is not among the model inputs, and neither input column is a copy of it.
- `Largest Free Sphere` is very close to `Largest Cavity Diameter`.

Available definitions:

- `data/raw/MOFCSD.csv` is identical to the file in the Black Hole reference code. That code and its README name the columns but do not define them.
- Jalali et al., J. Cheminformatics 15:94 (2023), defines PLD as "the diameter of the largest free sphere that a guest molecule can diffuse through the MOF", and computes it with Zeo++.
- That paper's PLD for SABVUN01 (6.32762 Å) and VELVOY (3.40894 Å) equals our `Pore Limiting Diameter` column. RUBTAK02 differs slightly (paper 3.894, data 3.876).
- The Zeo++ examples page lists three diameters (largest included sphere, largest free sphere, largest included sphere along the free sphere path) without mapping them to PLD.

Open question for review: what the column named `Largest Free Sphere` physically is.

## 2. Splits

Linker identity: RDKit canonical SMILES without stereochemistry, taken from the SMILES the model receives
(as before, `F[Si](F)(F)(F)(F)F` is replaced by benzene). 3,101 distinct linkers. SMILES that RDKit cannot parse are kept as written.

| Split | Partition | MOFs | Unique linkers (range over 5 seeds) | Linkers also in train |
|---|---|---|---|---|
| linker | train | 8578 | 1725–2081 | — |
| linker | validation | 1430 | 200–377 | 0–0 |
| linker | calibration | 2144 | 412–541 | 0–0 |
| linker | test | 2144 | 343–521 | 0–0 |
| random | train | 8578 | 2288–2348 | — |
| random | validation | 1430 | 725–757 | 502–529 |
| random | calibration | 2144 | 930–977 | 618–653 |
| random | test | 2144 | 961–1006 | 633–697 |

Assignments for every MOF and seed: `split_assignments.csv`. The random split uses the same sizes, as a reference.

## 3. Results (mean ± standard deviation over 5 seeds)

Settings are the ones chosen earlier on the original random split; nothing was tuned here. Each seed changes both the split
and the model initialisation. Input and target scaling use train only. Graphs link all MOFs by linker similarity, so test
inputs (not test PLD values) are visible to the graph models.

### Unseen linkers, with the two pore columns
| Model | Input graph | MAE (Å) | RMSE (Å) | R² | 90% coverage | Width (Å) |
|---|---|---|---|---|---|---|
| Extra Trees | tree | 0.732 ± 0.097 | 1.222 ± 0.176 | 0.810 ± 0.014 | 0.904 ± 0.030 | 3.44 |
| Random Forest | tree | 0.729 ± 0.096 | 1.192 ± 0.169 | 0.818 ± 0.022 | 0.900 ± 0.018 | 3.36 |
| GraphSAGE | no edges (pair of hybrid graph) | 0.758 ± 0.080 | 1.195 ± 0.129 | 0.816 ± 0.026 | 0.910 ± 0.035 | 3.69 |
| Residual GCN | no edges (pair of MolT5 graph) | 0.757 ± 0.080 | 1.195 ± 0.129 | 0.816 ± 0.025 | 0.909 ± 0.036 | 3.68 |
| GraphSAGE | hybrid ChemBERTa graph, k=3 | 0.799 ± 0.085 | 1.232 ± 0.136 | 0.803 ± 0.031 | 0.904 ± 0.039 | 3.84 |
| Residual GCN | MolT5 graph, k=10 | 0.758 ± 0.079 | 1.195 ± 0.126 | 0.816 ± 0.024 | 0.911 ± 0.036 | 3.71 |

### Unseen linkers, without them
| Model | Input graph | MAE (Å) | RMSE (Å) | R² | 90% coverage | Width (Å) |
|---|---|---|---|---|---|---|
| Extra Trees | tree | 1.612 ± 0.171 | 2.432 ± 0.307 | 0.242 ± 0.073 | 0.886 ± 0.053 | 6.70 |
| Random Forest | tree | 1.597 ± 0.185 | 2.369 ± 0.300 | 0.280 ± 0.086 | 0.888 ± 0.052 | 6.59 |
| GraphSAGE | no edges (pair of hybrid graph) | 1.577 ± 0.159 | 2.262 ± 0.236 | 0.340 ± 0.079 | 0.900 ± 0.036 | 6.55 |
| Residual GCN | no edges (pair of MolT5 graph) | 1.586 ± 0.170 | 2.270 ± 0.225 | 0.334 ± 0.084 | 0.897 ± 0.042 | 6.43 |
| GraphSAGE | hybrid ChemBERTa graph, k=3 | 1.612 ± 0.222 | 2.303 ± 0.274 | 0.318 ± 0.077 | 0.900 ± 0.035 | 6.58 |
| Residual GCN | MolT5 graph, k=10 | 1.586 ± 0.171 | 2.269 ± 0.228 | 0.335 ± 0.082 | 0.895 ± 0.042 | 6.41 |

### Random split, with the two pore columns
| Model | Input graph | MAE (Å) | RMSE (Å) | R² | 90% coverage | Width (Å) |
|---|---|---|---|---|---|---|
| Extra Trees | tree | 0.501 ± 0.010 | 1.104 ± 0.099 | 0.858 ± 0.019 | 0.897 ± 0.012 | 2.46 |
| Random Forest | tree | 0.542 ± 0.006 | 1.089 ± 0.119 | 0.862 ± 0.025 | 0.894 ± 0.007 | 2.55 |
| GraphSAGE | no edges (pair of hybrid graph) | 0.647 ± 0.010 | 1.089 ± 0.029 | 0.861 ± 0.015 | 0.892 ± 0.013 | 2.78 |
| Residual GCN | no edges (pair of MolT5 graph) | 0.635 ± 0.015 | 1.079 ± 0.044 | 0.864 ± 0.019 | 0.895 ± 0.015 | 2.80 |
| GraphSAGE | hybrid ChemBERTa graph, k=3 | 0.675 ± 0.008 | 1.106 ± 0.044 | 0.857 ± 0.019 | 0.896 ± 0.010 | 2.94 |
| Residual GCN | MolT5 graph, k=10 | 0.656 ± 0.008 | 1.092 ± 0.027 | 0.861 ± 0.015 | 0.892 ± 0.011 | 2.84 |

### Random split, without them
| Model | Input graph | MAE (Å) | RMSE (Å) | R² | 90% coverage | Width (Å) |
|---|---|---|---|---|---|---|
| Extra Trees | tree | 1.181 ± 0.027 | 2.115 ± 0.144 | 0.480 ± 0.045 | 0.906 ± 0.009 | 5.87 |
| Random Forest | tree | 1.188 ± 0.014 | 1.999 ± 0.074 | 0.535 ± 0.028 | 0.906 ± 0.008 | 5.67 |
| GraphSAGE | no edges (pair of hybrid graph) | 1.242 ± 0.025 | 2.029 ± 0.096 | 0.521 ± 0.033 | 0.901 ± 0.009 | 5.43 |
| Residual GCN | no edges (pair of MolT5 graph) | 1.227 ± 0.032 | 2.060 ± 0.126 | 0.507 ± 0.035 | 0.899 ± 0.007 | 5.46 |
| GraphSAGE | hybrid ChemBERTa graph, k=3 | 1.257 ± 0.014 | 2.010 ± 0.111 | 0.529 ± 0.049 | 0.894 ± 0.008 | 5.40 |
| Residual GCN | MolT5 graph, k=10 | 1.235 ± 0.038 | 2.017 ± 0.100 | 0.527 ± 0.031 | 0.901 ± 0.007 | 5.48 |

The run also fits each GNN on the MOFGalaxyNet-regression graph; that comparison is in
[../3_mofgalaxynet_baseline/](../3_mofgalaxynet_baseline/README.md). `results_summary.csv` holds all models, and `run_config.json` the settings, data hash and software versions.

`predictions.csv.gz` has one row per MOF, fit and seed, for the calibration and test MOFs: `split` (linker or random), `seed`, `mode`,
`family`, `model`, `graph`, `refcode`, `partition` (calibration or test), `true_pld`, `predicted_pld`. With it, the intervals and all
metrics can be recomputed.

## 4. Prediction intervals

**Earlier saved models (still used by the demo):** split-conformal half-width from the validation residuals. That validation
set was also used for early stopping and model choice, so it was not a separate calibration set.

**This evaluation:** a calibration partition used for nothing else. The half-width is the ⌈0.9 (n+1)⌉-th smallest absolute
calibration residual, and the interval is prediction ± half-width (width in the tables is twice that, before clipping at 0).

Coverage by PLD size, unseen-linker test set (lowest to highest across the six models):

| Mode | below 2.4 Å | 2.4–4 Å | 4–8 Å | 8 Å and above |
|---|---|---|---|---|
| with pore columns | 95%–96% | 91%–94% | 86%–90% | 33%–43% |
| without | 94%–96% | 96%–97% | 82%–85% | 20%–36% |

Overall coverage is close to 90%, but large-pore MOFs are covered far less often: one fixed width does not fit all sizes.
Per-seed values: `results_per_seed.csv`.
