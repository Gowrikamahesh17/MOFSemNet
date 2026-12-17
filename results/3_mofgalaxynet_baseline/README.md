# MOFGalaxyNet-regression vs MOFSemNet

Baseline: the same GNN on the MOFGalaxyNet graph (0.9 x Tanimoto + 0.1 same metal, no language model), continuous PLD.

| Files | Splits | From |
|---|---|---|
| `headline.csv`, `summary.csv`, `paired.csv`, `per_seed.csv` | random 15% test set and hub test set | `scripts/build_mofgalaxynet_comparison.py` |
| `split_comparison_per_seed.csv`, `split_comparison_paired.csv` | unseen-linker and random splits of [../2_unseen_linkers/](../2_unseen_linkers/README.md) | `scripts/evaluate_unseen_linkers.py` |

The two sets use different splits and training sizes, so their scores are not comparable with each other.

## Unseen-linker and random splits (5 seeds)

| Split | Pore columns | GNN | MOFSemNet graph | R² MOFSemNet | R² MOFGalaxyNet-regression | Difference (mean ± std) |
|---|---|---|---|---|---|---|
| linker | without | GraphSAGE, k=3 | hybrid ChemBERTa graph | 0.318 | 0.318 | +0.000 ± 0.056 |
| linker | without | Residual GCN, k=10 | MolT5 graph | 0.335 | 0.329 | +0.006 ± 0.008 |
| linker | with | GraphSAGE, k=3 | hybrid ChemBERTa graph | 0.803 | 0.808 | -0.005 ± 0.012 |
| linker | with | Residual GCN, k=10 | MolT5 graph | 0.816 | 0.815 | +0.000 ± 0.006 |
| random | without | GraphSAGE, k=3 | hybrid ChemBERTa graph | 0.529 | 0.509 | +0.020 ± 0.025 |
| random | without | Residual GCN, k=10 | MolT5 graph | 0.527 | 0.516 | +0.011 ± 0.010 |
| random | with | GraphSAGE, k=3 | hybrid ChemBERTa graph | 0.857 | 0.858 | -0.001 ± 0.003 |
| random | with | Residual GCN, k=10 | MolT5 graph | 0.861 | 0.861 | -0.001 ± 0.004 |

On unseen linkers the semantic graphs give no gain over the MOFGalaxyNet graph: every difference is smaller than its spread
over seeds.
