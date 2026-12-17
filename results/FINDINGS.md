# Detailed findings of the earlier experiments

Moved here from the main README so that it stays short. Numbers are unchanged. Newer checks (column check, unseen linkers, MOFGalaxyNet baseline on unseen linkers) are in [2_unseen_linkers](2_unseen_linkers/README.md) and [3_mofgalaxynet_baseline](3_mofgalaxynet_baseline/README.md).

All numbers are test-set R² (mean of seeds 0-4) on the 14,296-MOF dataset unless stated otherwise (the Step 6
explainer shares are on the 2,144-MOF random test set: the tree and no-edge SHAP numbers use the seed-0 split, the GNN-with-graph explainers
use seeds 0-2 and 30 test MOFs). "Net" SHAP share means each input group's net contribution per MOF; the summed-column share
adds each column's mean |SHAP| separately and inflates the 1,024-column fingerprint group. Per-run CSVs sit in
`outputs/results/` (tracked copies and a manifest in this `results/` folder); the dated entries in `reports/logs/` explain each run.

| Finding | Evidence |
|---|---|
| The baseline Random Forest on fingerprints is the strongest simple model | R² 0.883 (random test set), 0.888 (hub test set), in line with the earlier research (see below) |
| Tuning the Random Forest does improve it (validation-only search, data unchanged) | `max_features=0.3` (each split looks at 30% of the columns), chosen on the validation split, 300 trees: R² 0.8947 (random test set) vs 0.8825 default (+0.012, better in 5 of 5 seeds) and 0.8998 (hub test set, 664 MOFs) vs 0.8906 (+0.009, 5 of 5); also trained on training + validation: 0.8982 / 0.9029. ExtraTrees with default settings: 0.8935 / 0.9016. Script `scripts/tune_random_forest.py` |
| Tuned GNNs: still no graph beats the same GNN with no edges (`scripts/tune_gnns.py`) | settings chosen on the validation split only, tested with the old defaults alongside, seeds 0-4, R² random / hub: no edges — GCN 0.8779 / 0.8692, GraphSAGE 0.8796 / 0.8741, residual GCN 0.8816 / 0.8725; baseline graph k=3 — GCN 0.6381 / 0.4100, GraphSAGE 0.8760 / 0.8609, residual GCN 0.8790 / 0.8680, APPNP 0.7392 / 0.6078, GAT 0.6100 / 0.5846, SGC 0.6185 / 0.4323, GIN 0.5629 / 0.0929; baseline graph + Black Hole 30% — GCN 0.7166 / 0.6920, GraphSAGE 0.8637 / 0.8485, residual GCN 0.8779 / 0.8658. Tuning adds +0.002 to +0.022 (no-edge GNN 0.874 -> 0.882). The earlier exception (residual GCN + Black Hole on the hub set) disappears once the no-edge model is tuned too. Gap to the best tree model (ExtraTrees 0.8998 / 0.9044) is 0.018 / 0.030 |
| ExtraTrees (tuned) is the best single model so far; boosted trees, a Tanimoto-kernel regressor and Ridge are not better (`scripts/run_model_zoo.py`) | settings chosen on the validation split only, seeds 0-4, original data and target. R² random / hub (664 MOFs): ExtraTrees 0.8998 / 0.9044, tuned Random Forest 0.8950 / 0.8993, XGBoost 0.8972 / 0.8499, CatBoost 0.8954 / 0.8514, LightGBM 0.8924 / 0.8760, HistGradientBoosting 0.8843 / 0.8630, Tanimoto-kernel 0.7582 / 0.8317, Ridge 0.8071 / 0.7890. ExtraTrees beats the tuned forest by +0.005 in 5 of 5 seeds on both test sets. Averaging the 3 best on validation: 0.9042 / 0.9003 (a gain only on the random set). ExtraTrees MAE / RMSE 0.458 / 0.946 |
| Gradient boosting is not a consistent improvement | XGBoost 0.893 vs Random Forest 0.883 on the random test set (+0.010, above seed spread), 0.877 vs 0.888 on the hub set; LightGBM never clearly better; best single scores 0.897 (LightGBM, random) and 0.905 (Random Forest with RDKit descriptors, hub) |
| GNN training was under-trained, and is fixed | the old runs always used all 200 epochs (target scale); z-scoring the target and continuous inputs lifts the no-edge GNN from 0.84 to 0.874 (random test set) and removes the log-target collapse (0.863). Longer training or a smaller learning rate added nothing |
| A GNN with **no edges** is as good as any GNN with a graph | with the fix: no edges 0.874; full baseline graph 0.64-0.66 (GCN / GraphSAGE), fingerprint graph 0.59-0.60; residual GCN with a graph equals its no-edge version (0.873 vs 0.875). One exception: residual GCN + Black Hole 30% on the hub test set, +0.009 (bias caveat); on the random set -0.008 |
| Fewer neighbours are better | baseline graph, GCN: k=3 0.622, k=5 0.575, k=10 0.527 |
| Without the pore columns (LCD, LFS) R² falls to about 0.6, and the graph still adds nothing | best tree 0.613 (random) / 0.651 (hub); best graph GNN 0.594 / 0.588; every graph vs no-edge comparison is zero or negative |
| New descriptors help only a little | RDKit linker descriptors add +0.01 to +0.03 R² to tree models without LCD/LFS and nothing with them; metal descriptors, count fingerprints, MACCS and all RDKit descriptors add nothing reliable |
| Linker-level de-duplicated, descriptor-space graphs and graph-smoothed features do not help | all graph variants stay below the no-edge GNN |
| Ensembles give at most a small gain | Random Forest + XGBoost + no-edge GNN: 0.906 on the hub set (+0.011 over XGBoost), 0.621 vs 0.609 without LCD/LFS (random), but 0.894 vs 0.897 on the random set with LCD/LFS |
| Neither ChemBERTa nor MolT5 adds a reliable benefit over fingerprints | Random Forest: fingerprint 0.883 / 0.888, + ChemBERTa 0.876 / 0.897, + MolT5 0.882 / 0.895 (random / hub test set); the sign flips between test sets |
| Black Hole vs random pruning depends on the test set | random test set: +0.009 R² (no clear difference); hub test set: +0.060, better in 81% of comparisons (the hub set uses the same gravity ranking, so this may be biased in Black Hole's favour) |
| The training fix lifts the graph GNNs | GraphSAGE, baseline graph, Black Hole 30%, hub test set: 0.751 (old training) -> 0.794 (training fix), 5 seeds; best graph GNN 0.883 |
| MOFGalaxyNet (regression) vs MOFSemNet | same splits and seeds: the semantic layer gives no consistent gain (GCN worse in 59 of 60 random-set comparisons, mean ΔR² -0.05; GraphSAGE +0.05); tables in `3_mofgalaxynet_baseline/` |
| The model is mostly a pore-geometry model (Step 6) | two pore-geometry columns carry 88% of the Random Forest's SHAP reliance as the group's net contribution per MOF (74% as a sum of per-column importances); XGBoost 81%, no-edge GCN 79%; the two columns alone give R² 0.72, linker fingerprint + metal alone 0.60 |
| Individual fingerprint bits are weak (Step 6) | mapped to fragments: the largest bit carries 1.1% of the reliance; an aromatic carbon bearing O raises PLD about 0.3 Å, an imidazole-type ring lowers it about 0.5 Å (gallery on the Step 6 page) |
| A plain GCN with a graph answers from its neighbours (Step 6) | SHAP puts 81-84% of the GCN's attribution on neighbours (baseline, ChemBERTa and MolT5 semantic graphs); Black Hole 30% pruning lowers it to 56% and lifts the GCN from 0.62 to 0.72; GraphSAGE (31-47%) and residual GCN (16-23%) lean on neighbours less and score 0.86-0.88. Expected-gradients SHAP agrees with exact group Shapley (correlation 0.92-0.99) |
| The embedding dimensions have no clean meaning (Step 6) | SHAP: the embedding group is 34% as a sum of columns, 13-14% as a net contribution; the top 15 of 768 dimensions carry about 15%; single dimensions track ring counts / polarity (|Spearman| up to 0.72) but 12 RDKit descriptors explain none of the embedding's net contribution (CV R² about 0), which follows the true PLD (Spearman 0.25 / 0.32) |
| LIME is unreliable here (Step 6) | local R² about 0.2-0.3; top-5 features overlap SHAP's by only 11-19%; it names the pore column as top feature in 27-56% of explanations vs SHAP's 82-94%. Rely on SHAP |
| Embeddings carry real chemistry but no usable gain (Step 6) | semantic graph from real ChemBERTa 0.55 vs 0.35-0.39 from shuffled / random vectors; real embeddings in Random Forest 0.874 (ChemBERTa) / 0.884 (MolT5) vs 0.883 without |
| Calibrated confidence works (Step 6) | adaptive conformal 90% intervals cover 90.8% of random-test MOFs and 89.9% of the hub test set; width tracks the error (rank correlation 0.72) |
| MolT5 behaves like ChemBERTa in Step 6 | SHAP shares, ablation (real 0.554 vs random 0.376 / shuffled 0.346, GCN) and Random Forest input (0.884 vs 0.883) match |

Note on the older GNN numbers: the Step 5 and first server runs (no-edge GNN 0.84, graphs 0.46-0.65) used the old GNN
training. The conclusions did not change after the fix (see above), but the gap between the best graph GNN and the best
tree model shrank from about 0.05 to 0.023.

Two test sets are used and their numbers are not interchangeable: Step 5 uses 2,144 random MOFs
(`split_random_state=42`); the hub test set (`cs2_hubs` runs) uses 664 (repo code) to 680 (server notebook) high-gravity MOFs
(hub nodes per Louvain community), which are harder for graph models. The **baseline graph** (`cs2` in code) is the graph of
the earlier research: 0.9 x Tanimoto fingerprint similarity + 0.1 x same metal.

**Baseline Random Forest and the earlier research.** The earlier research reported R² 0.893 (1 seed) on the hub test set; the baseline here gives 0.888. Checked on 2026-11-22 with `scripts/check_case_study_rf_gap.py`
(Random Forest, 100 trees, seeds 0-4, fingerprint features; output `outputs/results/case_study_rf_gap_per_seed.csv`):

| Setup | Hub test MOFs | Forest trained on | R² | MAE | RMSE |
|---|---|---|---|---|---|
| Earlier research (1 seed) | 664 | not recorded | 0.893 | 0.525 | 1.001 |
| Server notebook (this thesis) | 680 | training split only | 0.8876 | 0.549 | 1.072 |
| Repo code, same hub selection as the earlier research | 664 | training split only | 0.8906 | 0.540 | 1.012 |
| Repo code, same hub selection | 664 | training + validation MOFs | 0.8945 | 0.5245 | 0.994 |

Three small effects add up: the hub set (the repo code selects 664 MOFs, the server notebook 680; the cause is not yet resolved,
about +0.003), the validation MOFs (all thesis experiments hold 15% of the non-test MOFs out for the GNNs' early stopping, which a
Random Forest does not need; adding them back is about +0.004), and seed noise (std 0.002-0.004; the earlier research used one seed). With
the first two the forest reproduces the earlier value (MAE 0.5245 vs 0.525), so the earlier research most likely trained on all non-test MOFs.
The thesis keeps the same training set for every model for a fair comparison; no conclusion changes, and the gap between the forest
and the GNNs would be slightly larger, not smaller.

**Decision tree:** the web console serves a clickable picture of every choice tried (graph type, k, pruning method and
retention, model, ChemBERTa / MolT5 as input or not, boosted trees and richer features, ensembles, the pore-column ablation, the GNN training fix and log target, all Step 6 checks including the GNN explainers), the R² each gave, and what has not been tried yet, at
`/decision_tree.html` (`#step6` opens the Step 6 branch). The page is `frontend/public/decision_tree.html`; its numbers are
`frontend/public/decision_tree_data.json`. After new results, run `python scripts/build_decision_tree.py [aggregated_results.csv]` (it also reads the `server_extra_*` runs and the `step6*` CSVs in `outputs/results/`)
and `npm run build` in `frontend/`. It must be opened through the console, not by double-clicking the file.

## Accuracy when a test MOF is predicted as a new MOF

Tree models and no-edge GNNs give exactly the same prediction for a known MOF as in the saved results. A GNN with a graph can differ,
because a new node gets exactly k neighbours (ties between MOFs with the same linker are broken arbitrarily). This was measured by
predicting 400 test MOFs again as if they were new (k = 3; fingerprint, ChemBERTa and MolT5 semantic graphs; no pruning and Black Hole 30%;
`results/4_demo_models/new_mof_accuracy.csv`):

| GNN | Change in test R² as a new MOF, with pore geometry | Linker + metal only |
|---|---|---|
| Residual GCN | -0.001 (range -0.005 to +0.001) | -0.001 (-0.013 to +0.019) |
| GraphSAGE | -0.012 (-0.026 to 0.000) | -0.015 (-0.043 to +0.066) |
| GCN | +0.067 (-0.012 to +0.130) | +0.028 (-0.028 to +0.074) |

The residual GCN is unaffected, GraphSAGE loses about 0.01-0.015 R², and the plain GCN (the weakest graph model) changes erratically.
The 400-MOF sample scores lower than the full test set, so only the difference is meaningful. Not yet measured: other k values and
linkers that appear in no training MOF.
