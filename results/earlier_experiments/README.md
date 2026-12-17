# Earlier experiments

Sweeps, tuning and explainability runs from before the supervisor's checks. CSVs are copies of `outputs/results/` (see [../MANIFEST.csv](../MANIFEST.csv) for the script, configuration, data hash, seeds and commit of every file).

## Which run produced what

| Run | Script / notebook | Output |
|---|---|---|
| Step 5 sweep (RF/MLP vs GCN/GraphSAGE x graph x pruning) | `scripts/run_step5_comparison.py` | `outputs/results/step5_comparison_chemberta.csv` |
| Step 5b diagnostics | `scripts/run_step5b_ablations.py` | `outputs/results/step5b_ablations_chemberta*.csv` |
| Server run, random test set (990 runs) | server notebook, profile `standard` | `outputs/results/server_standard_2026-11-19/` |
| Server run, hub test set (990 runs) | same notebook, `CFG["test_sets"] = ["cs2_hubs"]` | `outputs/results/server_cs2hubs_2026-11-19/` |
| Server run, MolT5 on both test sets (1,020 runs) | same notebook, `CFG["language_models"] = ["molt5"]` | `outputs/results/server_molt5_2026-11-20/` |
| Step 6: SHAP, column groups, embedding ablation, conformal intervals, fragment mapping of fingerprint bits (ChemBERTa, MolT5; `--test-set hubs` for the hub test set) | `scripts/run_step6_explainability.py` | `outputs/results/step6_*.csv` (`*_chemberta*`, `*_molt5*`, `*_hubs*`), `outputs/figures/step6_*.png`, `frontend/public/step6/` |
| Step 6b: SHAP for XGBoost and the no-edge GCN, GNNExplainer, LIME (Random Forest, XGBoost) | `scripts/run_step6b_explainers.py` | `outputs/results/step6b_*.csv` |
| Step 6c: SHAP + LIME for GNNs with a graph (GCN, GraphSAGE, residual GCN; baseline, Black Hole pruned baseline graph, ChemBERTa and MolT5 semantic graphs; seeds 0-2), exact group-Shapley check | `scripts/run_step6c_gnn_explainers.py` | `outputs/results/step6c_*.csv` |
| Extra experiments, first run (XGBoost/LightGBM, log target, no LCD/LFS, descriptors, new graphs, stacking; 1,700 runs) | `MOFSemNet_server_extra_v2.ipynb` (earlier version), profile `extra` | `outputs/results/server_extra_2026-11-20/` |
| GNN training fix + richer tree features + ensembles (820 runs) | `MOFSemNet_server_extra_v2.ipynb`, profile `extra_final` | `outputs/results/server_extra_final_2026-11-20/` |
| Step 6d: SHAP on the 768 embedding dimensions and their link to RDKit descriptors (ChemBERTa, MolT5) | `scripts/run_step6d_embedding_shap.py` | `outputs/results/step6d_*.csv` |
| Tuned GNNs (GCN, GraphSAGE, residual GCN, GAT, GIN, APPNP, SGC; no edges, baseline graph, baseline graph + Black Hole 30%) | `scripts/tune_gnns.py` | `outputs/results/gnn_tuning_*.csv` |
| Tuned tree models, Tanimoto kernel, Ridge, ensembles | `scripts/run_model_zoo.py` | `outputs/results/model_zoo_*.csv` |
| Random Forest tuning | `scripts/tune_random_forest.py` | `outputs/results/rf_tuning_*.csv` |
| MOFGalaxyNet-regression vs MOFSemNet comparison | `scripts/build_mofgalaxynet_comparison.py` | `results/3_mofgalaxynet_baseline/` |
| Saved demo models (286: trees, no-edge GNNs, GNNs on 5 graphs x k x pruning, both input modes) | `notebooks/MOFSemNet_server_save_models.ipynb` | `outputs/models/mofsemnet_models/` (git-ignored) |
| Per-MOF predictions of all saved models | `scripts/export_model_predictions.py` | `outputs/results/predictions_all_models.csv.gz`, `results/4_demo_models/` |
| Accuracy when a test MOF is predicted as a new MOF | `scripts/evaluate_new_mof_predictions.py` | `results/4_demo_models/new_mof_accuracy.csv` |
| Pore-column check | `scripts/check_dataset_columns.py` | `results/1_column_check/` |
| Unseen-linker split, separately calibrated intervals (5 seeds) | `scripts/evaluate_unseen_linkers.py` | `results/2_unseen_linkers/` |

`results/` is the tracked copy of all result CSVs with `MANIFEST.csv`; regenerate it with `scripts/export_traceable_results.py` (see `results/README.md`).

Every result row carries its seed, test set, data fingerprint (`MOFCSD.csv` SHA-256 starts
`e23a42e742099b4c`) and either the script name or the run configuration (`run_metadata.json`).

## The server notebooks

`MOFSemNet_server_experiments.ipynb` is a single self-contained notebook (no imports from `src/`) for a
GPU server. Upload it next to `MOFCSD.csv` (and optionally `chemberta_embeddings.npz`); it writes
`mofsemnet_results/` with `per_run_results.csv` (one row per run, resumable), `aggregated_results.csv`,
`graph_vs_no_graph.csv`, an Excel workbook, `run_metadata.json` and a zip. Choose the scale with
`PROFILE` ("smoke" / "quick" / "standard" / "full") and adjust `CFG` in the Configuration cell, for example
`CFG["test_sets"] = ["cs2_hubs"]` for the hub test set. Finished runs are skipped when it is run again.
The `standard` profile took 6 h on the first run and about 1 h 25 min after k-center selections were cached
(training itself is about 17 min). Re-running with the same seeds reproduces results to within 0.008 R² per run.

`MOFSemNet_server_extra_v2.ipynb` extends the same notebook with the extra experiments (profiles `extra_smoke`, `extra`,
`extra_gnnfix`, `extra_rich`, `extra_final`; all new switches are off in the older profiles, so old run ids and numbers are
unchanged). The GNN training fix is opt-in as `gnn_train_setup="v2"` (standardised target and continuous inputs). `extra_final` runs
the GNN re-run, the richer tree features and the ensembles in one go (about 820 runs, 2-2.5 h on a GPU).

To regenerate the results: use the notebook with the profile and `CFG` overrides recorded in each
`run_metadata.json`, or run the scripts above from the repo root with `PYTHONPATH=.`.
