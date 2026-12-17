# MOFSemNet

**Language-Model-Enriched Graph Learning with Black Hole Sparsification for Metal-Organic Framework Property Prediction**

Master's thesis project by Gowrika Mahesh (SRH University Heidelberg), supervised by Prof. Dr. Mehrdad Jalali.
Licence: Apache-2.0.

The project predicts the **Pore Limiting Diameter (PLD, Å)** of 14,296 metal-organic frameworks (MOFs) as a continuous value
from the linker (SMILES) and the metal, with and without two pore-geometry columns. It asks two questions:

1. Does a similarity graph built from **language-model embeddings** of the linkers (ChemBERTa, MolT5) give a graph neural
   network (GNN) an advantage over non-graph baselines and over the same GNN with no edges?
2. Does **Black Hole sparsification** (gravity-based graph pruning) keep accuracy on these graphs?

The baseline is MOFGalaxyNet turned into a regression model (fingerprint-similarity graph, no language model).

## Contents

1. [Main findings](#1-main-findings)
2. [Where to find what](#2-where-to-find-what)
3. [Data](#3-data)
4. [Methods](#4-methods)
5. [Results](#5-results)
6. [Limitations](#6-limitations)
7. [Reproducing the results](#7-reproducing-the-results)
8. [Repository layout](#8-repository-layout)
9. [Web app](#9-web-app)
10. [Development](#10-development)

## 1. Main findings

All numbers are test-set R² (mean over seeds) unless stated otherwise.

- **Tree models are the strongest.** With the two pore columns, tuned Extra Trees reach R² 0.900 on the random test set;
  the best GNNs reach 0.88.
- **No GNN with a graph beats the same GNN with no edges.** This holds for the fingerprint, semantic (ChemBERTa, MolT5) and hybrid
  graphs, for k = 3, 5, 10, with and without Black Hole pruning (one exception on the hub test set, see [FINDINGS](results/FINDINGS.md)).
- **The semantic layer gives no consistent gain over the MOFGalaxyNet-regression baseline**, on the random split, the hub test set and
  unseen linkers.
- **The pore columns carry most of the signal.** Without them, R² falls from about 0.9 to about 0.6 on a random split, and to
  0.24–0.34 on unseen linkers.
- **Generalisation to unseen linkers is much weaker** than on a random split, especially without the pore columns (section 5.2).
- **90% prediction intervals** cover about 89–91% of unseen-linker test MOFs on average, but only 20–43% of the large-pore
  MOFs (PLD of 8 Å or more) (section 5.3).

## 2. Where to find what

| You need | Go to |
|---|---|
| Dataset description and checks of the pore columns | [Section 3](#3-data), [results/1_column_check/](results/1_column_check/) |
| Methods for a methods section | [Section 4](#4-methods); code in [src/experiments/](src/experiments/) and `src/` |
| Unseen-linker results with 90% intervals (tables, splits, per-seed values) | [results/2_unseen_linkers/](results/2_unseen_linkers/README.md) |
| MOFSemNet against the MOFGalaxyNet-regression baseline | [results/3_mofgalaxynet_baseline/](results/3_mofgalaxynet_baseline/README.md) |
| All earlier findings (tuning, graphs, pruning, explainability), with numbers | [results/FINDINGS.md](results/FINDINGS.md) |
| Raw per-run CSVs of every experiment, with script, configuration, data hash and seed | [results/](results/README.md) and [results/MANIFEST.csv](results/MANIFEST.csv) |
| Figures | [results/1_column_check/column_scatter.png](results/1_column_check/column_scatter.png); explainability figures in [frontend/public/step6/](frontend/public/step6/) |
| Running the checks again, or on a server | [Section 7](#7-reproducing-the-results) |
| Dated notes of what was done and decided | [reports/logs/](reports/logs/) |
| Literature notes | [papers/README.md](papers/README.md) |
| Interactive demo | [Section 9](#9-web-app) |

## 3. Data

| | |
|---|---|
| File | `data/raw/MOFCSD.csv` (SHA-256 `e23a42e742099b4c94ae55fb29f51678fa5d9f4a91923ca753143d60638451e8`) |
| Origin | Supplied with the supervisor's Black Hole repository; the MOFs come from the Cambridge Structural Database. The file carries no column documentation |
| Size | 14,296 MOFs, 53 metals, 3,193 distinct linker SMILES (3,101 after canonicalisation without stereochemistry) |
| Missing values | None |

Columns: `refcode` (index), `linker SMILES`, `metal`, `Largest Cavity Diameter`, `Pore Limiting Diameter` (**the target**),
`Largest Free Sphere`.

PLD (Å): mean 3.32, median 2.42, range 0.0–71.5. Size classes used for stratified reporting: nonporous (< 2.4 Å) 7,106 MOFs,
small (2.4–4) 2,840, medium (4–8) 3,540, large (≥ 8) 810.

Preprocessing: the invalid linker SMILES `F[Si](F)(F)(F)(F)F` (3 rows) is replaced by benzene (`c1ccccc1`), as in the earlier research. One further
SMILES (a silicon complex, 2 rows) cannot be parsed by RDKit and gets an all-zero fingerprint.

**Pore columns.** The target is not among the inputs and is not copied into them
([results/1_column_check/](results/1_column_check/)):

| Pair | Pearson | Exactly equal | Within 0.1 Å | First below second |
|---|---|---|---|---|
| PLD / Largest Free Sphere | 0.872 | 0.0% | 0.5% | 99.99% |
| PLD / Largest Cavity Diameter | 0.867 | 0.0% | 0.5% | 100% |
| Largest Free Sphere / Largest Cavity Diameter | 0.995 | 37.2% | 84.7% | 62.8% (never above) |

The ordering PLD < `Largest Free Sphere` ≤ `Largest Cavity Diameter` matches Zeo++'s Df ≤ Dif ≤ Di (largest free sphere, largest included
sphere along the free path, largest included sphere), so the middle column may be mislabelled. This is an **open question** to be
settled with the supervisor. Evidence that the `Pore Limiting Diameter` column is the Zeo++ PLD: for SABVUN01 (6.32762 Å) and VELVOY (3.40894 Å) it equals the values published in
Jalali et al., J. Cheminformatics 15:94 (2023). Both pore columns come from the geometry of a known crystal structure, so they are
not available for a MOF that has not been built; the "without pore columns" models are the realistic ones for screening.

## 4. Methods

**Inputs.** 1,024-bit Morgan fingerprint of the linker (radius 2), one-hot metal (53), and optionally the two pore columns
(1,079 inputs with them, 1,077 without). PLD is never an input. The pore columns are z-scored for the GNNs.

**Graphs.** Each MOF is a node. Edges join each MOF to its k most similar MOFs (k = 3, 5, 10). Similarity:

| Graph | Similarity |
|---|---|
| Baseline / MOFGalaxyNet (`cs2`) | 0.9 × Tanimoto on fingerprints + 0.1 × same metal |
| Fingerprint | Tanimoto on fingerprints |
| Semantic | Cosine on mean-pooled ChemBERTa (`seyonec/ChemBERTa-zinc-base-v1`) or MolT5 (`laituan245/molt5-base`) embeddings of the linker SMILES |
| Hybrid | 0.5 × semantic + 0.5 × Tanimoto |

Black Hole sparsification (retaining 30% or 50% of the nodes) scores nodes by gravity (degree and betweenness centrality and edge
weight sum), per Louvain community, stratified by PLD class.

**Models.** Trees: Extra Trees, Random Forest (300 trees, `max_features` 0.3), XGBoost, LightGBM, CatBoost. GNNs (PyTorch Geometric):
GCN, GraphSAGE and a residual GCN, each also run with **no edges**. GNNs train with Adam, at most 250 epochs, early stopping on the
validation MOFs (patience 25), standardised target. Hyperparameters were chosen on validation data in earlier tuning runs
and are not tuned again in the unseen-linker evaluation ([src/experiments/config.py](src/experiments/config.py)).

**Splits.**

| Split | Definition | Used by |
|---|---|---|
| Random test set | 15% of MOFs at random (2,144; `split_state` 42); 15% of the rest for validation | Earlier experiments, demo models |
| Hub test set | High-gravity MOFs of each Louvain community (664 in the repository code, 680 in the server notebook) | Earlier experiments; may favour Black Hole, see section 6 |
| Unseen-linker split | All MOFs with the same linker (RDKit canonical SMILES without stereochemistry) go to the same partition: train 60%, validation 10%, calibration 15%, test 15%; seeds 0–4 | Section 5.2 and 5.3 |
| Random split (reference) | The same four partitions and sizes, drawn at random | Section 5.2 |

Partition sizes of the unseen-linker split (identical for every seed; see `split_counts.csv`): train 8,578 MOFs, validation 1,430,
calibration 2,144, test 2,144; unique linkers per seed 1,725–2,081 (train), 200–377 (validation), 412–541 (calibration), 343–521 (test);
no linker appears in two partitions.

**Metrics.** MAE, RMSE (both in Å) and R² on the test MOFs, mean ± standard deviation over seeds.

**Prediction intervals.** Split-conformal: the half-width q is the ⌈0.9 (n+1)⌉-th smallest absolute residual on the calibration
MOFs, and the interval is prediction ± q. Calibration MOFs are used for nothing else (not for fitting, early stopping or model
choice). The saved demo models use the validation MOFs instead (see section 6).

## 5. Results

### 5.1 Earlier experiments (random and hub test sets)

R² of the best tuned models, mean of seeds 0–4, with the two pore columns ([full table and further experiments](results/FINDINGS.md)):

| Model | Random test set | Hub test set |
|---|---|---|
| Extra Trees | 0.8998 | 0.9044 |
| XGBoost | 0.8972 | 0.8499 |
| Random Forest (tuned) | 0.8950 | 0.8993 |
| Residual GCN, no edges | 0.8816 | 0.8725 |
| Residual GCN, MOFGalaxyNet graph (k = 3) | 0.8790 | 0.8680 |
| GCN, MOFGalaxyNet graph (k = 3) | 0.6381 | 0.4100 |

Without the pore columns the best tree reaches R² 0.613 (random) and 0.651 (hub), the best graph GNN 0.594 and 0.588.

### 5.2 Unseen linkers

Mean ± standard deviation over 5 seeds. "Random split" is the same procedure and partition sizes with MOFs assigned at random.
MAE, RMSE, coverage and width refer to the unseen-linker test set. Because calibration has its own 15%, training uses 60% of the
data here, so the random-split scores are lower than in section 5.1.

**With the two pore columns**

| Model | Graph | Random split R² | Unseen-linker R² | MAE (Å) | RMSE (Å) | 90% coverage | 90% width (Å) |
|---|---|---|---|---|---|---|---|
| Extra Trees | (no graph) | 0.858 ± 0.019 | 0.810 ± 0.014 | 0.73 ± 0.10 | 1.22 ± 0.18 | 0.904 | 3.44 |
| Random Forest | (no graph) | 0.862 ± 0.025 | 0.818 ± 0.022 | 0.73 ± 0.10 | 1.19 ± 0.17 | 0.900 | 3.36 |
| Residual GCN | no edges | 0.864 ± 0.019 | 0.816 ± 0.025 | 0.76 ± 0.08 | 1.20 ± 0.13 | 0.909 | 3.68 |
| Residual GCN | MOFGalaxyNet graph | 0.861 ± 0.015 | 0.815 ± 0.025 | 0.76 ± 0.08 | 1.20 ± 0.13 | 0.910 | 3.71 |
| Residual GCN | MolT5 semantic graph, k=10 | 0.861 ± 0.015 | 0.816 ± 0.024 | 0.76 ± 0.08 | 1.19 ± 0.13 | 0.911 | 3.71 |
| GraphSAGE | no edges | 0.861 ± 0.015 | 0.816 ± 0.026 | 0.76 ± 0.08 | 1.19 ± 0.13 | 0.910 | 3.69 |
| GraphSAGE | MOFGalaxyNet graph | 0.858 ± 0.019 | 0.808 ± 0.027 | 0.80 ± 0.09 | 1.22 ± 0.15 | 0.902 | 3.68 |
| GraphSAGE | ChemBERTa hybrid graph, k=3 | 0.857 ± 0.019 | 0.803 ± 0.031 | 0.80 ± 0.09 | 1.23 ± 0.14 | 0.904 | 3.84 |

**Without the pore columns (linker + metal only)**

| Model | Graph | Random split R² | Unseen-linker R² | MAE (Å) | RMSE (Å) | 90% coverage | 90% width (Å) |
|---|---|---|---|---|---|---|---|
| Extra Trees | (no graph) | 0.480 ± 0.045 | 0.242 ± 0.073 | 1.61 ± 0.17 | 2.43 ± 0.31 | 0.886 | 6.70 |
| Random Forest | (no graph) | 0.535 ± 0.028 | 0.280 ± 0.086 | 1.60 ± 0.18 | 2.37 ± 0.30 | 0.888 | 6.59 |
| Residual GCN | no edges | 0.507 ± 0.035 | 0.334 ± 0.084 | 1.59 ± 0.17 | 2.27 ± 0.23 | 0.897 | 6.43 |
| Residual GCN | MOFGalaxyNet graph | 0.516 ± 0.028 | 0.329 ± 0.076 | 1.60 ± 0.17 | 2.28 ± 0.23 | 0.896 | 6.44 |
| Residual GCN | MolT5 semantic graph, k=10 | 0.527 ± 0.031 | 0.335 ± 0.082 | 1.59 ± 0.17 | 2.27 ± 0.23 | 0.895 | 6.41 |
| GraphSAGE | no edges | 0.521 ± 0.033 | 0.340 ± 0.079 | 1.58 ± 0.16 | 2.26 ± 0.24 | 0.900 | 6.55 |
| GraphSAGE | MOFGalaxyNet graph | 0.509 ± 0.036 | 0.318 ± 0.087 | 1.63 ± 0.18 | 2.30 ± 0.26 | 0.907 | 6.80 |
| GraphSAGE | ChemBERTa hybrid graph, k=3 | 0.529 ± 0.049 | 0.318 ± 0.077 | 1.61 ± 0.22 | 2.30 ± 0.27 | 0.900 | 6.58 |

- With the pore columns, R² drops from about 0.86 (random split) to 0.80–0.82 (unseen linkers). Without them it drops from
  0.48–0.53 to 0.24–0.34.
- On unseen linkers, a GNN with a graph is not better than the same GNN with no edges, and semantic graphs are not better than the
  MOFGalaxyNet graph (every difference is smaller than the spread over seeds; [paired comparison](results/3_mofgalaxynet_baseline/README.md)).
- Differences between the models are mostly within one standard deviation; the choice of Extra Trees, Random Forest or a GNN is not
  settled by these runs.

### 5.3 Prediction intervals on unseen linkers

Overall coverage of the nominal 90% intervals is 0.89–0.91 for every row of the tables above. By PLD class (lowest to highest
over those rows, mean over seeds):

| Inputs | below 2.4 Å | 2.4–4 Å | 4–8 Å | 8 Å and above |
|---|---|---|---|---|
| with pore columns | 95%–96% | 91%–94% | 84%–90% | 33%–43% |
| without | 94%–96% | 96%–97% | 82%–88% | 20%–36% |

One width for all MOFs over-covers small pores and under-covers large ones.

## 6. Limitations

- **Settings were chosen on the original random split.** Hyperparameters and the choice of "strongest" models come from validation
  data of the random split and were not tuned again for unseen linkers.
- **Hub test set.** It is selected with the same gravity ranking as Black Hole pruning and may favour Black Hole.
- **Graphs are transductive.** All MOFs, including test MOFs, are nodes of the graph (their inputs, not their PLD values, are visible).
- **Pore columns.** Their labelling is an open question (section 3), and they need the crystal structure.
- **Demo intervals.** The saved models behind the web app calibrate their intervals on the validation MOFs, which were also used for early
  stopping and model choice; the separate calibration set of section 5.3 is not used there yet.
- **Near-duplicate structures.** Many refcodes share linker and metal (for example RUBTAK and RUBTAK01–09), so a random split puts near-copies
  in train and test. The unseen-linker split removes this.
- **Large pores are rare** (810 MOFs, 5.7%), and both the models and the intervals are weakest there.
- **One dataset**, no external validation. Results from a GPU server can differ slightly from a CPU run.

## 7. Reproducing the results

Every result file is listed with its script, configuration, data hash, seeds and git commit in
[results/MANIFEST.csv](results/MANIFEST.csv). Each result folder has its own README.

### Set-up

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

Use the Python in the environment and run every command from the repository root; scripts need `PYTHONPATH=.` as shown. A GPU is used
automatically if present (`src/common/runtime.py`). Embeddings are cached in `data/embeddings/` (git-ignored); if they are missing they
are computed with the language models, which needs internet access.

### The supervisor's checks (sections 3 and 5.2–5.3)

```bash
PYTHONPATH=. python scripts/check_dataset_columns.py             # results/1_column_check/
PYTHONPATH=. python scripts/evaluate_unseen_linkers.py           # about 70 minutes on a laptop CPU, 160 model fits
python scripts/import_server_results.py outputs/server_checks_run.zip --overwrite    # puts the tables in results/2_unseen_linkers/ and 3_mofgalaxynet_baseline/
python scripts/export_traceable_results.py                       # refreshes results/MANIFEST.csv
```

`--smoke` on the second command runs one seed with tiny models, to test that everything works.

### On a data server

1. `python scripts/build_server_notebook.py` (only after changing `src/experiments/`).
2. Upload `notebooks/MOFSemNet_professor_checks.ipynb` and `data/raw/MOFCSD.csv` to the server (optionally also the two `.npz` files
   from `data/embeddings/`) and **Run All**. Finished fits are skipped if it is run again.
3. Download `server_checks_run.zip` and run the import and export commands above.

The zip holds CSVs, per-MOF predictions, logs, an environment record and model weights; `manifest.json` in it names the destination and
SHA-256 of every file. The importer only writes below `results/` and `outputs/` and refuses files whose checksum does not match.

### Earlier experiments

The step scripts (`scripts/run_step1_baseline.py` … `run_step6d_embedding_shap.py`), the tuning scripts and the GPU notebooks that
produced section 5.1 are listed with their output files in [results/earlier_experiments/README.md](results/earlier_experiments/README.md).
Example: `PYTHONPATH=. python scripts/run_step5_comparison.py --model chemberta`.

### Seeds and tests

Seeds 0–4 for every reported result; each run seeds Python, NumPy and PyTorch. `pytest` runs the test suite (about 240 tests;
network-gated tests that download the language models are skipped unless `--run-network` is given).

## 8. Repository layout

```
README.md                  this file
results/                   all tracked results (start at results/README.md)
  1_column_check/            pore-column comparison
  2_unseen_linkers/          unseen-linker evaluation, 90% intervals, split assignments, predictions of every fit (one file)
  3_mofgalaxynet_baseline/   MOFSemNet vs MOFGalaxyNet-regression
  4_demo_models/             predictions of the saved demo models
  earlier_experiments/       server runs, step 5 and step 6 outputs
  FINDINGS.md                earlier findings in full
  MANIFEST.csv               script, configuration, data hash, seeds, commit of every result file
src/
  experiments/               the supervisor's checks: data, splits, graphs, models, intervals, run
  baseline/                  baseline ported from the earlier research (data, fingerprint graph, Black Hole, GCN/GraphSAGE/GAT, RF/k-NN)
  language/                  ChemBERTa / MolT5 embedders with a disk cache
  graphs/                    fingerprint, semantic and hybrid graph builders
  sparsification_baselines/  random and k-center sampling (comparison points for Black Hole)
  models/                    MLP and residual GCN
  evaluation/                the model x graph x sparsification x retention sweep
  explainability/            SHAP, GNNExplainer, LIME, embedding ablation, conformal intervals
  common/                    configuration, device selection, logging
  demo/                      predictor behind the web app
scripts/                   command-line entry points (checks, steps 1-6, tuning, exports, demo)
notebooks/                 MOFSemNet_professor_checks.ipynb (data server), MOFSemNet_server_save_models.ipynb (demo models), colab_setup.ipynb
data/raw/MOFCSD.csv        the dataset; data/embeddings/ holds cached embeddings (git-ignored)
tests/                     mirrors src/
backend/, frontend/, content/   the web app (FastAPI + one HTML page)
deploy/, Dockerfile*, docker-compose.yml   deployment
outputs/                   generated files, logs and model weights (git-ignored)
reports/logs/              dated work log
papers/                    literature notes
docs/                      deployment guides and the UI design
```

## 9. Web app

An interactive demo and a Research Explorer for the same results.

```bash
bash scripts/run_demo.sh          # then open http://localhost:8010
```

- **Live Demo**: choose a metal (53) and a linker (any SMILES), with or without the pore columns, a graph type, k and Black Hole
  pruning. It returns the predicted PLD with a 90% interval, a leaderboard of 11 saved models, the known MOFs with the same linker and
  metal, and the most similar known MOFs. Similarity in that list is computed from the **linker only**; the metal is not included.
- **Research Explorer**: the data, pipeline, graphs, results, decision tree, embedder, trust checks (SHAP, LIME, GNNExplainer,
  intervals), literature and progress.

The demo needs the saved models in `outputs/models/mofsemnet_models/` (git-ignored, trained by
`notebooks/MOFSemNet_server_save_models.ipynb`). On a new machine, unzip the `mofsemnet_models.zip` produced by that notebook into
`outputs/models/`. They load in the background in about 10 seconds.

Command-line prediction:

```bash
PYTHONPATH=. python scripts/predict_mof.py --smiles "OC(=O)c1ccc(cc1)C(O)=O" --metal Zn --graph semantic_chemberta --k 3
```

Add `--lcd` and `--lfs` to use the models with the pore columns. A new MOF is added to the graph as one extra node joined to its
k most similar MOFs (accuracy of this step: [results/FINDINGS.md](results/FINDINGS.md)).

**Deployment.** `docker compose up -d --build` runs the app on port 8000 ([docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)).
[docs/DEPLOY_GCP.md](docs/DEPLOY_GCP.md) describes the Google Cloud set-up with HTTPS and a shared login (about $50 a month if left
running all day). The address of the running instance and its password are not published in this repository.

## 10. Development

- **Tests:** `pytest` (fast), `pytest --run-network` (also downloads ChemBERTa and MolT5), `pytest -m slow`.
- **Frontend:** `cd frontend && npm install && npm run dev` (hot reload on port 5173, API on 8010); `npm run build` after changes. The page
  is `frontend/public/mofworld.html`.
- **Backend:** `uvicorn app.main:app --reload --app-dir backend --port 8010`.
- **Configuration:** `src/common/config.py` (`RuntimeConfig`) holds the run-time settings of steps 2–6; `src/experiments/config.py` those
  of the supervisor's checks.
- **Pipeline overview** (earlier steps): `docs/architecture.mmd`, regenerated with `python scripts/generate_architecture_diagram.py`.
- **Tech stack:** PyTorch, PyTorch Geometric, Hugging Face `transformers`, scikit-learn, RDKit, NetworkX, SHAP, FastAPI, pytest.
