"""Every setting of the run. Model settings are those chosen earlier on validation data; nothing is tuned here."""

SEEDS = [0, 1, 2, 3, 4]
SPLIT_TYPES = ["linker", "random"]
MODES = ["with_pore", "chemistry_only"]                  # chemistry_only drops the two pore-geometry columns
FRACTIONS = {"test": 0.15, "calibration": 0.15, "validation": 0.10}   # train = the rest (about 60%)
ALPHA = 0.10                                             # 90% intervals
EPOCHS, PATIENCE = 250, 25

TREES = ["extra_trees", "random_forest"]
TREE_SETTINGS = {"n_estimators": 300, "max_features": 0.3, "min_samples_leaf": 1}
# (GNN, its MOFSemNet graph, k). Each is run on that graph, on the MOFGalaxyNet graph ("cs2") and with no edges.
GRAPHS = [("residual_gcn", "semantic_molt5", 10), ("graphsage", "hybrid_chemberta", 3)]
GNN_SETTINGS = {
    "graphsage": {"hidden": 256, "layers": 2, "dropout": 0.5, "lr": 0.01, "weight_decay": 1e-3},
    "residual_gcn": {"hidden": 256, "layers": 1, "dropout": 0.5, "lr": 0.01, "weight_decay": 1e-3},
}
HYBRID_BETA = 0.5
HF_IDS = {"chemberta": "seyonec/ChemBERTa-zinc-base-v1", "molt5": "laituan245/molt5-base"}

SMOKE = {"SEEDS": [0], "EPOCHS": 3, "TREE_SETTINGS": dict(TREE_SETTINGS, n_estimators=10)}
