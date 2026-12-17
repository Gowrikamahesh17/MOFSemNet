"""The forests and GNNs, as in the saved-model notebook."""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch_geometric.nn import GCNConv, SAGEConv

from . import config


class Net(nn.Module):
    def __init__(self, kind, d_in, p):
        super().__init__()
        self.kind = kind
        h, L, self.drop = p["hidden"], p["layers"], p["dropout"]
        if kind == "graphsage":
            self.convs = nn.ModuleList([SAGEConv(d_in if i == 0 else h, 1 if i == L - 1 else h) for i in range(L)])
        elif kind == "residual_gcn":
            self.lin_in, self.lin_out = nn.Linear(d_in, h), nn.Linear(h, 1)
            self.blocks = nn.ModuleList([GCNConv(h, h) for _ in range(L)])
            self.gates = nn.Parameter(torch.zeros(L))
        else:
            raise ValueError(kind)

    def forward(self, x, ei, ew=None):
        if self.kind == "graphsage":
            for conv in self.convs[:-1]:
                x = F.dropout(F.relu(conv(x, ei)), p=self.drop, training=self.training)
            return self.convs[-1](x, ei)
        h = F.dropout(F.relu(self.lin_in(x)), p=self.drop, training=self.training)
        for gate, conv in zip(self.gates, self.blocks):
            h = h + gate * F.relu(conv(h, ei, ew))
        return self.lin_out(h)


def metrics(y, p):
    return {"r2": float(r2_score(y, p)), "mae": float(mean_absolute_error(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p)))}


def make_tree(name, seed):
    cls = {"extra_trees": ExtraTreesRegressor, "random_forest": RandomForestRegressor}[name]
    return cls(random_state=seed, n_jobs=-1, **config.TREE_SETTINGS)


def train_gnn(kind, X, y_all, ei_np, ew_np, train, val, seed, device):
    """Early stopping on the validation MOFs. Returns (model, info, predictions for every MOF)."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    p = config.GNN_SETTINGS[kind]
    x = torch.tensor(X, device=device)
    ei = torch.tensor(ei_np, dtype=torch.long, device=device)
    ew = torch.tensor(ew_np, dtype=torch.float, device=device) if ew_np.size else None
    y_mean, y_std = float(y_all[train].mean()), float(y_all[train].std())
    y = torch.tensor((y_all - y_mean) / y_std, device=device)
    tr, va = torch.tensor(train, device=device), torch.tensor(val, device=device)
    model = Net(kind, X.shape[1], p).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    best, state, wait, ran = float("inf"), None, 0, 0
    for ran in range(1, config.EPOCHS + 1):
        model.train(); opt.zero_grad()
        F.mse_loss(model(x, ei, ew).squeeze(-1)[tr], y[tr]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(model(x, ei, ew).squeeze(-1)[va], y[va]).item()
        if vl < best:
            best, wait, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= config.PATIENCE:
                break
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        pred = model(x, ei, ew).squeeze(-1).cpu().numpy() * y_std + y_mean
    return model, {"y_mean": y_mean, "y_std": y_std, "epochs_run": ran, "settings": p}, pred
