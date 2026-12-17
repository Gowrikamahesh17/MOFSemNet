"""Data loading, features, linker identity and embeddings."""
import hashlib
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from . import config

RDLogger.DisableLog("rdApp.*")
INVALID_SMILES, INVALID_REPLACEMENT = "F[Si](F)(F)(F)(F)F", "c1ccccc1"
PORE_COLUMNS = ["Largest Cavity Diameter", "Largest Free Sphere"]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pld_category(pld):
    if pld < 2.4:
        return "nonporous"
    if pld < 4.0:
        return "small"
    return "medium" if pld < 8.0 else "large"


def load_data(path):
    df = pd.read_csv(path, index_col=0)
    df["linker SMILES"] = df["linker SMILES"].replace(INVALID_SMILES, INVALID_REPLACEMENT)
    df = df.rename(columns={"linker SMILES": "linker_smiles", "Pore Limiting Diameter": "pld_value"})
    df["refcode"] = df.index
    df["pld_category"] = df["pld_value"].apply(pld_category)
    return df.reset_index(drop=True)


def linker_key(smiles):
    """RDKit canonical SMILES without stereochemistry; SMILES that RDKit cannot parse stay as written."""
    mol = Chem.MolFromSmiles(smiles)
    return smiles if mol is None else Chem.MolToSmiles(mol, isomericSmiles=False)


def linker_keys(df):
    return df["linker_smiles"].map({s: linker_key(s) for s in df["linker_smiles"].unique()})


def morgan_matrix(smiles):
    """1024-bit Morgan fingerprints (radius 2); invalid SMILES give an all-zero row."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    cache = {}
    for s in smiles.unique():
        mol = Chem.MolFromSmiles(s)
        cache[s] = (np.zeros(1024, np.float32) if mol is None or mol.GetNumAtoms() == 0
                    else gen.GetFingerprintAsNumPy(mol).astype(np.float32))
    return np.stack([cache[s] for s in smiles.values]).astype(np.float32)


def build_features(df, fp):
    """Fingerprint | (pore columns) | metal one-hot. PLD itself is never a feature."""
    pore = df[PORE_COLUMNS].values.astype(np.float32)
    metals = sorted(df["metal"].dropna().unique().tolist())
    index = {m: i for i, m in enumerate(metals)}
    one_hot = np.zeros((len(df), len(metals)), np.float32)
    for row, m in enumerate(df["metal"].values):
        one_hot[row, index[m]] = 1.0
    return {"with_pore": np.concatenate([fp, pore, one_hot], axis=1).astype(np.float32),
            "chemistry_only": np.concatenate([fp, one_hot], axis=1).astype(np.float32)}


def scale_pore(X, mode, train):
    """z-scores the two pore columns with TRAIN statistics (used by the GNNs)."""
    out = X.copy()
    if mode == "with_pore":
        cols = [1024, 1025]
        mu, sd = X[train][:, cols].mean(0), X[train][:, cols].std(0)
        out[:, cols] = (X[:, cols] - mu) / sd
    return out


def _embed(smiles, lm, device, batch_size=64):
    import torch
    from transformers import AutoModel, AutoTokenizer, T5EncoderModel
    tok = AutoTokenizer.from_pretrained(config.HF_IDS[lm])
    model = (T5EncoderModel if lm == "molt5" else AutoModel).from_pretrained(config.HF_IDS[lm]).to(device).eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(smiles), batch_size):
            enc = tok(smiles[i:i + batch_size], padding=True, truncation=True, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            chunks.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def get_embeddings(df, lm, emb_dir, device):
    """Looks SMILES up in <emb_dir>/<lm>_embeddings.npz; computes only what is missing (needs internet)."""
    lookup = {}
    path = os.path.join(emb_dir, f"{lm}_embeddings.npz")
    if os.path.exists(path):
        cached = np.load(path, allow_pickle=True)
        for s, v in zip(cached["smiles"], cached["embeddings"]):
            lookup.setdefault(str(s), v)
    missing = [s for s in df["linker_smiles"].unique() if s not in lookup]
    if missing:
        print(f"[{lm}] computing {len(missing)} embeddings", flush=True)
        lookup.update(zip(missing, _embed(missing, lm, device)))
    return np.stack([lookup[s] for s in df["linker_smiles"].values]).astype(np.float32)
