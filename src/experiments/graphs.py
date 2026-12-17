"""k-nearest-neighbour graphs over all MOFs (no pruning)."""
import networkx as nx
import numpy as np

from . import config

BLOCK = 1500


def _normalize(a):
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return a / norms


def similarity_fn(graph_type, fp, metals, embeddings):
    """cs2 (MOFGalaxyNet) = 0.9 Tanimoto + 0.1 same metal; semantic_<lm>; hybrid_<lm> = half embedding, half Tanimoto."""
    def tanimoto(rows):
        inter = fp[rows] @ fp.T
        union = fp[rows].sum(1)[:, None] + fp.sum(1)[None, :] - inter
        union[union == 0] = 1.0
        return inter / union
    if graph_type == "cs2":
        codes = np.unique(metals, return_inverse=True)[1]
        return lambda r: 0.9 * tanimoto(r) + 0.1 * (codes[r][:, None] == codes[None, :]).astype(np.float32)
    kind, lm = graph_type.split("_", 1)
    en = _normalize(embeddings[lm])
    if kind == "semantic":
        return lambda r: en[r] @ en.T
    b = config.HYBRID_BETA
    return lambda r: b * (en[r] @ en.T) + (1 - b) * tanimoto(r)


def knn_graph(sim_fn, n, k):
    """Undirected top-k graph; returns (edge_index, edge_weight)."""
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for start in range(0, n, BLOCK):
        sim = sim_fn(slice(start, min(start + BLOCK, n)))
        local = np.arange(sim.shape[0])
        sim[local, local + start] = -1.0
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        for r in range(sim.shape[0]):
            for c in top[r]:
                if sim[r, c] > -1.0:
                    g.add_edge(start + r, int(c), weight=float(sim[r, c]))
    edges = list(g.edges(data=True))
    src = [u for u, v, d in edges] + [v for u, v, d in edges]
    dst = [v for u, v, d in edges] + [u for u, v, d in edges]
    return np.array([src, dst]), np.array([d["weight"] for u, v, d in edges] * 2, np.float32)
