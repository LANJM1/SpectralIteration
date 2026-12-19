"""Load public graph data, validate the inputs, and generate reproducible seed masks."""
from dataclasses import dataclass
from hashlib import sha256
from urllib.request import urlopen

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from experiments.experiment_io import DATA

BASE = ('https://raw.githubusercontent.com/tkipf/pygcn/'
        '1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora/')
DIGESTS = {
    'cora.content': 'b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee',
    'cora.cites': 'ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e',
}


def cora_text(name):
    path = DATA / name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(BASE + name, timeout=90) as response:
            raw = response.read(9_000_000)
    # Line endings may change in a Windows Git checkout.
    raw = raw.replace(b'\r\n', b'\n')
    if sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f'校验不通过，请核对 {path} 与 {BASE + name}')
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw.decode('ascii').splitlines()


@dataclass
class Graph:
    name: str
    ids: np.ndarray
    classes: np.ndarray
    labels: np.ndarray
    W: sparse.csr_matrix
    S: sparse.csr_matrix
    component: np.ndarray
    largest: np.ndarray


def make_graph(name, ids, labels, weights):
    W = sparse.csr_matrix(weights, dtype=float)
    W.sum_duplicates()
    W.eliminate_zeros()
    W.sort_indices()
    degree = W.sum(axis=1).A1
    if (W.shape != (len(ids), len(ids)) or len(ids) != len(labels)
            or len(set(ids)) != len(ids) or (W != W.T).nnz
            or not np.isfinite(W.data).all() or (W.data < 0).any()
            or W.diagonal().any() or (degree <= 0).any()):
        raise ValueError('需要无自环、无孤立点、权重非负的无向图，节点与标签必须对齐')
    S = (sparse.diags(1.0 / degree) @ W).tocsr()
    S.sort_indices()
    np.testing.assert_allclose(S.sum(axis=1).A1, 1, rtol=0, atol=1e-14)
    _, comp = connected_components(W, directed=False)
    names, y = np.unique(labels, return_inverse=True)
    return Graph(name, np.asarray(ids), names, y, W, S, comp, comp == np.bincount(comp).argmax())


def zachary():
    graph = nx.karate_club_graph()
    ids = sorted(graph)
    weights = nx.to_scipy_sparse_array(graph, nodelist=ids, weight='weight', format='csr')
    return make_graph('Zachary', ids, [graph.nodes[i]['club'] for i in ids], weights)


def cora():
    # Keep file order as the common GS sweep order. Do not use word attributes.
    rows = [row.split() for row in cora_text('cora.content')]
    ids = [int(row[0]) for row in rows]
    index = {node: i for i, node in enumerate(ids)}
    edges = [(index[int(u)], index[int(v)]) for u, v in
             (line.split() for line in cora_text('cora.cites'))]
    u, v = np.asarray(edges).T
    W = sparse.csr_matrix((np.ones(len(u)), (u, v)), shape=(len(ids), len(ids)))
    W = W.maximum(W.T)
    W.data.fill(1)
    g = make_graph('Cora', ids, [row[-1] for row in rows], W)
    if (len(ids), len(edges), W.nnz // 2, len(g.classes)) != (2708, 5429, 5278, 7):
        raise ValueError('Cora 节点数、引用数、无向边数或类别数异常')
    return g


def seed_mask(g, seed):
    """Stratified labels on the largest component, one uniform draw elsewhere."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(g.ids), dtype=bool)
    per_class = 2 if g.name == 'Zachary' else 20
    for c in range(len(g.classes)):
        eligible = np.flatnonzero(g.largest & (g.labels == c))
        mask[rng.choice(eligible, per_class, replace=False)] = True
    for comp in np.unique(g.component[~g.largest]):
        mask[rng.choice(np.flatnonzero(g.component == comp))] = True
    if len(np.unique(g.component[mask])) != len(np.unique(g.component)):
        raise ValueError('有连通分量缺少种子')
    return mask


def make_rhs(labels, mask, nclasses):
    # Only the selected labels may enter the iteration.
    Y = np.zeros((len(mask), nclasses))
    Y[mask, labels[mask]] = 1
    return Y
