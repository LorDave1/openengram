"""Network proximity between a drug's protein targets and a disease's genes.

Method of Guney et al., Nat Commun 2016 ("closest" distance), the same family of method that
Fang et al. (Nat Aging 2021) used to nominate sildenafil for Alzheimer's.

  d_c(drug, disease) = mean over the drug's targets t of  min over disease genes s of  dist(t, s)

in the human protein-protein interaction network (Hetionet GiG). The z-score compares d_c with
random target and gene sets of matching network degree, so that hub-heavy drugs are not
favoured just for touching hubs. Lower d_c / more negative z = "closer" to the disease.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

UNREACHED = 99


def largest_component(adj: sp.csr_matrix) -> np.ndarray:
    _, lab = connected_components(adj, directed=False)
    big = np.bincount(lab).argmax()
    return lab == big


def dist_to_set(adj: sp.csr_matrix, sources: np.ndarray) -> np.ndarray:
    """Shortest-path distance (hops) from every node to the nearest node in `sources`."""
    n = adj.shape[0]
    dist = np.full(n, UNREACHED, dtype=np.int16)
    frontier = np.zeros(n, dtype=bool)
    frontier[sources] = True
    dist[frontier] = 0
    d = 0
    while frontier.any():
        d += 1
        nxt = (adj @ frontier.astype(np.float32)) > 0
        nxt &= dist == UNREACHED
        dist[nxt] = d
        frontier = nxt
    return dist


def degree_bins(deg: np.ndarray, min_bin: int = 100) -> np.ndarray:
    """Assign nodes to bins of similar degree, each bin holding at least `min_bin` nodes."""
    order = np.argsort(deg, kind="stable")
    bins = np.empty(len(deg), dtype=np.int32)
    b, count, last = 0, 0, None
    for i in order:
        if count >= min_bin and deg[i] != last:
            b += 1
            count = 0
        bins[i] = b
        count += 1
        last = deg[i]
    return bins


class Proximity:
    def __init__(self, gig: sp.csr_matrix, cbg: sp.csr_matrix, seed: int = 0):
        keep = largest_component(gig)
        self.keep = keep
        self.adj = gig[keep][:, keep].tocsr().astype(np.float32)
        self.old2new = -np.ones(gig.shape[0], dtype=np.int64)
        self.old2new[keep] = np.arange(keep.sum())
        deg = np.asarray(self.adj.sum(1)).ravel()
        self.bins = degree_bins(deg)
        self.bin_members = [np.flatnonzero(self.bins == b) for b in range(self.bins.max() + 1)]
        # drug targets, mapped into the largest component
        self.targets = []
        for i in range(cbg.shape[0]):
            t = self.old2new[cbg[i].indices]
            self.targets.append(t[t >= 0])
        self.rng = np.random.default_rng(seed)

    def _sample_like(self, nodes: np.ndarray, reps: int) -> np.ndarray:
        """reps x len(nodes) random nodes, each drawn from the same degree bin as the original."""
        out = np.empty((reps, len(nodes)), dtype=np.int64)
        for j, v in enumerate(nodes):
            members = self.bin_members[self.bins[v]]
            out[:, j] = members[self.rng.integers(len(members), size=reps)]
        return out

    def disease_genes(self, gene_rows: np.ndarray) -> np.ndarray:
        g = self.old2new[gene_rows]
        return np.unique(g[g >= 0])

    def closest(self, gene_rows: np.ndarray) -> np.ndarray:
        """d_c for every drug (NaN if the drug has no target in the network)."""
        dist = dist_to_set(self.adj, self.disease_genes(gene_rows)).astype(np.float64)
        return np.array([dist[t].mean() if len(t) else np.nan for t in self.targets])

    def zscores(self, gene_rows: np.ndarray, reps: int = 1000) -> tuple[np.ndarray, np.ndarray]:
        genes = self.disease_genes(gene_rows)
        obs_dist = dist_to_set(self.adj, genes).astype(np.float64)
        obs = np.array([obs_dist[t].mean() if len(t) else np.nan for t in self.targets])
        rand_genes = self._sample_like(genes, reps)
        rand_dist = np.stack([dist_to_set(self.adj, np.unique(r)) for r in rand_genes]).astype(np.float32)
        z = np.full(len(self.targets), np.nan)
        rows = np.arange(reps)[:, None]
        for i, t in enumerate(self.targets):
            if not len(t):
                continue
            null = rand_dist[rows, self._sample_like(t, reps)].mean(1)
            sd = null.std()
            z[i] = (obs[i] - null.mean()) / sd if sd > 0 else 0.0
        return obs, z
