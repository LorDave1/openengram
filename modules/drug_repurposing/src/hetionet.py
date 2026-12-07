"""Load Hetionet v1.0 into sparse matrices, one per edge type (metaedge).

Every matrix is oriented source-kind x target-kind, e.g. "CbG" is compounds x genes.
Undirected edge types (GiG, CrC, DrD, ...) are symmetrised.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "hetionet"
AD = "Disease::DOID:10652"  # Alzheimer's disease

# metaedge abbreviation -> (source kind, target kind, undirected?)
KIND = {"C": "Compound", "D": "Disease", "G": "Gene", "PW": "Pathway", "BP": "Biological Process",
        "PC": "Pharmacologic Class", "A": "Anatomy"}
METAEDGES = {
    "CbG": ("C", "G", False), "CtD": ("C", "D", False), "CpD": ("C", "D", False),
    "CrC": ("C", "C", True), "CuG": ("C", "G", False), "CdG": ("C", "G", False),
    "DaG": ("D", "G", False), "DuG": ("D", "G", False), "DdG": ("D", "G", False),
    "DrD": ("D", "D", True), "GiG": ("G", "G", True), "GpPW": ("G", "PW", False),
    "GpBP": ("G", "BP", False), "PCiC": ("PC", "C", False), "DlA": ("D", "A", False),
}


@dataclass
class Graph:
    nodes: dict[str, list[str]]           # kind abbreviation -> ordered node ids
    names: dict[str, str]                  # node id -> name
    index: dict[str, dict[str, int]]       # kind abbreviation -> node id -> row
    mats: dict[str, sp.csr_matrix] = field(default_factory=dict)

    def m(self, metaedge: str) -> sp.csr_matrix:
        """Matrix for a metaedge; reversed names like 'GaD' or 'DtC' return the transpose."""
        if metaedge in self.mats:
            return self.mats[metaedge]
        rev = {"GaD": "DaG", "GbC": "CbG", "DtC": "CtD", "GuD": "DuG", "GdD": "DdG",
               "PWpG": "GpPW", "BPpG": "GpBP", "CiPC": "PCiC", "GuC": "CuG", "GdC": "CdG",
               "AlD": "DlA", "DpC": "CpD"}
        return self.mats[rev[metaedge]].T.tocsr()

    def without_pairs(self, metaedge: str, pairs: list[tuple[int, int]]) -> "Graph":
        """Copy of the graph with some (row, col) edges of one metaedge removed."""
        g = Graph(self.nodes, self.names, self.index, dict(self.mats))
        m = g.mats[metaedge].tolil(copy=True)
        for r, c in pairs:
            m[r, c] = 0
        g.mats[metaedge] = m.tocsr()
        g.mats[metaedge].eliminate_zeros()
        return g


def load(data_dir: Path = DATA) -> Graph:
    nodes_df = pd.read_csv(data_dir / "hetionet-v1.0-nodes.tsv", sep="\t")
    names = dict(zip(nodes_df["id"], nodes_df["name"]))
    nodes, index = {}, {}
    for abbr, kind in KIND.items():
        ids = sorted(nodes_df.loc[nodes_df["kind"] == kind, "id"])
        nodes[abbr] = ids
        index[abbr] = {n: i for i, n in enumerate(ids)}
    with gzip.open(data_dir / "hetionet-v1.0-edges.sif.gz", "rt") as fh:
        edges = pd.read_csv(fh, sep="\t")
    g = Graph(nodes, names, index)
    for me, (s, t, undirected) in METAEDGES.items():
        e = edges[edges["metaedge"] == me]
        r = e["source"].map(index[s]).to_numpy()
        c = e["target"].map(index[t]).to_numpy()
        shape = (len(nodes[s]), len(nodes[t]))
        m = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=shape).tocsr()
        if undirected:
            m = m + m.T
        m.data[:] = 1.0
        if s == t:
            m.setdiag(0)
        m.eliminate_zeros()
        g.mats[me] = m.tocsr()
    return g
