"""Degree-weighted path counts (DWPC) between every compound and every disease.

A simplified version of Project Rephetio (Himmelstein et al., eLife 2017): each "metapath" is a
type of chain through the graph, e.g. CbGaD = Compound -binds-> Gene <-associates- Disease.
Counting such chains, down-weighting chains that pass through very highly connected nodes
(damping w = 0.4), gives one feature per metapath for every (compound, disease) pair.

Paths whose start and end node would be the pair itself through a repeated node
(e.g. C-G-C-D where the middle C is the same drug) are removed by zeroing the diagonal of the
intermediate compound x compound or disease x disease matrix, so a pair's own "treats" edge can
never leak into its own features.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from hetionet import Graph

W = 0.4


def norm(m: sp.csr_matrix, w: float = W) -> sp.csr_matrix:
    m = sp.csr_matrix(m, dtype=np.float64)
    rs = np.asarray(m.sum(1)).ravel()
    cs = np.asarray(m.sum(0)).ravel()
    with np.errstate(divide="ignore"):
        r = np.where(rs > 0, rs ** -w, 0.0)
        c = np.where(cs > 0, cs ** -w, 0.0)
    return sp.diags(r) @ m @ sp.diags(c)


def nodiag(m) -> np.ndarray:
    m = m.toarray() if sp.issparse(m) else np.array(m)
    np.fill_diagonal(m, 0.0)
    return m


def _dense(m) -> np.ndarray:
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def features(g: Graph) -> dict[str, np.ndarray]:
    """Dict metapath -> compounds x diseases DWPC matrix."""
    N = lambda me: norm(g.m(me))  # noqa: E731
    CbG, GaD, GiG = N("CbG"), N("GaD"), N("GiG")
    CtD = N("CtD")
    f = {}
    # drug targets <-> disease genes
    f["CbGaD"] = _dense(CbG @ GaD)
    f["CbGiGaD"] = _dense(CbG @ GiG @ GaD)
    f["CbGpPWpGaD"] = _dense((CbG @ N("GpPW")) @ (N("PWpG") @ GaD))
    f["CbGpBPpGaD"] = _dense((CbG @ N("GpBP")) @ (N("BPpG") @ GaD))
    # expression signatures: drug lowers genes the disease raises (and vice versa)
    f["CdGuD"] = _dense(N("CdG") @ N("GuD"))
    f["CuGdD"] = _dense(N("CuG") @ N("GdD"))
    # similar drugs treat the disease
    f["CrCtD"] = _dense(N("CrC") @ CtD)
    f["CbGbCtD"] = nodiag(CbG @ N("GbC")) @ _dense(CtD)
    f["CiPCiCtD"] = nodiag(N("CiPC") @ N("PCiC")) @ _dense(CtD)
    # drug treats a similar disease
    f["CtDrD"] = _dense(CtD @ N("DrD"))
    f["CtDaGaD"] = _dense(CtD) @ nodiag(N("DaG") @ GaD)
    f["CtDlAlD"] = _dense(CtD) @ nodiag(N("DlA") @ N("AlD"))
    return f


def design(f: dict[str, np.ndarray], g: Graph, scale: dict[str, float] | None = None):
    """Stack features into (n_compounds*n_diseases) x n_features, asinh-transformed.

    Returns X, names, scale (mean of each raw feature over all pairs, reused for new graphs).
    Also adds log(1 + number of known indications of the drug), a popularity prior.
    """
    names = list(f)
    if scale is None:
        scale = {k: float(f[k][f[k] > 0].mean()) if (f[k] > 0).any() else 1.0 for k in names}
    cols = [np.arcsinh(f[k] / scale[k]).ravel() for k in names]
    n_ind = np.asarray(g.m("CtD").sum(1)).ravel()
    n_dis = len(g.nodes["D"])
    cols.append(np.repeat(np.log1p(n_ind), n_dis))
    return np.column_stack(cols), names + ["log_n_indications"], scale
