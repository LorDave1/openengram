"""Regional maps on the Desikan-Killiany atlas, built from openly licensed data.

Everything here is derived from files that `scripts/download_regional_maps.sh` fetches:

* the ENIGMA Toolbox (BSD 3-Clause) HCP group-average **functional** connectome, from which
  we compute the principal functional-connectivity gradient (Margulies et al. 2016) with
  diffusion map embedding;
* the von Economo-Koskinas cytoarchitectonic types on the conte69 surface (also shipped by
  the ENIGMA Toolbox), summarised per Desikan-Killiany region;
* Allen Human Brain Atlas microarray expression, already parcellated to Desikan-Killiany by
  the ENIGMA developers (stable genes, r > 0.2);
* conte69 surfaces and spheres, used for region centroids and for a parcel-level spin test.

All maps are returned in the order of the 82 labels of the structural connectome
(`strucLabels_with_sctx.csv`), with NaN where a map is undefined (subcortex for the
cortical surface maps).

The sign of a gradient/eigenvector is arbitrary. We orient the functional gradient so that
primary sensory and motor cortex sit at the low end, purely so the figures read the same way
every run; this is a display convention and cannot change any result (the models fit a free
coefficient whose sign absorbs it, and Spearman magnitudes are sign-invariant).
"""

from __future__ import annotations

import base64
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MAPS = ROOT / "data" / "regional_maps"
CONN = ROOT / "data" / "connectome" / "enigma_hcp"

# von Economo-Koskinas cortical types as coded in the ENIGMA Toolbox map.
EK_TYPES = {
    1: "agranular (motor)",
    2: "frontal",
    3: "parietal",
    4: "polar",
    5: "granular (koniocortex, primary sensory)",
}
# The two ends of the laminar-differentiation axis: least granular (primary motor) and most
# granular (primary sensory koniocortex). These are exactly the areas that neuropathology
# describes as spared until Braak VI, which is why we test them -- see the write-up for why
# that makes this particular map a *prior*, not an independent discovery.
EK_PRIMARY = (1, 5)


# --------------------------------------------------------------------------- GIFTI reading


def read_gii_pointset(path: Path) -> np.ndarray:
    """Vertex coordinates from a GIFTI surface (GZipBase64Binary, as ENIGMA ships them)."""
    root = ET.parse(path).getroot()
    for da in root.iter("DataArray"):
        if da.get("Intent") != "NIFTI_INTENT_POINTSET":
            continue
        if da.get("Encoding") != "GZipBase64Binary":
            raise ValueError(f"unexpected GIFTI encoding {da.get('Encoding')!r} in {path}")
        if da.get("DataType") != "NIFTI_TYPE_FLOAT32":
            raise ValueError(f"unexpected GIFTI dtype {da.get('DataType')!r} in {path}")
        raw = zlib.decompress(base64.b64decode(da.find("Data").text))
        arr = np.frombuffer(raw, dtype="<f4").reshape(-1, 3)
        return np.asarray(arr, dtype=float)
    raise ValueError(f"no POINTSET array in {path}")


# ------------------------------------------------------------------- Desikan-Killiany order


def struct_labels() -> list[str]:
    return (CONN / "strucLabels_with_sctx.csv").read_text().strip().split(",")


def ctx_labels_in_surface_order() -> list[str]:
    """The 68 cortical labels in the order the conte69 `aparc` integer labels run.

    `enigmatoolbox.utils.parcellation.parcel_to_surface` maps 68 cortical values onto the 71
    integer labels of `aparc_conte69` at positions 1-3, 5-38, 40-70 (0, 4 and 39 are the
    medial wall and corpus callosum), in ascending order. The 68 values it expects are the
    cortical labels of the connectome, left hemisphere first, alphabetically -- i.e. exactly
    the cortical entries of `strucLabels_with_sctx.csv`, which is how the ENIGMA examples use
    the two together.
    """
    return [l for l in struct_labels() if l[:2] in ("L_", "R_")]


def _aparc_surface_label_index() -> dict[str, int]:
    used = list(range(1, 4)) + list(range(5, 39)) + list(range(40, 71))
    return dict(zip(ctx_labels_in_surface_order(), used))


# ------------------------------------------------------------------------------- the maps


def economo_primary_fraction() -> dict[str, float]:
    """Per cortical region: fraction of its vertices in a *primary* von Economo type.

    Types 1 (agranular, primary motor) and 5 (granular koniocortex, primary sensory) sit at
    the two ends of the laminar-differentiation axis.
    """
    ap = np.loadtxt(MAPS / "aparc_conte69.csv", dtype=int)
    ek = np.loadtxt(MAPS / "economo_koskinas_conte69.csv", dtype=int)
    if ap.shape != ek.shape:
        raise ValueError(f"parcellation length mismatch: {ap.shape} vs {ek.shape}")
    out = {}
    for name, idx in _aparc_surface_label_index().items():
        m = (ap == idx) & (ek > 0)
        out[name] = float(np.mean(np.isin(ek[m], EK_PRIMARY))) if m.sum() else np.nan
    return out


def economo_dominant_type() -> dict[str, int]:
    ap = np.loadtxt(MAPS / "aparc_conte69.csv", dtype=int)
    ek = np.loadtxt(MAPS / "economo_koskinas_conte69.csv", dtype=int)
    out = {}
    for name, idx in _aparc_surface_label_index().items():
        m = (ap == idx) & (ek > 0)
        out[name] = int(np.bincount(ek[m]).argmax()) if m.sum() else 0
    return out


def region_centroids() -> dict[str, np.ndarray]:
    """Cortical region centroids on the conte69 *sphere* (for the parcel-level spin test)."""
    ap = np.loadtxt(MAPS / "aparc_conte69.csv", dtype=int)
    coords = np.vstack([
        read_gii_pointset(MAPS / "conte69_32k_lh_sphere.gii"),
        read_gii_pointset(MAPS / "conte69_32k_rh_sphere.gii"),
    ])
    if len(coords) != len(ap):
        raise ValueError(f"surface/parcellation mismatch: {len(coords)} vs {len(ap)}")
    out = {}
    for name, idx in _aparc_surface_label_index().items():
        c = coords[ap == idx].mean(0)
        out[name] = c / np.linalg.norm(c)
    return out


def region_centroids_anatomical() -> dict[str, np.ndarray]:
    """Cortical region centroids on the conte69 *anatomical* surface, in mm."""
    ap = np.loadtxt(MAPS / "aparc_conte69.csv", dtype=int)
    coords = np.vstack([
        read_gii_pointset(MAPS / "conte69_32k_lh.gii"),
        read_gii_pointset(MAPS / "conte69_32k_rh.gii"),
    ])
    return {name: coords[ap == idx].mean(0) for name, idx in _aparc_surface_label_index().items()}


def gene_expression(genes: list[str]) -> dict[str, dict[str, float]]:
    """Allen Human Brain Atlas expression per Desikan-Killiany region for named genes."""
    path = MAPS / "ahba_dk_allgenes_stable_r0.2.csv"
    with path.open() as fh:
        header = fh.readline().rstrip("\n").split(",")
        cols = {g: header.index(g) for g in genes if g in header}
        missing = [g for g in genes if g not in cols]
        if missing:
            raise KeyError(f"genes not in AHBA table: {missing}")
        out: dict[str, dict[str, float]] = {g: {} for g in cols}
        for line in fh:
            parts = line.rstrip("\n").split(",")
            for g, j in cols.items():
                v = parts[j]
                out[g][parts[0]] = float(v) if v not in ("", "NA", "NaN") else np.nan
    return out


def gene_pc1() -> dict[str, float]:
    """First principal component of Desikan-Killiany gene expression (all stable genes).

    PC1 of cortical transcription is the well-described sensory-to-association axis, so this
    is the data-driven counterpart of the hand-picked von Economo map.
    """
    import pandas as pd

    df = pd.read_csv(MAPS / "ahba_dk_allgenes_stable_r0.2.csv", index_col=0)
    X = df.to_numpy(dtype=float)
    # Two regions (R_frontalpole, R_temporalpole) have no AHBA samples at all; drop those
    # rows first, after which every gene column is complete.
    rows = np.isfinite(X).any(1)
    X = X[rows]
    cols = np.isfinite(X).all(0)
    X = X[:, cols]
    Z = (X - X.mean(0)) / X.std(0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    pc = Z @ Vt[0]
    out = {name: np.nan for name in df.index}
    for name, v in zip(df.index[rows], pc):
        out[name] = float(v)
    return out


def gene_table(labels: list[str]):
    """The whole Desikan-Killiany AHBA table, aligned to `labels`. Returns (genes, matrix)."""
    import pandas as pd

    df = pd.read_csv(MAPS / "ahba_dk_allgenes_stable_r0.2.csv", index_col=0)
    df = df.reindex(labels)
    return list(df.columns), df.to_numpy(dtype=float)


def functional_gradient(sparsity: float = 0.9, component: int = 1) -> dict[str, float]:
    """Functional-connectivity gradient by diffusion map embedding, cortex only.

    Standard recipe (Margulies et al. 2016, as implemented in BrainSpace): row-wise threshold
    the group-average functional connectome, build a cosine-similarity affinity matrix, then
    take a non-trivial diffusion map component.

    Note what this actually gives at Desikan-Killiany resolution: with 68 coarse cortical
    regions the first component is a *default-mode vs visual* axis, not the vertex-level
    unimodal-to-transmodal gradient of Margulies et al. The second component is a
    somatosensory/auditory vs visual axis. Neither is a clean "primary cortex last" axis;
    we report that rather than relabel the component.
    """
    all_labels = (MAPS / "funcLabels_with_sctx.csv").read_text().strip().split(",")
    F_all = np.loadtxt(MAPS / "funcMatrix_with_sctx.csv", delimiter=",")
    ctx = [i for i, l in enumerate(all_labels) if l[:2] in ("L_", "R_")]
    labels = [all_labels[i] for i in ctx]
    F = F_all[np.ix_(ctx, ctx)]
    F = (F + F.T) / 2
    np.fill_diagonal(F, 0)

    # Row-wise sparsification, then cosine similarity.
    T = F.copy()
    thr = np.quantile(T, sparsity, axis=1, keepdims=True)
    T[T < thr] = 0
    T[T < 0] = 0
    norm = np.linalg.norm(T, axis=1, keepdims=True)
    norm[norm == 0] = 1
    A = (T / norm) @ (T / norm).T
    A = np.clip((A + A.T) / 2, 0, None)
    np.fill_diagonal(A, 0)

    # Diffusion map embedding (alpha = 0.5, anisotropic normalisation).
    d = A.sum(1)
    d[d == 0] = 1
    L = A / np.outer(d ** 0.5, d ** 0.5)
    d2 = L.sum(1)
    P = L / d2[:, None]
    w, V = np.linalg.eig(P)
    order = np.argsort(-w.real)
    V = V.real[:, order]
    g = V[:, component] / V[:, 0]

    # Display-only sign convention: primary visual cortex at the low end (module docstring).
    primary = [i for i, l in enumerate(labels) if l[2:] == "pericalcarine"]
    if np.mean(g[primary]) > np.mean(g):
        g = -g
    return {l: float(v) for l, v in zip(labels, g)}


def as_vector(mapping: dict[str, float], labels: list[str]) -> np.ndarray:
    return np.array([mapping.get(l, np.nan) for l in labels], dtype=float)


def all_vulnerability_maps(labels: list[str]) -> dict[str, np.ndarray]:
    """The candidate 'selective vulnerability' maps, z-scored over the regions where defined."""
    genes = gene_expression(["MAPT", "APOE"])
    raw = {
        "functional_gradient_1": as_vector(functional_gradient(component=1), labels),
        "functional_gradient_2": as_vector(functional_gradient(component=2), labels),
        "gene_pc1": as_vector(gene_pc1(), labels),
        "MAPT": as_vector(genes["MAPT"], labels),
        "APOE": as_vector(genes["APOE"], labels),
        "economo_primary_fraction": as_vector(economo_primary_fraction(), labels),
    }
    out = {}
    for k, v in raw.items():
        ok = np.isfinite(v)
        z = np.zeros_like(v)
        z[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
        z[~ok] = 0.0  # undefined (subcortex) -> neutral, i.e. no vulnerability modulation
        out[k] = z
    return out
