"""Catalog of supported analysis operations.

Single source of truth for: planner tool vocabulary, prerequisite rules, parameter defaults
(resolved into generated code so nothing is hidden) and the Scanpy code body of each step.
Bodies run inside `def step_*(adata, params, ctx)` and must leave the result in `adata`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    body: str
    defaults: dict[str, Any] = field(default_factory=dict)
    requires: tuple[str, ...] = ()           # tools that must appear earlier in the plan
    outputs: Callable[[dict], list[str]] = lambda p: []
    extra_deps: tuple[str, ...] = ()


def _t(name, description, body, defaults=None, requires=(), outputs=None, extra_deps=()):
    return ToolSpec(name, description, body.strip("\n"), defaults or {}, tuple(requires),
                    outputs or (lambda p: []), tuple(extra_deps))


TOOLS: dict[str, ToolSpec] = {t.name: t for t in [
    _t("load_anndata", "Read an .h5ad file.",
       '''
adata = sc.read_h5ad(ctx["dataset"])
if params["make_unique"]:
    adata.var_names_make_unique()
    adata.obs_names_make_unique()
''', {"make_unique": True}),
    _t("qc_metrics", "Compute per-cell QC metrics (incl. mitochondrial %) and save a violin plot. Needs raw counts.",
       '''
adata.var["mt"] = adata.var_names.str.upper().str.startswith(params["mt_prefix"].upper())
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
sc.pl.violin(adata, ["n_genes_by_counts", "total_counts", "pct_counts_mt"], jitter=0.4, multi_panel=True, show=False)
plt.savefig(ctx["results_dir"] / "qc_violin.png", dpi=150, bbox_inches="tight")
plt.close("all")
''', {"mt_prefix": "MT-"}, ["load_anndata"], lambda p: ["qc_violin.png"]),
    _t("filter_cells_genes", "Filter low-quality cells and rarely detected genes.",
       '''
n_obs0, n_vars0 = adata.n_obs, adata.n_vars
if params["min_genes"] is not None:
    sc.pp.filter_cells(adata, min_genes=params["min_genes"])
if params["max_genes"] is not None:
    adata = adata[adata.obs["n_genes_by_counts"] < params["max_genes"]].copy()
if params["max_pct_mt"] is not None:
    adata = adata[adata.obs["pct_counts_mt"] < params["max_pct_mt"]].copy()
if params["min_cells"] is not None:
    sc.pp.filter_genes(adata, min_cells=params["min_cells"])
print(f"[BIOAGENTX] filtering: cells {n_obs0}->{adata.n_obs}, genes {n_vars0}->{adata.n_vars}", flush=True)
''', {"min_genes": 200, "min_cells": 3, "max_genes": None, "max_pct_mt": None}, ["load_anndata"]),
    _t("normalize_total", "Library-size normalisation; raw counts preserved in layers['counts'].",
       '''
if "counts" not in adata.layers:
    adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=params["target_sum"])
''', {"target_sum": 1e4}, ["load_anndata"]),
    _t("log1p", "log(1+x) transform of normalised expression.", "sc.pp.log1p(adata)", {}, ["load_anndata"]),
    _t("highly_variable_genes", "Select highly variable genes (annotates var; does not subset).",
       '''
sc.pp.highly_variable_genes(adata, n_top_genes=params["n_top_genes"], flavor=params["flavor"])
print(f"[BIOAGENTX] highly variable genes: {int(adata.var['highly_variable'].sum())}", flush=True)
''', {"n_top_genes": 2000, "flavor": "seurat"}, ["load_anndata"]),
    _t("scale", "Scale genes to unit variance (clipped); log-normalised values kept in .raw.",
       '''
adata.raw = adata.copy()
sc.pp.scale(adata, max_value=params["max_value"])
''', {"max_value": 10}, ["load_anndata"]),
    _t("pca", "Principal component analysis.",
       'sc.tl.pca(adata, n_comps=params["n_comps"], svd_solver="arpack", random_state=ctx["seed"])',
       {"n_comps": 50}, ["load_anndata"]),
    _t("neighbors", "kNN graph in PCA space.",
       'sc.pp.neighbors(adata, n_neighbors=params["n_neighbors"], n_pcs=params["n_pcs"], random_state=ctx["seed"])',
       {"n_neighbors": 15, "n_pcs": 30}, ["pca"]),
    _t("umap", "UMAP embedding.", 'sc.tl.umap(adata, random_state=ctx["seed"])', {}, ["neighbors"]),
    _t("leiden", "Leiden community detection on the kNN graph.",
       '''
sc.tl.leiden(adata, resolution=params["resolution"], random_state=ctx["seed"], key_added="leiden",
             flavor="igraph", n_iterations=2, directed=False)
print(f"[BIOAGENTX] leiden clusters: {adata.obs['leiden'].nunique()}", flush=True)
''', {"resolution": 1.0}, ["neighbors"], extra_deps=("igraph",)),
    _t("rank_genes_groups", "Differential expression per group; marker table saved as CSV.",
       '''
sc.tl.rank_genes_groups(adata, groupby=params["groupby"], method=params["method"], n_genes=params["n_genes"])
sc.get.rank_genes_groups_df(adata, group=None).to_csv(ctx["results_dir"] / "marker_genes.csv", index=False)
''', {"groupby": "leiden", "method": "wilcoxon", "n_genes": 100}, ["load_anndata"],
       lambda p: ["marker_genes.csv"]),
    _t("annotate_cell_types", "Heuristic marker-score labelling per cluster (candidate labels, not ground truth).",
       '''
markers, cluster_key = params["markers"], params["cluster_key"]
score_cols = {}
for label, genes in markers.items():
    present = [g for g in genes if g in adata.var_names]
    if not present:
        print(f"[BIOAGENTX] no marker genes present for {label}; skipped", flush=True)
        continue
    sc.tl.score_genes(adata, present, score_name=f"score_{label}", random_state=ctx["seed"])
    score_cols[label] = f"score_{label}"
if not score_cols:
    raise ValueError("none of the supplied marker sets overlap with var_names")
table = adata.obs.groupby(cluster_key, observed=True)[list(score_cols.values())].mean()
table.columns = list(score_cols.keys())
best = table.idxmax(axis=1)
adata.obs["cell_type_candidate"] = adata.obs[cluster_key].map(best).astype(str)
out = table.copy()
out["candidate_label"] = best
out.to_csv(ctx["results_dir"] / "cluster_annotation_candidates.csv")
''', {"markers": None, "cluster_key": "leiden"}, ["leiden"],
       lambda p: ["cluster_annotation_candidates.csv"]),
    _t("plot_umap", "Save UMAP figures coloured by obs/var keys.",
       '''
for key in params["color"]:
    sc.pl.umap(adata, color=key, show=False)
    plt.savefig(ctx["results_dir"] / f"umap_{key}.png", dpi=150, bbox_inches="tight")
    plt.close("all")
''', {"color": ["leiden"]}, ["umap"], lambda p: [f"umap_{k}.png" for k in p["color"]]),
    _t("save_adata", "Write the processed AnnData object.",
       'adata.write_h5ad(ctx["results_dir"] / params["filename"])',
       {"filename": "processed.h5ad"}, ["load_anndata"], lambda p: [p["filename"]]),
]}

REQUIRED_PARAMS = {"annotate_cell_types": ("markers",)}


def catalog_for_prompt() -> str:
    lines = []
    for t in TOOLS.values():
        req = list(REQUIRED_PARAMS.get(t.name, ()))
        lines.append(f"- {t.name}: {t.description} defaults={t.defaults} requires_earlier={list(t.requires)}"
                     + (f" REQUIRED_PARAMS={req} (must be supplied; no default)" if req else ""))
    return "\n".join(lines)
