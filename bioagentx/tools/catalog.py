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
    _t("annotate_cell_types", "Heuristic marker-score labelling per cluster (candidate labels, not ground truth). "
       "Low-confidence clusters are labelled 'unassigned'.",
       '''
panel, cluster_key = params["markers"], params["cluster_key"]
universe = adata.raw.var_names if adata.raw is not None else adata.var_names
lookup = {str(n).upper(): n for n in universe}   # case-insensitive symbol matching (e.g. CD3D vs Cd3d)
labels, score_cols = [], []
for label, spec in panel.items():
    pos, neg = (list(spec.get("positive", [])), list(spec.get("negative", []))) if isinstance(spec, dict) else (list(spec), [])
    pos = list(dict.fromkeys(lookup[g.upper()] for g in pos if g.upper() in lookup))
    neg = list(dict.fromkeys(lookup[g.upper()] for g in neg if g.upper() in lookup))
    if not pos:
        print(f"[BIOAGENTX] no positive marker genes present for {label}; skipped", flush=True)
        continue
    sc.tl.score_genes(adata, pos, score_name="_pos", random_state=ctx["seed"])
    score = adata.obs["_pos"].copy()
    if neg:
        sc.tl.score_genes(adata, neg, score_name="_neg", random_state=ctx["seed"])
        score = score - adata.obs["_neg"].clip(lower=0)  # negative markers only penalise, never boost
    adata.obs[f"score_{label}"] = score
    labels.append(label)
    score_cols.append(f"score_{label}")
adata.obs = adata.obs.drop(columns=[c for c in ("_pos", "_neg") if c in adata.obs])
if not labels:
    raise ValueError("none of the supplied marker sets overlap with the dataset genes")
table = adata.obs.groupby(cluster_key, observed=True)[score_cols].mean()
table.columns = labels
best = table.idxmax(axis=1)
ordered = np.sort(table.values, axis=1)
best_score = ordered[:, -1]
margin = ordered[:, -1] - ordered[:, -2] if len(labels) > 1 else ordered[:, -1]
confident = (best_score >= params["min_score"]) & (margin >= params["min_margin"])
final = best.where(confident, "unassigned")
adata.obs["cell_type_candidate"] = adata.obs[cluster_key].map(final).astype(str)
out = table.copy()
out["candidate_label"] = final
out["best_label"] = best
out["best_score"] = best_score
out["margin"] = margin
out.to_csv(ctx["results_dir"] / "cluster_annotation_candidates.csv")
print(f"[BIOAGENTX] annotation: {int((~confident).sum())} cluster(s) unassigned", flush=True)
''', {"markers": None, "panel": None, "cluster_key": "leiden", "min_score": 0.2, "min_margin": 0.1},
       ["leiden"], lambda p: ["cluster_annotation_candidates.csv"]),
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

# any-of groups: at least one parameter of each group must be supplied (no default exists)
REQUIRED_ANY = {"annotate_cell_types": (("markers", "panel"),)}


def missing_required(tool: str, params: dict) -> list[str]:
    """Parameter problems that make a step unusable: missing required groups, empty marker sets, forced-label thresholds."""
    out = [f"{tool} requires one of parameters {list(g)}" for g in REQUIRED_ANY.get(tool, ())
           if not any(params.get(k) not in (None, {}, []) for k in g)]
    if tool == "annotate_cell_types":
        markers = params.get("markers")
        if markers:
            pos = [(s.get("positive", []) if isinstance(s, dict) else s) for s in markers.values()] if isinstance(markers, dict) else []
            if not any(pos):
                out.append("annotate_cell_types: markers contain no positive marker genes (empty sets are not allowed; omit the step instead)")
        for k in ("min_score", "min_margin"):
            v, d = params.get(k), TOOLS[tool].defaults[k]
            if v is not None and v < d:
                out.append(f"annotate_cell_types: {k}={v} is below the minimum {d}; thresholds may be raised but not lowered to force labels")
    return out


def catalog_for_prompt() -> str:
    lines = []
    for t in TOOLS.values():
        need = [list(g) for g in REQUIRED_ANY.get(t.name, ())]
        lines.append(f"- {t.name}: {t.description} defaults={t.defaults} requires_earlier={list(t.requires)}"
                     + (f" MUST supply one of {need} (no default)" if need else ""))
    from .panels import PANELS
    lines.append("Curated marker panels usable as panel=<name> in annotate_cell_types: "
                 + "; ".join(f"{n}: {list(p)}" for n, p in PANELS.items()))
    return "\n".join(lines)
