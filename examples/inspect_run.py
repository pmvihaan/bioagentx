import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc

run = Path(sys.argv[1])
adata = sc.read_h5ad(run / "processed.h5ad")
markers = pd.read_csv(run / "marker_genes.csv")
ann = pd.read_csv(run / "cluster_annotation_candidates.csv", index_col=0)

print("== cluster sizes ==")
print(adata.obs["leiden"].value_counts().sort_index().to_string())

print("\n== top markers per cluster (padj<0.05, log2FC>0.5) ==")
for g, df in markers.groupby("group"):
    top = df[(df.pvals_adj < 0.05) & (df.logfoldchanges > 0.5)].sort_values("scores", ascending=False).head(8)
    print(f"cluster {g}: {', '.join(top['names'])}")

print("\n== candidate annotation scores (+ margin between best two) ==")
score_cols = [c for c in ann.columns if c != "candidate_label"]
top2 = ann[score_cols].apply(lambda r: r.nlargest(2).values, axis=1)
ann["margin"] = [a - b for a, b in top2]
print(ann.round(2).to_string())

canon = ["IL7R", "CD3D", "CD8A", "MS4A1", "CD79A", "CD14", "LYZ", "FCGR3A", "NKG7", "GNLY", "PPBP"]
canon = [g for g in canon if g in adata.raw.var_names]
sc.pl.dotplot(adata, canon, groupby="leiden", standard_scale="var", show=False)
plt.savefig(run / "canonical_dotplot.png", dpi=150, bbox_inches="tight")
print("\nsaved", run / "canonical_dotplot.png")