import sys
from pathlib import Path

import pandas as pd
import scanpy as sc

run = Path(sys.argv[1])
clusters = sys.argv[2:] or ["3", "5", "9"]

a = sc.read_h5ad(run / "processed.h5ad")
genes = [g for g in ["CD3D", "CD3E", "CD8A", "CD8B", "NKG7", "GNLY", "MS4A1", "MKI67", "TOP2A"]
         if g in a.raw.var_names]
m = a.raw[:, genes].X
m = m.toarray() if hasattr(m, "toarray") else m

df = pd.DataFrame(m, columns=genes)
df["leiden"] = a.obs["leiden"].astype(str).values
print(df.groupby("leiden").mean().round(2).loc[clusters].to_string())