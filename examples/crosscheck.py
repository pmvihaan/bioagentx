import sys, scanpy as sc, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
ref = sc.datasets.pbmc3k_processed()
mine = sc.read_h5ad(sys.argv[1] + r"\processed.h5ad")
shared = mine.obs_names.intersection(ref.obs_names)
print(pd.crosstab(mine.obs.loc[shared, "cell_type_candidate"], ref.obs.loc[shared, "louvain"]))