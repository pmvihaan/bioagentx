"""Plain-English explanations used by the beginner guide (guide.md). Static text only; no results."""

STEP_HELP = {
    "load_anndata": ("Opens your data file. An .h5ad file is a table of cells (rows) by genes (columns) plus labels about each.",
                     "Every later step starts from this table."),
    "qc_metrics": ("Measures the quality of each cell: how many genes it shows, how much RNA was captured, and what share comes from "
                   "mitochondrial genes (a high share often marks stressed or dying cells). Saves a quality plot.",
                   "Poor-quality cells can create fake groups, so you need to see them before deciding what to remove."),
    "filter_cells_genes": ("Removes cells with too few detected genes (often empty droplets or damaged cells) and genes seen in almost no cells.",
                           "Removes noise so that real differences between cells stand out."),
    "normalize_total": ("Scales every cell to the same total amount of RNA. Cells differ in how much RNA was captured, which is a technical effect.",
                        "Without it, cells would look different just because of capture efficiency."),
    "log1p": ("Applies a logarithm, which squashes very large values.", "Stops a handful of very highly expressed genes from dominating."),
    "highly_variable_genes": ("Picks the genes that vary the most between cells. These carry most of the information about cell types.",
                              "Most genes are flat or noisy; keeping the informative ones makes the analysis sharper and faster."),
    "scale": ("Rescales each gene so every gene has the same spread. (The unscaled values are kept for marker analysis.)",
              "Stops high-expression genes from outweighing low-expression ones."),
    "pca": ("Summarises thousands of genes into a few dozen main patterns of variation (principal components).",
            "Reduces noise and makes the next steps fast."),
    "neighbors": ("For every cell, finds the most similar cells and joins them into a similarity network.",
                  "Clustering and the UMAP picture are both built on this network."),
    "umap": ("Flattens the similarity network into a 2D picture where similar cells sit close together.",
             "Gives you something you can look at. It is for viewing only: distances on the picture are not exact."),
    "leiden": ("Groups cells into clusters of mutually similar cells. Each cluster is a candidate cell population.",
               "This is the step that answers 'which groups of cells are in my data?'"),
    "rank_genes_groups": ("For each cluster, finds the genes that are higher in that cluster than in all other cells (marker genes), "
                          "using a statistical test.",
                          "Marker genes are how you work out what a cluster actually is."),
    "annotate_cell_types": ("Suggests a cell-type name for each cluster by scoring known marker genes. Clusters without clear evidence are "
                            "left 'unassigned'.",
                            "Gives clusters readable names. The names are hypotheses to check, not facts."),
    "plot_umap": ("Saves the UMAP picture with cells coloured by cluster (or label).", "Lets you see the groups."),
    "save_adata": ("Saves everything that was computed into a new .h5ad file.", "You can reopen it later in Scanpy without redoing the work."),
}

PARAM_HELP = {
    "make_unique": "make duplicate cell or gene names unique",
    "mt_prefix": "gene-name prefix that marks mitochondrial genes",
    "min_genes": "minimum genes a cell must show to be kept",
    "min_cells": "minimum cells a gene must appear in to be kept",
    "max_genes": "maximum genes per cell (to drop likely doublets)",
    "max_pct_mt": "maximum % mitochondrial RNA allowed per cell",
    "target_sum": "total RNA each cell is scaled to",
    "n_top_genes": "how many variable genes to keep",
    "flavor": "method used to pick variable genes",
    "max_value": "cap on scaled values, to limit outliers",
    "n_comps": "number of principal components computed",
    "n_neighbors": "how many neighbours each cell is linked to",
    "n_pcs": "how many principal components the network uses",
    "resolution": "clustering detail (higher gives more, smaller clusters)",
    "groupby": "which grouping the marker genes are computed for",
    "method": "statistical test used",
    "n_genes": "how many top genes are stored per cluster",
    "cluster_key": "which column holds the cluster labels",
    "min_score": "minimum marker score needed to name a cluster",
    "min_margin": "minimum lead over the second-best name",
    "color": "what the picture is coloured by",
    "filename": "name of the saved file",
}

STATE_HELP = {
    "raw_counts": "raw counts: whole-number tallies of RNA detected per gene per cell. These need cleaning and normalising before analysis.",
    "normalized": "normalised: counts already scaled per cell, but not yet log-transformed.",
    "log_normalized": "log-normalised: already scaled per cell and log-transformed, so the cleaning steps are done.",
    "scaled": "scaled: each gene has been rescaled (z-scores). The earlier cleaning steps are done and must not be repeated.",
    "unknown": "unknown: the system could not tell what processing has been applied, so it avoided assuming.",
}

GLOSSARY = [
    ("Cell / gene", "Each row of the data is one cell; each column is one gene. A number says how much of that gene's RNA was detected in that cell."),
    ("Expression", "How active a gene is in a cell, measured by how much of its RNA was detected."),
    (".h5ad / AnnData", "The file format (and Python object) that holds the cell-by-gene table plus labels and results."),
    ("Normalisation", "Adjusting for technical differences so cells can be compared fairly."),
    ("Cluster", "A group of cells with similar gene activity, a candidate cell population."),
    ("UMAP", "A 2D picture of the cells. Close points are similar. Use it to look, not to measure."),
    ("Marker gene", "A gene that is clearly higher in one cluster than in the others."),
    ("Annotation", "Naming a cluster as a cell type, here from marker scores. Treat as a hypothesis."),
    ("Seed", "A number that fixes the random choices, so rerunning gives the same result."),
    ("Leiden / Louvain", "Two clustering methods that group cells by how strongly they connect in the similarity network. Leiden is the newer, more reliable one."),
    ("Resolution", "A clustering setting: higher values give more, smaller clusters."),
    ("PCA (principal component analysis)", "Summarises thousands of genes into a few dozen main patterns of variation."),
    ("HVG (highly variable genes)", "The genes that differ most between cells; they carry most of the information about cell types."),
    ("QC (quality control) and mitochondrial genes", "Checks on each cell's quality. A high share of mitochondrial RNA often marks stressed or dying cells."),
    ("Log fold change", "How many times higher a gene is in a cluster than elsewhere, on a log2 scale: 1 means twice as high, 2 means four times."),
    ("Adjusted p-value", "How likely a difference this large is by chance, corrected for testing thousands of genes. Smaller is stronger; below 0.05 is the usual cut-off."),
    ("Margin and unassigned", "Margin is how far the best cell-type guess leads the runner-up. If the lead or the score is too small, the cluster is left 'unassigned'."),
    ("Batch effect", "Differences between samples caused by how they were processed (date, kit, lab), not by biology."),
    ("Doublet", "Two cells captured in one droplet, which can look like a made-up hybrid cell type."),
]

CHECK_HELP = {
    "expected_outputs_present": "All the files the plan promised were created and are not empty.",
    "all_plan_steps_completed": "Every planned step ran to the end.",
    "run_metadata": "The settings and software versions were saved.",
    "processed_object_loadable": "The saved result file can be reopened.",
    "dimensions": "The number of cells and genes is sensible (nothing grew, not too many cells lost).",
    "finite_values": "There are no broken numbers (NaN or infinity) in the data.",
    "embeddings": "The PCA and UMAP coordinates exist and have the right shape.",
    "clustering": "More than one cluster was found, and tiny clusters are flagged.",
    "marker_table": "Every cluster has a marker-gene table with significant genes.",
    "annotation_table": "Every cluster received a name (or was explicitly left unassigned).",
    "label_marker_consistency": "The names do not contradict the marker genes (an advisory check, not proof).",
    "processed_object": "A saved result file was expected.",
}

ERROR_HELP = {
    "plan_invalid": "The AI's plan broke a safety rule, so the run stopped before any code was written. Nothing was run on your data.",
    "malformed_output": "The AI answered in a format the system could not use. Nothing downstream was run.",
    "llm_transport": "The AI service could not be reached (network, rate limit or server problem), even after retrying.",
    "llm_error": "The AI service rejected the request. Check the API key, model name and base URL in llm.yaml.",
    "code_generation": "The plan asked for something the pre-written templates do not support, so no script was created.",
    "execution_failure": "The analysis script crashed part-way. Earlier steps completed; see the failed step below.",
    "execution_timeout": "The analysis script ran out of time and was stopped.",
    "validation_failed": "The analysis ran, but at least one quality check failed. Treat the results as unreliable until resolved.",
    "missing_input": "A required piece of information from an earlier stage was missing.",
    "dataset_not_found": "The data file could not be found. Check the path.",
    "dataset_unsupported": "The file type is not supported. Use an .h5ad file.",
    "dataset_unreadable": "The data file exists but could not be read; it may be corrupt.",
}

FILE_HELP = {
    "workflow.py": "The exact Python script that was run. You can read it or rerun it.",
    "run_metadata.json": "The settings and software versions used, so the run can be reproduced.",
    "marker_genes.csv": "Marker genes for each cluster. Open in Excel. Columns: group (cluster), names (gene), scores (higher means more specific), "
                        "logfoldchanges (how many times higher, on a log2 scale), pvals_adj (significance, smaller is stronger).",
    "cluster_annotation_candidates.csv": "Suggested cell-type name for each cluster, with the evidence: a score per cell type, the best guess, "
                                         "its score, and the margin over the runner-up. 'unassigned' means the evidence was too weak.",
    "processed.h5ad": "Your data after analysis, with clusters, embeddings and labels added. Reopen it in Scanpy.",
    "qc_violin.png": "Quality plot: genes per cell, RNA counts per cell and % mitochondrial RNA.",
}
