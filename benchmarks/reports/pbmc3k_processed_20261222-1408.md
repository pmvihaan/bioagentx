# Benchmark: pbmc3k_processed

Mode: plan frozen after the first run (seed effect only)

| Measure | Value |
|---|---|
| Runs / completed | 5 / 1 |
| Distinct plans | 1 |
| Clusters (min-max) | None-None |
| ARI vs truth (mean +/- sd) | n/a +/- n/a |
| NMI vs truth (mean +/- sd) | n/a +/- n/a |
| ARI between runs (mean / min) | n/a / n/a |
| Cells left unassigned (mean +/- sd) | 0.000 +/- 0.000 |
| Mean run time (s) | 22.6 |
| Total LLM tokens | 20932 |

| Seed | Status | Run | Clusters | ARI truth | NMI truth | Unassigned | Time (s) |
|---|---|---|---|---|---|---|---|
| 0 | failed | pbmc3k-processed_scaled_run01_failed | - | n/a | n/a | n/a | 4.1 |
| 1 | failed | pbmc3k-processed_scaled_run02_failed | - | n/a | n/a | n/a | 12.4 |
| 2 | failed | pbmc3k-processed_scaled_run03_failed | - | n/a | n/a | n/a | 19.6 |
| 3 | failed | pbmc3k-processed_scaled_run04_failed | - | n/a | n/a | n/a | 32.4 |
| 4 | completed | pbmc3k-processed_scaled_run05 | - | n/a | n/a | 0.000 | 44.6 |

How to read: ARI/NMI of 1 means identical partitions; ARI between runs near 1 means stable results. Truth labels are a
reference partition from the dataset authors, not an absolute ground truth. Distinct plans above 1 means the LLM planner
chose different workflows across runs.
