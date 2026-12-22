# Human-comparison protocol (short)

Goal: compare BioAgentX with the spread between human analysts, not with a single "correct" analysis.

1. Pick 5 or more datasets with independent reference labels (FACS-sorted or author-annotated), including one non-PBMC tissue and one mouse dataset. Do not tune panels or prompts on them.
2. Give 2 or 3 analysts the same written objective and dataset. Time-box the work and record their parameters, labels and decisions.
3. Compute ARI and NMI against the reference for every analyst and for BioAgentX (`examples/run_benchmark.py --truth-column ...`).
4. Compute ARI between analysts, and between BioAgentX seeds, to compare stability.
5. Have an expert score the workflows blind (right steps applied or skipped, sensible thresholds, honest report), without knowing which is the agent.
6. Fix metrics and thresholds before running, and report means with spread.
