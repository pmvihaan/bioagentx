# BioAgentX

A multi-agent system that turns a plain-english biology question and a single-cell RNA-seq dataset (`.h5ad`) into a planned, executed, validated and documented analysis. Orchestration is a small, custom Python engine: no LangGraph, LangChain, CrewAI or AutoGen.

> Status: working Phase 1 prototype. Verified end to end on PBMC3k (raw and already-processed) with a live LLM. Not yet validated beyond PBMC. The self-reflection / auto-correction phase is intentionally not implemented.

## How it works

```
question + .h5ad
   |
   v
Research (LLM) -> Data (code) -> Planning (LLM + rule checker) -> Coding (templates)
   -> Execution (subprocess) -> Validation (code) -> Reporting (code)
```

| Stage | Type | Role |
|---|---|---|
| Research | LLM | Structures the question: objective, expected outputs, missing information, limitations |
| Data | code | Inspects the file; infers whether data is raw, normalised, log-normalised or scaled; flags quality issues |
| Planning | LLM + validator | Chooses and orders steps; a deterministic validator rejects invalid plans (never repairs them) |
| Coding | code | Generates `workflow.py` from vetted Scanpy templates, one function per step |
| Execution | subprocess | Runs the script once; captures output, traceback, failed step, versions |
| Validation | code | Checks files, values, clusters, marker tables and label consistency |
| Reporting | code | Writes the report and a plain-language guide from recorded results only |

Design choices: agents exchange typed Pydantic objects and see only what they need; only communication failures are retried; malformed model output is an error, not a retry; no code is written by an LLM; no step is applied blindly (data state decides which steps run).

## Quick start

Requires Python 3.10+ (tested on 3.12).

```bash
git clone https://github.com/<your-username>/bioagentx.git
cd bioagentx
python -m venv .venv
# Windows (cmd):   .venv\Scripts\activate
# macOS / Linux:   source .venv/bin/activate
pip install -e ".[dev,bio]"
pytest                      # about 140 tests; the Scanpy ones take a minute or two
```

Configure an OpenAI-compatible LLM:

```bash
cp llm.example.yaml llm.yaml        # Windows: copy llm.example.yaml llm.yaml
# edit base_url and model in llm.yaml, then set the key for this session:
# Windows (cmd):   set GROQ_API_KEY=your_key
# macOS / Linux:   export GROQ_API_KEY=your_key
```

Run an analysis:

```bash
python -c "import scanpy as sc; sc.datasets.pbmc3k().write_h5ad('data/pbmc3k.h5ad')"   # create data/ first
python examples/run_dataset.py data/pbmc3k.h5ad "Analyse this human PBMC single-cell RNA-seq dataset (10x Genomics, single sample), identify cell populations, generate UMAP visualisations and identify marker genes."
```

## Outputs

Each run gets a folder named `<dataset>_<data state>_run<NN>_<outcome>`, for example `pbmc3k_raw_run02_8-clusters` or `pbmc3k_raw_run03_failed`. Use `--name my-run` for an exact name.

```
results/<run name>/
  report.md          technical report (methods, parameters, validation, limitations)
  guide.md           plain-language walkthrough for first-time users
  run_state.json     full log: every agent's input, output, timing, model, tokens
  outputs/           workflow.py, marker_genes.csv, umap_*.png, cluster_annotation_candidates.csv, processed.h5ad, ...
```

## Evidence so far

- Raw and processed PBMC3k run end to end with a live model.
- Cell-type labels agree with Scanpy's reference PBMC3k labels for about 94-95% of comparable cells (consistency with another heuristic pipeline, not ground truth).
- The data-state logic makes the planner skip normalisation, QC and scaling for already-processed data.

## Benchmarking robustness

```bash
python examples/run_benchmark.py data/paul15_mouse.h5ad "Analyse this mouse bone marrow myeloid progenitor dataset, identify cell populations and marker genes." --seeds 5 --truth-column paul15_clusters
```

Repeats the run over seeds and writes a table (ARI/NMI against reference labels, run-to-run stability, unassigned rate, plan variation, tokens) to `benchmarks/reports/`. By default the first run's plan is replayed so only the seed varies; add `--no-freeze` to call the LLM every time. See `benchmarks/PROTOCOL.md` for comparing against human analysts.

## Limitations

- The PBMC marker panel is curated from canonical markers and needs expert review before scientific use.
- Cell-type labels are heuristic hypotheses; clusters without clear evidence are left `unassigned`.
- `LocalRunner` is not a sandbox (separate process, minimal environment, timeout, optional memory limit on POSIX).
- No batch correction, multi-sample integration or non-`.h5ad` input yet.
- LLM planning can vary between runs; the exact plan is recorded in `run_state.json`.

## Roadmap

Benchmark against independent ground truth and human analysts; more species and tissue panels; hardened execution; shared contracts with a second developer; self-correction phase.

## Project layout

```
bioagentx/   llm/  agents/  orchestrator/  tools/  execution/  mocks/
tests/       unit/  integration/
examples/    run_dataset.py  inspect_run.py
```
