# BioAgentX

BioAgentX takes a plain-English question and a single-cell RNA-seq dataset (`.h5ad`) and produces a Scanpy analysis: a plan, a generated script, the results, a validation report and a write-up. A language model decides which steps to run; everything that touches the data is ordinary, tested code. Orchestration is a small custom engine, with no agent framework.

It is a research prototype. It has been tested on PBMC3k and one mouse dataset with two open models, and it is not meant for clinical use.

## How it works

```mermaid
flowchart TD
    A[Question + .h5ad file] --> B[Research: LLM]
    B -->|essential information missing| H[Stop: needs input]
    B --> C[Data inspection: code]
    C --> D[Planning: LLM + rule checks]
    D -->|plan breaks a rule| F
    D --> E[Code generation: templates]
    E --> G[Execution: subprocess]
    G -->|success| V[Validation: code]
    G -->|failure| F
    V --> F[Reporting: code]
    H --> F
    F --> O[report.md, guide.md, run_state.json, outputs/]
```

| Stage | What it does |
|---|---|
| Research | Turns the question into a goal, expected outputs, missing information and limitations |
| Data | Reads the file and works out whether it holds raw counts, normalised, log-normalised or scaled values, and flags quality problems |
| Planning | Chooses and orders analysis steps and skips the ones the data does not need. A rule checker rejects invalid plans instead of repairing them |
| Coding | Fills pre-written Scanpy templates, one function per step, with a fixed seed |
| Execution | Runs the script once and records output, errors, the failed step and package versions |
| Validation | Checks files, numeric values, clusters, marker tables and label consistency |
| Reporting | Writes the report and a plain-language guide from the recorded results only |

Agents pass typed objects through a shared run state. Each stage runs once, only API failures are retried, and every call is logged.

## Install

Python 3.10 or newer (developed on 3.12).

```bash
git clone https://github.com/pmvihaan/bioagentx.git
cd bioagentx
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -e ".[dev,bio]"
pytest
```

Copy `llm.example.yaml` to `llm.yaml`, set the model and endpoint, and export the key it names (any OpenAI-compatible API works):

```bash
set GROQ_API_KEY=<your key>     # macOS / Linux: export GROQ_API_KEY=<your key>
```

## Run

```bash
mkdir data
python -c "import scanpy as sc; sc.datasets.pbmc3k().write_h5ad('data/pbmc3k.h5ad')"
python examples/run_dataset.py data/pbmc3k.h5ad "Analyse this human PBMC single-cell RNA-seq dataset (10x Genomics, single sample), identify cell populations, generate UMAP visualisations and identify marker genes."
```

Add `--max-repairs 2` to let the system correct a failed plan: after an error it asks the model for a fixed plan (checked by the same rules), keeps the failed attempt's files in `outputs_attempt1`, and reruns. It edits the plan, never the code, and is off by default.

Each run gets a folder named `<dataset>_<data state>_run<NN>_<outcome>`, for example `pbmc3k_raw_run02_10-clusters`. Pass `--name` for a fixed name.

```
results/<run>/
  report.md        methods, parameters, validation, limitations
  guide.md         plain-language walkthrough for newcomers
  run_state.json   full log: inputs, outputs, timings, model and token use per agent
  outputs/         workflow.py, marker_genes.csv, UMAP images, label table, processed.h5ad
```

## Results so far

| Dataset | Reference labels | ARI | NMI | ARI between runs |
|---|---|---|---|---|
| PBMC3k raw, gpt-oss-20b, 5 seeds | Scanpy `louvain` (8 groups) | 0.64 | 0.80 | 0.90 |
| PBMC3k raw, qwen3.8-27b, 4 of 5 runs finished | same | 0.64 | 0.80 | 0.90 |
| Paul15 mouse bone marrow, 5 seeds | author clusters (19) | 0.34 | 0.58 | 0.70 |

- The five runs per row use seeds 0 to 4. The Qwen run lost one seed to an API rate limit.
- The model choice made no visible difference to clustering quality. The seed does.
- Cell-type labels from the curated PBMC panel agree with Scanpy's reference labels for about 94 to 95% of cells.
- The reference labels are themselves heuristic, so these numbers measure agreement, not accuracy. Paul15 is a continuous differentiation trajectory, so a low ARI is expected.

Terms: **ARI** (Adjusted Rand Index) compares two groupings of the same cells pair by pair: 1 is identical, 0 is no better than chance. **NMI** (Normalised Mutual Information) measures how much one grouping tells you about the other, from 0 to 1, and is more forgiving when the cluster counts differ. "ARI between runs" is stability across seeds. Full definitions are in every benchmark report.

`examples/run_benchmark.py` repeats a run over seeds and writes reports to `benchmarks/reports/`. `examples/run_fault_benchmark.py` breaks a known-good plan in 8 ways and reports how many faults are caught, how many are repaired, and whether a repaired run gives the same clusters as a clean one.

`benchmarks/PROTOCOL.md` describes how to compare against human analysts.

## Limitations

- The PBMC marker panel uses canonical markers and needs expert review. Cell-type names are hypotheses, and clusters without clear evidence stay `unassigned`.
- Only PBMC (human) has a built-in panel. For other species or tissues annotation is skipped.
- Execution is a subprocess with a timeout, not a sandbox.
- Input is `.h5ad` only. There is no batch correction or multi-sample integration.
- The planner can vary between runs. The plan actually used is saved in `run_state.json`.

## Future work

- Expert-reviewed marker panels for more tissues and species.
- Harder benchmarks (batch effects, finer cell types) and a comparison with human analysts.
- 10x matrix input and multi-sample integration.
- A sandboxed execution environment.
- Evaluating self-correction on more failure types and datasets.

## Data and credits

Examples use the 10x Genomics PBMC3k dataset (CC BY 4.0) and the Paul et al. 2015 mouse bone marrow dataset, both loaded through Scanpy. The analysis relies on Scanpy and AnnData.

## Licence

MIT, see `LICENSE`.
