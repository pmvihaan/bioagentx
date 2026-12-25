"""Plain-language guide (guide.md) for first-time users.

Built only from the recorded RunState plus static explanations (tools/plain.py). Numbers come from the run's own output;
LLM-written text is always labelled as such.
"""
from __future__ import annotations

import re

from ...schemas import RunState
from ...tools.catalog import TOOLS
from ...tools.plain import CHECK_HELP, ERROR_HELP, FILE_HELP, GLOSSARY, PARAM_HELP, STATE_HELP, STEP_HELP

AGENTS = [
    ("research", "Understand your question", "Read your question and wrote down the goal, the expected outputs and what information was missing."),
    ("data", "Inspect your data", "Opened the data file and measured it: size, labels, and what processing it has already had."),
    ("planning", "Choose the analysis steps", "Chose which steps to run, in what order, and which to skip. A rule-checker then verified the plan "
                                              "(order, prerequisites, data state) and would have rejected it if it broke a rule."),
    ("coding", "Write the script", "Turned the plan into a Python script (workflow.py) from pre-written, tested step templates. No AI writes this code."),
    ("execution", "Run the script", "Ran the script once on this computer and recorded the output, errors and timings."),
    ("validation", "Check the outputs", "Checked that the files exist and load, the numbers are valid, and the clusters and markers are consistent."),
    ("reporting", "Write the reports", "Compiled the technical report from the recorded results. Nothing in it is written by an AI except the planner's reasons."),
]

STATUS_TEXT = {"completed": "completed successfully", "failed": "did NOT finish successfully",
               "needs_input": "stopped because it needs more information from you", "running": "was still running", "pending": "did not start"}


def _facts(stdout: str) -> dict:
    f = {}
    if m := re.search(r"filtering: cells (\d+)->(\d+), genes (\d+)->(\d+)", stdout):
        f["filter"] = tuple(int(x) for x in m.groups())
    if m := re.search(r"highly variable genes: (\d+)", stdout):
        f["hvg"] = int(m.group(1))
    if m := re.search(r"leiden clusters: (\d+)", stdout):
        f["clusters"] = int(m.group(1))
    if m := re.search(r"annotation: (\d+) cluster\(s\) unassigned", stdout):
        f["unassigned"] = int(m.group(1))
    return f


def _table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in r) + " |" for r in rows]
    return "\n".join(out)


def _describe_file(name: str) -> str:
    if name in FILE_HELP:
        return FILE_HELP[name]
    if m := re.match(r"umap_(.+)\.png$", name):
        return f"UMAP picture with cells coloured by '{m.group(1)}'."
    return "Output file produced by the analysis."


def _params_text(step) -> list[str]:
    spec = TOOLS.get(step.tool)
    if spec is None:
        return []
    resolved = {**spec.defaults, **step.parameters}
    lines = []
    for k, v in resolved.items():
        if k == "markers":
            if v:
                lines.append(f"  - `markers`: {len(v)} cell-type marker sets supplied")
            continue
        if k == "panel":
            if v:
                lines.append(f"  - `panel` = {v}: a pre-written list of known marker genes for this tissue")
            continue
        changed = " (set by the planner, not the default)" if k in step.parameters and step.parameters[k] != spec.defaults.get(k) else ""
        lines.append(f"  - `{k}` = {v}: {PARAM_HELP.get(k, 'setting')}{changed}")
    return lines


def build_guide(state: RunState) -> str:
    ex, val, plan, prof, code = state.execution, state.validation, state.plan, state.profile, state.code
    facts = _facts(ex.stdout) if ex else {}
    outcome = STATUS_TEXT.get(state.status.value, state.status.value)
    L: list[str] = ["# Your analysis explained: a plain-language guide", ""]
    L += [f"> Generated automatically for run `{state.run_name or state.task_id}` (id {state.task_id}). It describes what **actually happened in this run**, using the recorded results. "
          "For the technical report see `report.md`; for the complete log see `run_state.json`.", ""]

    # 1. short version
    L += ["## 1. The short version", "", f"- **You asked:** {state.question}", f"- **Outcome:** the run {outcome}."]
    if prof:
        L.append(f"- **Your data:** {prof.n_obs} cells and {prof.n_vars} genes.")
    if "clusters" in facts:
        L.append(f"- **Main finding:** the cells fell into **{facts['clusters']} clusters** (groups of similar cells).")
    if "unassigned" in facts and "clusters" in facts:
        named = facts["clusters"] - facts["unassigned"]
        L.append(f"- **Names:** {named} of {facts['clusters']} clusters received a suggested cell-type name; {facts['unassigned']} were left 'unassigned'.")
    elif plan and any(s.tool == "annotate_cell_types" for s in plan.skipped_steps):
        L.append("- **Names:** no cell-type names were suggested (see section 6 for why).")
    if state.halt_reason:
        L.append(f"- **Why it stopped:** {state.halt_reason}.")
    L.append("- **Important:** the cluster names are suggestions to check, not confirmed biology.")
    L.append("")

    # 2. glossary
    L += ["## 2. Words you will see", ""] + [f"- **{t}:** {d}" for t, d in GLOSSARY] + [""]

    # 3. how the pipeline ran
    L += ["## 3. How the pipeline ran", "",
          "The system is a team of seven helpers that pass their results along in order. Each helper only sees what it needs, and each ran at most once.", ""]
    rows = []
    for name, title, desc in AGENTS:
        recs = [h for h in state.history if h.agent == name]
        status = state.stage_status.get(name, "not run")
        if recs:
            who = f"AI model ({recs[-1].model})" if recs[-1].model else "plain code"
            secs = sum(r.duration_s for r in recs)
            time = f"{secs:.1f} s" + (f", {len(recs)} attempts" if len(recs) > 1 else "")
        else:
            who, time = ("AI model" if name in ("research", "planning") else "plain code"), "-"
        rows.append((title, who, status, time, desc))
    L += [_table(["Stage", "Done by", "Result", "Time", "What it does"], rows), ""]
    L += ["AI models only do the two language-heavy jobs (understanding the question and choosing the steps). Everything that touches your data is "
          "ordinary, repeatable code.", ""]

    # 4. data
    L += ["## 4. What your data looked like", ""]
    if prof:
        L += [f"- Size: {prof.n_obs} cells x {prof.n_vars} genes.",
              f"- Processing state: {STATE_HELP.get(prof.expression_state, prof.expression_state)}"]
        if prof.has_raw:
            L.append("- A copy of the earlier (unscaled) values is stored with the data, which the marker analysis can use.")
        if prof.issues:
            L += ["- Things the system noticed:"] + [f"  - {i}" for i in prof.issues]
        else:
            L.append("- No data-quality problems were noticed.")
    else:
        L.append("The data was not inspected (the run stopped earlier).")
    L.append("")

    # 5. steps
    L += ["## 5. The analysis, step by step", ""]
    if plan:
        done = set(ex.completed_steps) if ex else set()
        for i, s in enumerate(plan.steps, 1):
            what, why = STEP_HELP.get(s.tool, (TOOLS[s.tool].description if s.tool in TOOLS else s.tool, ""))
            if ex is None:
                res = "not run"
            elif s.id in done:
                res = "completed"
            elif ex.failed_step == s.id:
                res = "FAILED here"
            else:
                res = "not reached"
            L += [f"**Step {i}: {s.tool.replace('_', ' ')}** (`{s.id}`, {res})", f"- What it does: {what}", f"- Why it matters: {why}"]
            L.append(f"- Planner's stated reason for this run (written by the AI, not verified): {s.rationale}")
            ptxt = _params_text(s)
            if ptxt:
                L += ["- Settings used:"] + ptxt
            fact = {"filter_cells_genes": (f"cells {facts['filter'][0]} to {facts['filter'][1]}, genes {facts['filter'][2]} to {facts['filter'][3]}"
                                           if "filter" in facts else None),
                    "highly_variable_genes": f"{facts['hvg']} genes selected" if "hvg" in facts else None,
                    "leiden": f"{facts['clusters']} clusters found" if "clusters" in facts else None,
                    "annotate_cell_types": f"{facts['unassigned']} cluster(s) left unassigned" if "unassigned" in facts else None}.get(s.tool)
            if fact and res == "completed":
                L.append(f"- Result in this run: {fact}")
            spec = TOOLS.get(s.tool)
            outs = spec.outputs({**spec.defaults, **s.parameters}) if spec else []
            if outs:
                L.append(f"- Files produced: {', '.join(f'`{o}`' for o in outs)}")
            L.append("")
    else:
        L += ["No plan was produced, so no analysis steps were chosen.", ""]

    # 6. skipped
    L += ["## 6. Steps that were deliberately not used", ""]
    if plan and plan.skipped_steps:
        L.append("Skipping a step is a decision, not an omission. The reasons below were written by the AI planner:")
        L += [f"- **{s.tool.replace('_', ' ')}**: {s.reason}" for s in plan.skipped_steps]
    else:
        L.append("None recorded.")
    L.append("")

    # 7. files
    L += ["## 7. What you got and how to open it", ""]
    files = list(ex.output_files) if ex else []
    rows = [(f"`{f}`", _describe_file(f)) for f in files]
    rows += [("`report.md`", "The technical report (methods, parameters, validation, limitations)."),
             ("`run_state.json`", "The complete log: every helper's input, output, timing and model."),
             ("`guide.md`", "This guide.")]
    L += [_table(["File", "What it is"], rows), "", "Everything is in the run folder; analysis outputs are in its `outputs` subfolder.", ""]

    # 8. reading results
    names = " ".join(files)
    L += ["## 8. How to read the results", ""]
    if "umap" in names:
        L.append("- **UMAP picture:** each dot is a cell; colours are clusters. Dots close together are similar. Separate blobs suggest distinct populations. "
                 "Do not read meaning into the exact distances or the blob shapes.")
    if "marker_genes.csv" in names:
        L.append("- **Marker genes:** for a cluster, sort by `scores` and look at the top genes with a positive `logfoldchanges` and a small `pvals_adj`. "
                 "Search those gene names in a resource such as the literature or CellMarker to see which cell type they point to.")
    if "cluster_annotation_candidates.csv" in names:
        L.append("- **Suggested names:** check each name against that cluster's top marker genes. A small `margin` means the call was close. "
                 "'unassigned' means the evidence was too weak, which is the honest answer.")
    L += ["- **Be careful:** clusters depend on the settings (especially resolution) and the seed. A different setting can merge or split groups.", ""]

    # 9. trust
    L += ["## 9. How far to trust it", ""]
    if val:
        c = {s: sum(1 for x in val.checks if x.status == s) for s in ("pass", "warn", "fail")}
        L.append(f"Automatic checks: **{c['pass']} passed, {c['warn']} warnings, {c['fail']} failed.**")
        rows = [(x.name.replace("_", " "), x.status.upper(), CHECK_HELP.get(x.name, ""), x.detail if x.status != "pass" else "") for x in val.checks]
        L += ["", _table(["Check", "Result", "What it means", "Detail"], rows), ""]
    else:
        L += ["The output checks did not run.", ""]
    L += ["Passing the checks means the files are sound and the numbers are valid. **It does not prove the biology is right.** To build confidence:",
          "- compare the top marker genes of each cluster with known markers for the cell types you expect;",
          "- compare with a reference or published labels for similar data if you have them;",
          "- rerun with another seed or resolution and see whether the main groups stay the same.", ""]
    if state.research and (state.research.limitations or state.research.missing_info):
        L += ["Limits noted for this run:"] + [f"- {x}" for x in dict.fromkeys(state.research.missing_info + state.research.limitations)] + [""]

    # 10. problems
    if state.errors or state.halt_reason:
        L += ["## 10. What went wrong and what to do", ""]
        for e in state.errors:
            L.append(f"- **{e.get('stage', '?')}** ({e.get('kind', 'error')}): {ERROR_HELP.get(e.get('kind'), 'An error occurred.')} Details: {e.get('message', '')}")
        if state.halt_reason:
            L.append(f"- **Needs your input:** {state.halt_reason}. Add the missing information to your question or use a supported data file, then rerun.")
        if ex and ex.status != "success":
            tail = "\n".join((ex.traceback or ex.stderr or "").strip().splitlines()[-4:])
            L += ["", f"The script stopped at step `{ex.failed_step or 'unknown'}`. Last lines of the error:", "", "```", tail, "```"]
        L.append("")

    if state.repairs:
        L += ["## Self-correction in this run", "",
              "The first attempt hit a problem, so the system asked an AI model for a corrected plan. The correction was checked by the "
              "same rules as any plan, then the analysis was rerun. It never writes code, only edits the plan.", ""]
        for r in state.repairs:
            L.append(f"- **Attempt {r.attempt}:** {ERROR_HELP.get(r.fault.kind, r.fault.kind)} Result: **{r.outcome.replace('_', ' ')}**."
                     + (f" Changes: {'; '.join(r.changes)}." if r.changes else "") + (f" Note: {r.note}" if r.note else ""))
        L += ["", "Files from failed attempts are kept in folders named `outputs_attempt1`, `outputs_attempt2`, and so on.", ""]

    # 11. reproduce
    L += ["## 11. Reproducing this run", ""]
    if code:
        L.append(f"- Command: `{code.execution_instructions}`")
        L.append(f"- Random seed: {code.seed} (same seed and same software give the same result).")
    if ex and ex.package_versions:
        L.append("- Software: " + ", ".join(f"{k} {v}" for k, v in ex.package_versions.items()))
    L.append("- The AI steps can vary slightly between runs even with the same question, so keep `run_state.json`, which records the exact plan that was used.")
    return "\n".join(L) + "\n"
