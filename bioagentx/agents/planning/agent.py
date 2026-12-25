from __future__ import annotations

import re

from ...schemas import DatasetProfile, PlanInput, ResearchTask, WorkflowPlan
from ...tools.catalog import TOOLS, catalog_for_prompt, missing_required
from ...tools.panels import PANEL_META, PANELS
from ..base import LLMAgent, MalformedOutputError

PROMPT = f"""You are the Pipeline Planning Agent for single-cell RNA-seq and conventional ML analysis.
Design an ordered workflow from the research task and dataset profile. Use ONLY these tools:
{catalog_for_prompt()}
Rules: do not include steps the dataset or objective does not justify (put them in skipped_steps with a reason);
account for the dataset's existing preprocessing (expression_state): never normalise or log-transform data that
already is; if expression_state is 'scaled', X holds z-scores, so do not normalise, log-transform, scale, select HVGs, run QC or filter; give every step a short rationale, depends_on (earlier step ids), and expected_outputs;
load_anndata must be first; step ids are short identifiers like s1, s2. Results already present in the dataset (obsm, obsp, obs columns, e.g. an existing UMAP, neighbour graph or cluster labels) may be reused instead of recomputed, but every output the research task expects (e.g. marker genes, UMAP figures, labels) must have a producing step. Put validation_requirements and
limitations in the plan. Do not invent dataset properties absent from the profile. Use ONLY parameter names
listed in each tool's defaults, and override a default only with a stated reason in the rationale. The dataset
path is supplied at run time: never add path or filename parameters (load_anndata accepts only make_unique).
For annotate_cell_types prefer panel=<curated panel name> only when its species AND tissue match the task (panels are species-specific); otherwise
supply markers as {{"label": {{"positive": ["GENE1"], "negative": ["GENE2"]}}}} using canonical gene symbols
for the stated species and tissue; if neither is possible, omit the step and list it in skipped_steps. The column 'leiden' exists only if your plan runs a leiden step. If the dataset already has a cluster column (see obs_columns, e.g. 'louvain') and you do not run leiden, set cluster_key (annotate_cell_types), groupby (rank_genes_groups) and color (plot_umap) to that existing column. plot_umap color must be an existing obs column or one this plan creates (leiden, cell_type_candidate); gene names are not supported. Never supply empty marker lists, and never lower min_score or min_margin to force labels: leaving clusters 'unassigned' is the correct outcome."""

_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


class PlanValidationError(MalformedOutputError):
    kind = "plan_invalid"


_SPECIES = {"human": {"human", "homo sapiens", "h. sapiens"}, "mouse": {"mouse", "mus musculus", "murine", "m. musculus"}}


def _species_key(text: str | None) -> str | None:
    t = (text or "").strip().lower()
    return next((k for k, names in _SPECIES.items() if t in names), None)


def validate_plan(plan: WorkflowPlan, profile: DatasetProfile, task: ResearchTask | None = None) -> None:
    """Deterministic scientific/structural checks. Rejects; never repairs."""
    errs: list[str] = []
    if not plan.steps:
        raise PlanValidationError("plan has no steps")
    seen: list[str] = []
    tools_before: list[str] = []
    # results already present in the dataset can satisfy prerequisites
    provided = {t for t, ok in (("pca", "X_pca" in profile.obsm_keys), ("neighbors", "connectivities" in profile.obsp_keys),
                                ("umap", "X_umap" in profile.obsm_keys), ("leiden", "leiden" in profile.obs_columns)) if ok}
    for i, step in enumerate(plan.steps):
        if not _ID.match(step.id):
            errs.append(f"step id {step.id!r} is not a valid identifier")
        if step.id in seen:
            errs.append(f"duplicate step id {step.id}")
        spec = TOOLS.get(step.tool)
        if spec is None:
            errs.append(f"{step.id}: unknown tool {step.tool!r}")
            seen.append(step.id)
            continue
        unknown = set(step.parameters) - set(spec.defaults)
        if unknown:
            errs.append(f"{step.id}: unsupported parameter(s) {sorted(unknown)} for {step.tool}; "
                        f"allowed: {sorted(spec.defaults)}")
        errs += [f"{step.id}: {m}" for m in missing_required(step.tool, step.parameters)]
        if step.tool == "annotate_cell_types":
            pn = step.parameters.get("panel")
            if pn and pn not in PANELS:
                errs.append(f"{step.id}: unknown panel {pn!r}; available: {sorted(PANELS)}")
            elif pn and task is not None:
                want, have = _species_key(PANEL_META[pn]["species"]), _species_key(task.species)
                if have and want != have:
                    errs.append(f"{step.id}: panel {pn!r} is for {PANEL_META[pn]['species']} but the stated species is "
                                f"{task.species!r}; supply markers for the correct species or omit annotation")
        for dep in step.depends_on:
            if dep not in seen:
                errs.append(f"{step.id}: depends_on {dep!r} is not an earlier step")
        for req in spec.requires:
            if step.tool == "annotate_cell_types" and req == "leiden":
                continue  # handled below: any existing cluster column may be used
            if req not in tools_before and req not in provided:
                errs.append(f"{step.id}: {step.tool} requires {req} earlier in the plan "
                            f"(or already present in the dataset)")
        if step.tool == "annotate_cell_types":
            ck = step.parameters.get("cluster_key", "leiden")
            if ck == "leiden":
                if "leiden" not in tools_before and "leiden" not in provided:
                    errs.append(f"{step.id}: annotate_cell_types needs cluster column 'leiden' (run leiden or set cluster_key)")
            elif ck not in profile.obs_columns:
                errs.append(f"{step.id}: cluster_key {ck!r} not in dataset obs columns")
        if step.tool == "plot_umap":
            allowed = set(profile.obs_columns)
            if "leiden" in tools_before:
                allowed.add("leiden")
            if "annotate_cell_types" in tools_before:
                allowed.add("cell_type_candidate")
            if "qc_metrics" in tools_before:
                allowed |= {"n_genes_by_counts", "total_counts", "pct_counts_mt"}
            missing = [k for k in step.parameters.get("color", ["leiden"]) if k not in allowed]
            if missing:
                errs.append(f"{step.id}: cannot colour by {missing}; available columns: {sorted(allowed)}")
        if i == 0 and step.tool != "load_anndata":
            errs.append("first step must be load_anndata")
        if step.tool == "filter_cells_genes" and step.parameters.get("max_pct_mt") is not None \
                and "qc_metrics" not in tools_before:
            errs.append(f"{step.id}: max_pct_mt filtering requires qc_metrics earlier")
        if step.tool == "rank_genes_groups":
            gb = step.parameters.get("groupby", "leiden")
            if gb == "leiden" and "leiden" not in tools_before and "leiden" not in provided:
                errs.append(f"{step.id}: groupby 'leiden' requires leiden earlier")
            elif gb != "leiden" and gb not in profile.obs_columns:
                errs.append(f"{step.id}: groupby {gb!r} not in dataset obs columns")
        if step.tool == "qc_metrics" and profile.expression_state in ("normalized", "log_normalized"):
            errs.append(f"{step.id}: qc_metrics needs raw counts but dataset is {profile.expression_state}")
        seen.append(step.id)
        tools_before.append(step.tool)

    state = profile.expression_state
    has = lambda t: t in tools_before  # noqa: E731
    if state in ("normalized", "log_normalized") and has("normalize_total"):
        errs.append(f"dataset is already {state}; normalize_total would double-normalise")
    if state == "log_normalized" and has("log1p"):
        errs.append("dataset is already log-normalised; log1p would double-transform")
    if state == "scaled":
        banned = [t for t in ("normalize_total", "log1p", "scale", "highly_variable_genes", "qc_metrics",
                              "filter_cells_genes") if has(t)]
        if banned:
            errs.append(f"dataset X is already scaled (z-scores); {banned} need counts or log-normalised values")
    if state == "raw_counts" and (has("highly_variable_genes") or has("pca")):
        if not (has("normalize_total") and has("log1p")):
            errs.append("raw counts must be normalize_total + log1p before HVG/PCA")
        elif tools_before.index("normalize_total") > min(
                tools_before.index(t) for t in ("highly_variable_genes", "pca") if has(t)):
            errs.append("normalisation must precede HVG selection/PCA")
    if errs:
        raise PlanValidationError("; ".join(errs))


class PlanningAgent(LLMAgent[PlanInput, WorkflowPlan]):
    name = "planning"
    responsibility = "Design a justified, prerequisite-consistent analysis workflow."
    input_model = PlanInput
    output_model = WorkflowPlan
    system_prompt = PROMPT

    def postprocess(self, out: WorkflowPlan, inp: PlanInput) -> WorkflowPlan:
        try:
            validate_plan(out, inp.profile, inp.task)
        except PlanValidationError as exc:
            exc.detail = {"plan": out.model_dump(mode="json")}
            raise
        return out
