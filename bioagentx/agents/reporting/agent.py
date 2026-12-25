"""Reporting Agent: deterministic assembly of a report strictly from recorded run data.

Everything stated as a result comes from ExecutionResult / ValidationReport / plan; nothing is generated
by a model, so no result, statistic or figure can be invented.
"""
from __future__ import annotations

import hashlib

from ...schemas import Report, ReportInput, ReportSection
from ...tools.catalog import TOOLS
from ..base import BaseAgent

STANDARD_LIMITS = [
    "Computational validation checks file integrity and numerical sanity; it does not establish biological correctness.",
    "Cluster structure depends on parameters (e.g. Leiden resolution) and the random seed.",
]


def _bullets(items) -> str:
    items = [i for i in items if i]
    return "\n".join(f"- {i}" for i in items) if items else "_None recorded._"


class ReportingAgent(BaseAgent[ReportInput, Report]):
    name = "reporting"
    responsibility = "Produce a scientific report from actual execution and validation results."
    input_model = ReportInput
    output_model = Report

    def execute(self, inp: ReportInput) -> Report:
        ex, val = inp.execution, inp.validation
        if inp.halt_reason or inp.plan is None or inp.execution is None:
            status = "incomplete"
        elif ex.status != "success" or (val is not None and not val.passed):
            status = "failed"
        else:
            status = "success"
        sections = [
            self._objective(inp), self._dataset(inp), self._methods(inp), self._software(inp),
            self._parameters(inp), self._results(inp, status), self._figures(inp),
            self._validation(inp), self._interpretation(inp, status), *self._repairs(inp), self._limitations(inp),
            self._reproducibility(inp),
        ]
        return Report(status=status, sections=sections)

    # -- sections ---------------------------------------------------------
    def _objective(self, inp):
        body = f"**Question:** {inp.question}\n"
        if inp.task:
            body += f"\n**Objective:** {inp.task.objective}\n\n**Analysis type:** {inp.task.analysis_type}"
            if inp.task.missing_info:
                body += "\n\n**Information missing from the request:**\n" + _bullets(inp.task.missing_info)
        if inp.halt_reason:
            body += f"\n\n**Run halted:** {inp.halt_reason}"
        return ReportSection(title="Research objective", body=body)

    def _dataset(self, inp):
        p = inp.profile
        if p is None:
            return ReportSection(title="Dataset description", body="_Dataset was not inspected._")
        body = (f"- Cells (obs): {p.n_obs}\n- Genes (vars): {p.n_vars}\n- Expression state: {p.expression_state}\n"
                f"- obs columns: {', '.join(p.obs_columns) or '-'}\n- Layers: {', '.join(p.layers) or '-'}\n"
                f"- Duplicate obs/var ids: {p.duplicate_obs_ids}/{p.duplicate_var_ids}\n"
                f"\n**Data-quality issues recorded:**\n{_bullets(p.issues)}")
        return ReportSection(title="Dataset description", body=body)

    def _methods(self, inp):
        if inp.plan is None:
            return ReportSection(title="Methods", body="_No analysis plan was produced._")
        lines = []
        for i, s in enumerate(inp.plan.steps, 1):
            spec = TOOLS.get(s.tool)
            what = f"{spec.description} " if spec else ""
            lines.append(f"{i}. `{s.tool}` ({s.id}): {what}_Planner rationale (LLM-written, not verified): {s.rationale}_")
        if inp.plan.skipped_steps:
            lines.append("\n**Steps deliberately not applied:**\n" + _bullets(
                f"{s.tool}: {s.reason}" for s in inp.plan.skipped_steps))
        return ReportSection(title="Methods", body="\n".join(lines))

    def _software(self, inp):
        v = inp.execution.package_versions if inp.execution else {}
        body = "\n".join(f"- {k}: {val}" for k, val in sorted(v.items())) or "_Not recorded (no execution)._"
        return ReportSection(title="Software and versions", body=body)

    def _parameters(self, inp):
        if inp.plan is None:
            return ReportSection(title="Analysis parameters", body="_None._")
        body = "\n".join(f"- {s.id} `{s.tool}`: {s.parameters or 'catalog defaults'}" for s in inp.plan.steps)
        if inp.code:
            body += f"\n- random seed: {inp.code.seed}"
        return ReportSection(title="Analysis parameters", body=body)

    def _results(self, inp, status):
        ex = inp.execution
        if ex is None:
            return ReportSection(title="Results", body="**No results: the workflow was not executed.**")
        if ex.status != "success":
            tail = "\n".join((ex.traceback or ex.stderr or "").strip().splitlines()[-8:])
            body = (f"**No results: execution {ex.status}"
                    f"{f' at step {ex.failed_step}' if ex.failed_step else ''}.**\n\n"
                    f"Completed steps: {', '.join(ex.completed_steps) or 'none'}.\n\n```\n{tail}\n```")
            return ReportSection(title="Results", body=body)
        body = (f"Execution succeeded in {ex.duration_s:.1f} s. Steps completed: {', '.join(ex.completed_steps)}.\n\n"
                f"**Output files produced:**\n{_bullets(ex.output_files)}")
        return ReportSection(title="Results", body=body)

    def _figures(self, inp):
        figs = [f for f in (inp.execution.output_files if inp.execution else []) if f.lower().endswith((".png", ".svg", ".pdf"))]
        return ReportSection(title="Visualisations", body=_bullets(figs) if figs else "_No figures produced._")

    def _validation(self, inp):
        v = inp.validation
        if v is None:
            return ReportSection(title="Validation findings", body="_Validation did not run._")
        body = "\n".join(f"- [{c.status.upper()}] {c.name}: {c.detail}" for c in v.checks)
        if v.notes:
            body += "\n\n" + _bullets(v.notes)
        return ReportSection(title="Validation findings", body=body)

    def _interpretation(self, inp, status):
        if status != "success":
            return ReportSection(title="Interpretation and hypotheses",
                                 body="_Not provided: the analysis did not complete successfully._")
        files = inp.execution.output_files
        notes = []
        if any("cluster_annotation_candidates" in f for f in files):
            notes.append("Candidate cell-type labels in `cluster_annotation_candidates.csv` are marker-score "
                         "**hypotheses** and require confirmation against marker tables and literature.")
        if any("marker_genes" in f for f in files):
            notes.append("Marker genes in `marker_genes.csv` are statistical associations with clusters, "
                         "not proof of cell identity.")
        return ReportSection(title="Interpretation and hypotheses",
                             body=_bullets(notes) if notes else "_No interpretation generated automatically._")

    def _repairs(self, inp):
        if not inp.repairs:
            return []
        lines = []
        for r in inp.repairs:
            where = f"{r.fault.stage}" + (f", step {r.fault.step_id}" if r.fault.step_id else "")
            lines.append(f"- Attempt {r.attempt}: fault `{r.fault.kind}` ({where}): {r.fault.message}. Outcome: **{r.outcome}**."
                         + (f" Changes: {'; '.join(r.changes)}." if r.changes else "") + (f" Note: {r.note}" if r.note else ""))
        lines.append("\nA repair proposes a corrected plan, which passes the same rule checks as any plan. Files from failed attempts "
                     "are kept in `outputs_attempt<N>` folders.")
        return [ReportSection(title="Self-correction attempts", body="\n".join(lines))]

    def _limitations(self, inp):
        items = list(STANDARD_LIMITS)
        if inp.task:
            items += inp.task.limitations
        if inp.plan:
            items += inp.plan.limitations
        if inp.profile:
            items += inp.profile.issues
        return ReportSection(title="Limitations", body=_bullets(dict.fromkeys(items)))

    def _reproducibility(self, inp):
        if inp.code is None:
            return ReportSection(title="Reproducibility information", body="_No code generated._")
        sha = hashlib.sha256(inp.code.source.encode()).hexdigest()[:16]
        body = (f"- Script sha256 (first 16): `{sha}`\n- Seed: {inp.code.seed}\n"
                f"- Dependencies: {', '.join(inp.code.dependencies)}\n- Run: `{inp.code.execution_instructions}`\n"
                f"\n**Assumptions:**\n{_bullets(inp.code.assumptions)}")
        return ReportSection(title="Reproducibility information", body=body)
