"""Plan repair: proposes a corrected WorkflowPlan after a fault. It edits the plan, never the code.

The result goes through the same validator as any plan, and extra guards stop it from simply repeating the failed
plan or dropping the core outputs.
"""
from __future__ import annotations

from ...benchmark.metrics import plan_signature
from ...schemas import RepairInput, WorkflowPlan
from ..base import LLMAgent, MalformedOutputError
from ..planning.agent import PROMPT as PLANNER_PROMPT
from ..planning.agent import validate_plan

CORE_OUTPUT_TOOLS = {"leiden", "umap", "rank_genes_groups", "plot_umap"}

PROMPT = PLANNER_PROMPT + """

You are now repairing a plan that failed. You receive the dataset profile, the previous plan (null if the earlier
answer was unusable), and the fault: its stage, kind, message, the failing step and an error excerpt. Return a complete
corrected plan that follows every rule above. Make the smallest change that fixes the fault. Keep the leiden, umap,
rank_genes_groups and plot_umap steps the previous plan had. You may drop annotate_cell_types if you cannot give valid
markers; list it in skipped_steps with the reason. Never lower min_score or min_margin. If previous_plan is null,
produce a fresh valid plan."""


class RepairRejected(MalformedOutputError):
    kind = "repair_rejected"


class PlanRepairAgent(LLMAgent[RepairInput, WorkflowPlan]):
    name = "repair"
    responsibility = "Propose a corrected plan after a failed run."
    input_model = RepairInput
    output_model = WorkflowPlan
    system_prompt = PROMPT

    def postprocess(self, out: WorkflowPlan, inp: RepairInput) -> WorkflowPlan:
        if inp.profile is None:
            raise RepairRejected("no dataset profile available to validate a repair")
        validate_plan(out, inp.profile, inp.task)
        prev = inp.previous_plan
        if prev is not None:
            if plan_signature(out) == plan_signature(prev):
                raise RepairRejected("the repaired plan is identical to the failed plan")
            lost = (CORE_OUTPUT_TOOLS & {s.tool for s in prev.steps}) - {s.tool for s in out.steps}
            if lost:
                raise RepairRejected(f"the repair drops core output steps: {sorted(lost)}")
        return out
