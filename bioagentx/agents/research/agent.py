from __future__ import annotations

from ...schemas import ResearchRequest, ResearchTask
from ..base import LLMAgent

PROMPT = """You are the Research Agent of a bioinformatics system. Convert the user's biological research
question into a structured task: biological objective, analysis type, dataset requirements, expected outputs,
candidate statistical/ML methods, missing information, and limitations.
Rules: never invent dataset characteristics, species, tissue, conditions or biological results. Anything not
stated by the user goes in missing_info. blocking_missing_info must be EMPTY unless the request cannot be turned
into any analysis at all (for example the question is empty or unintelligible, or no objective can be
identified). Absent species, batch or donor metadata, existing annotations, or tissue details are NOT blocking:
list them in missing_info and in limitations instead. The dataset path is supplied separately; do not treat it
as missing. Set species and tissue ONLY if the user explicitly stated them, otherwise null.
Keep entries short."""


class ResearchAgent(LLMAgent[ResearchRequest, ResearchTask]):
    name = "research"
    responsibility = "Turn a natural-language biological question into a structured ResearchTask."
    input_model = ResearchRequest
    output_model = ResearchTask
    system_prompt = PROMPT

    def postprocess(self, out: ResearchTask, inp: ResearchRequest) -> ResearchTask:
        # Deterministic guard: a run without a dataset path can never proceed.
        if not inp.dataset_path and not any("dataset" in b.lower() for b in out.blocking_missing_info):
            out.blocking_missing_info.append("dataset path was not provided")
        return out
