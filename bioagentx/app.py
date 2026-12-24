"""Builds a ready-to-run orchestrator from the agents and LLM settings."""
from __future__ import annotations

from typing import Callable

from .agents.coding import CodingAgent
from .agents.execution import ExecutionAgent
from .agents.planning import PlanningAgent
from .agents.reporting import ReportingAgent
from .agents.research import ResearchAgent
from .llm import LLMClient, LLMSettings, build_client
from .orchestrator import AgentRegistry, Orchestrator


def build_orchestrator(*, data_agent, execution_service, validation_agent, settings: LLMSettings | None = None,
                       client_factory: Callable[[str], LLMClient] | None = None,
                       results_root="results", max_comm_retries: int = 1) -> Orchestrator:
    """LLM clients come from `client_factory(agent_name)` (tests) or per-agent `settings` (production)."""
    if client_factory is None:
        if settings is None:
            raise ValueError("provide settings or client_factory")
        client_factory = lambda name: build_client(settings.for_agent(name))  # noqa: E731
    reg = AgentRegistry()
    reg.register(ResearchAgent(client_factory("research")), {"research"})
    reg.register(data_agent, {"data"})
    reg.register(PlanningAgent(client_factory("planning")), {"planning"})
    reg.register(CodingAgent(), {"coding"})
    reg.register(ExecutionAgent(execution_service), {"execution"})
    reg.register(validation_agent, {"validation"})
    reg.register(ReportingAgent(), {"reporting"})
    return Orchestrator(reg, results_root=results_root, max_comm_retries=max_comm_retries)
