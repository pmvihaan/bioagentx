from __future__ import annotations

from ..agents.base import BaseAgent


class AgentRegistry:
    """Name -> agent, with declared capabilities for routing."""

    def __init__(self):
        self._agents: dict[str, BaseAgent] = {}
        self._caps: dict[str, set[str]] = {}

    def register(self, agent: BaseAgent, capabilities: set[str] | None = None) -> None:
        if agent.name in self._agents:
            raise ValueError(f"agent {agent.name!r} already registered")
        self._agents[agent.name] = agent
        self._caps[agent.name] = set(capabilities or {agent.name})

    def has(self, name: str) -> bool:
        return name in self._agents

    def get(self, name: str) -> BaseAgent:
        try:
            return self._agents[name]
        except KeyError:
            raise KeyError(f"no agent registered under {name!r}") from None

    def route(self, capability: str) -> BaseAgent:
        for name, caps in self._caps.items():
            if capability in caps:
                return self._agents[name]
        raise KeyError(f"no agent provides capability {capability!r}")

    def describe(self) -> dict[str, str]:
        return {n: a.responsibility for n, a in self._agents.items()}
