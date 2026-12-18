"""Handoff rules: each agent receives only the typed slice of state its stage declares."""
from __future__ import annotations

from pydantic import BaseModel

from ..schemas import RunState


class StageInputError(Exception):
    """Required upstream data is missing from RunState."""


def require(state: RunState, *fields: str) -> None:
    missing = [f for f in fields if getattr(state, f) in (None, "")]
    if missing:
        raise StageInputError(f"missing upstream data in RunState: {', '.join(missing)}")


def build_input(stage, state: RunState) -> BaseModel:
    return stage.build_input(state)
