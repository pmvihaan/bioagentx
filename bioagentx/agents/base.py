"""BaseAgent: typed input/output, uniform error handling, timing, usage logging."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from ..llm.client import LLMClient, LLMError, LLMTransportError
from ..schemas import AgentCallRecord, utcnow

In = TypeVar("In", bound=BaseModel)
Out = TypeVar("Out", bound=BaseModel)


class AgentError(Exception):
    kind = "agent_error"
    detail: dict | None = None

    def __init__(self, message: str, *, kind: str | None = None):
        super().__init__(message)
        if kind:
            self.kind = kind


class InvalidInputError(AgentError):
    kind = "invalid_input"


class MalformedOutputError(AgentError):
    kind = "malformed_output"


@dataclass
class AgentResult(Generic[Out]):
    output: Out | None
    record: AgentCallRecord

    @property
    def ok(self) -> bool:
        return self.output is not None


class BaseAgent(Generic[In, Out]):
    name: ClassVar[str]
    responsibility: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]

    def execute(self, inp: In) -> Out:  # pragma: no cover - abstract
        raise NotImplementedError

    # hooks for LLM-backed agents
    def provider_model(self) -> tuple[str | None, str | None]:
        return None, None

    def usage(self) -> dict[str, int]:
        return {}

    def _reset_usage(self) -> None:
        pass

    def run(self, inp: In, *, stage: str | None = None, attempt: int = 1) -> AgentResult[Out]:
        started, t0 = utcnow(), time.monotonic()
        output, error = None, None
        self._reset_usage()
        try:
            if not isinstance(inp, self.input_model):
                raise InvalidInputError(
                    f"{self.name} expects {self.input_model.__name__}, got {type(inp).__name__}"
                )
            output = self.execute(inp)
            if not isinstance(output, self.output_model):
                raise MalformedOutputError(
                    f"{self.name} produced {type(output).__name__}, expected {self.output_model.__name__}"
                )
        except AgentError as exc:
            output, error = None, {"kind": exc.kind, "message": str(exc)}
            if exc.detail:
                error["detail"] = exc.detail
        except Exception as exc:  # unexpected defect inside an agent: record, never crash the run
            output, error = None, {"kind": "unexpected", "message": f"{type(exc).__name__}: {exc}"}
        provider, model = self.provider_model()
        record = AgentCallRecord(
            agent=self.name, stage=stage, attempt=attempt,
            status="success" if error is None else "error",
            started_at=started, duration_s=time.monotonic() - t0,
            input=_dump(inp), output=_dump(output), error=error,
            provider=provider, model=model, usage=self.usage(),
        )
        return AgentResult(output=output, record=record)


def _dump(obj: Any) -> dict | None:
    return obj.model_dump(mode="json") if isinstance(obj, BaseModel) else None


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str) -> dict:
    """Extract a single JSON object from model text (tolerates code fences / surrounding prose)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)   # reasoning models may prefix their thoughts
    cleaned = _FENCE.sub("", text.strip())
    try:
        data = json.loads(cleaned)
    except ValueError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise MalformedOutputError("model output contains no JSON object")
        try:
            data = json.loads(cleaned[start : end + 1])
        except ValueError as exc:
            raise MalformedOutputError(f"model output is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise MalformedOutputError("model output JSON is not an object")
    return data


class LLMAgent(BaseAgent[In, Out]):
    """Agent whose execute() is one structured LLM call. No correction loop: malformed output is an error."""

    system_prompt: ClassVar[str]

    def __init__(self, client: LLMClient):
        self.client = client
        self._usage: dict[str, int] = {}

    def build_user_message(self, inp: In) -> str:
        return inp.model_dump_json(indent=2)

    def postprocess(self, out: Out, inp: In) -> Out:
        return out

    def provider_model(self):
        return self.client.provider, self.client.model

    def usage(self):
        return dict(self._usage)

    def _reset_usage(self):
        self._usage = {}

    def execute(self, inp: In) -> Out:
        schema = json.dumps(self.output_model.model_json_schema())
        messages = [
            {"role": "system", "content": f"{self.system_prompt}\n\nRespond with ONE JSON object "
                                          f"matching this JSON schema, and nothing else:\n{schema}"},
            {"role": "user", "content": self.build_user_message(inp)},
        ]
        try:
            resp = self.client.complete(messages, json_mode=True)
        except LLMTransportError as exc:
            if exc.status == 400 and "json_validate_failed" in str(exc):
                raise MalformedOutputError("the provider rejected the model's output as invalid JSON") from exc
            raise AgentError(str(exc), kind="llm_transport" if exc.retryable else "llm_error") from exc
        except LLMError as exc:
            raise AgentError(str(exc), kind="llm_error") from exc
        for key, val in (("prompt_tokens", resp.prompt_tokens), ("completion_tokens", resp.completion_tokens)):
            if val is not None:
                self._usage[key] = self._usage.get(key, 0) + val
        data = parse_json_object(resp.content)
        try:
            out = self.output_model.model_validate(data)
        except ValidationError as exc:
            raise MalformedOutputError(f"output failed schema validation: {exc.error_count()} error(s): "
                                       f"{exc.errors()[0]['loc']} {exc.errors()[0]['msg']}") from exc
        return self.postprocess(out, inp)
