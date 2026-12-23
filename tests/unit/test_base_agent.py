import json

import pytest
from pydantic import BaseModel

from bioagentx.agents.base import AgentError, BaseAgent, LLMAgent, parse_json_object, MalformedOutputError
from bioagentx.llm import FakeLLMClient, LLMTransportError


class In(BaseModel):
    x: int


class Out(BaseModel):
    y: int


class Doubler(BaseAgent[In, Out]):
    name, responsibility, input_model, output_model = "dbl", "doubles", In, Out

    def execute(self, inp):
        if inp.x < 0:
            raise AgentError("negative", kind="neg")
        if inp.x == 99:
            raise ZeroDivisionError("boom")
        return Out(y=inp.x * 2)


class Echo(LLMAgent[In, Out]):
    name, responsibility, input_model, output_model = "echo", "echo", In, Out
    system_prompt = "sys"


def test_success_record():
    r = Doubler().run(In(x=2), stage="s")
    assert r.ok and r.output.y == 4
    assert r.record.status == "success" and r.record.stage == "s" and r.record.duration_s >= 0
    assert r.record.input == {"x": 2} and r.record.output == {"y": 4}


def test_agent_error_recorded_not_raised():
    r = Doubler().run(In(x=-1))
    assert not r.ok and r.record.error == {"kind": "neg", "message": "negative"}


def test_unexpected_exception_contained():
    r = Doubler().run(In(x=99))
    assert r.record.error["kind"] == "unexpected" and "ZeroDivisionError" in r.record.error["message"]


def test_wrong_input_type_rejected():
    r = Doubler().run(Out(y=1))
    assert r.record.error["kind"] == "invalid_input"


def test_llm_agent_success_records_usage_and_model():
    fake = FakeLLMClient(['{"y": 5}'])
    r = Echo(fake).run(In(x=1))
    assert r.output.y == 5
    assert r.record.provider == "fake" and r.record.model == "fake-model"
    assert r.record.usage["prompt_tokens"] == 10
    sys_msg = fake.calls[0][0]["content"]
    assert "JSON" in sys_msg and "sys" in sys_msg


@pytest.mark.parametrize("raw", ["```json\n{\"y\": 1}\n```", "Sure! {\"y\": 1} hope that helps"])
def test_json_extraction_tolerates_fences_and_prose(raw):
    assert parse_json_object(raw) == {"y": 1}


@pytest.mark.parametrize("raw,kind", [("no json here", "malformed_output"), ("{broken", "malformed_output"),
                                      ("[1,2]", "malformed_output"), ('{"y": "abc"}', "malformed_output"),
                                      ('{"z": 1}', "malformed_output")])
def test_malformed_model_output(raw, kind):
    r = Echo(FakeLLMClient([raw])).run(In(x=1))
    assert not r.ok and r.record.error["kind"] == kind


def test_transport_error_mapped_and_malformed_not_retried_by_agent():
    fake = FakeLLMClient([LLMTransportError("HTTP 503 after 4 attempts")])
    r = Echo(fake).run(In(x=1))
    assert r.record.error["kind"] == "llm_transport"
    fake2 = FakeLLMClient(["garbage", '{"y": 1}'])
    assert not Echo(fake2).run(In(x=1)).ok and len(fake2.calls) == 1  # no correction loop


def test_provider_json_validation_400_is_malformed_output_not_llm_error():
    err = LLMTransportError('HTTP 400: {"code":"json_validate_failed"}', status=400, retryable=False)
    assert Echo(FakeLLMClient([err])).run(In(x=1)).record.error["kind"] == "malformed_output"
    other = LLMTransportError("HTTP 401: bad key", status=401, retryable=False)
    assert Echo(FakeLLMClient([other])).run(In(x=1)).record.error["kind"] == "llm_error"


def test_reasoning_tags_are_stripped_before_json_parsing():
    assert parse_json_object('<think>maybe {"y": 99}</think>\n{"y": 1}') == {"y": 1}
