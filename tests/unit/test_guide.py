from bioagentx.agents.reporting.guide import build_guide
from bioagentx.tools.catalog import TOOLS
from bioagentx.tools.plain import CHECK_HELP, PARAM_HELP, STEP_HELP


def test_every_tool_and_parameter_has_plain_help():
    assert set(TOOLS) <= set(STEP_HELP), set(TOOLS) - set(STEP_HELP)
    params = {k for t in TOOLS.values() for k in t.defaults} - {"markers", "panel"}
    assert params <= set(PARAM_HELP), params - set(PARAM_HELP)
