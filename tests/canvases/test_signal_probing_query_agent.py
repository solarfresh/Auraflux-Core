import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from auraflux_core.canvases.signal.query.agents import SignalProbingQueryAgent
from auraflux_core.canvases.signal.query.schemas import SignalProbingQueryAgentConfig


def _agent(content):
    agent = SignalProbingQueryAgent.__new__(SignalProbingQueryAgent)
    agent.format_stage_message = MagicMock(return_value=MagicMock())
    response = MagicMock()
    response.content = content
    agent.generate = AsyncMock(return_value=response)
    return agent


@pytest.mark.asyncio
async def test_happy_path_returns_probe_completed():
    probe = {"probe_goal_summary": "g", "steps": [
        {"step_order": 1, "prerequisite": "p", "action": "a",
         "observable_signal_and_criterion": "s"},
        {"step_order": 2, "prerequisite": "p2", "action": "a2",
         "observable_signal_and_criterion": "s2"},
    ]}
    agent = _agent(json.dumps({"probe": probe, "termination_reason": "completed"}))
    result = await agent.execute({"query": "q", "context": "c"})
    assert result["probe"] == probe and result["termination_reason"] == "completed" and len(result["proposals"]) == len(probe["steps"])


@pytest.mark.asyncio
async def test_null_probe_returns_no_signal():
    agent = _agent(json.dumps({"probe": None, "proposals": [], "termination_reason": "no_signal"}))
    assert await agent.execute({"query": "q"}) == {
        "probe": None, "proposals": [], "termination_reason": "no_signal"}


@pytest.mark.asyncio
async def test_empty_steps_returns_no_signal():
    probe = {"probe_goal_summary": "g", "steps": []}
    agent = _agent(json.dumps({"probe": probe, "termination_reason": "completed"}))
    assert await agent.execute({"query": "q"}) == {
        "probe": None, "proposals": [], "termination_reason": "no_signal"}


@pytest.mark.asyncio
async def test_unparseable_output_returns_no_signal():
    agent = _agent("not json")
    assert await agent.execute({"query": "q"}) == {
        "probe": None, "proposals": [], "termination_reason": "no_signal"}


def test_registry_and_direct_config():
    from auraflux_core.agents import AGENT_REGISTRY
    assert "SignalProbingQueryAgent" in AGENT_REGISTRY
    config = SignalProbingQueryAgentConfig(provider="x", model="y")
    assert config.pipeline_name == "direct"
