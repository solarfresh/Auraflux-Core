import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from auraflux_core.canvases.probe.agents import QueryProbeAgent
from auraflux_core.canvases.probe.schemas import QueryProbeAgentConfig
from auraflux_core.core.agents.pipelines.direct import DirectPipeline


def _agent(content):
    agent = QueryProbeAgent.__new__(QueryProbeAgent)
    agent.format_stage_message = MagicMock(return_value=MagicMock())
    response = MagicMock()
    response.content = content
    agent.generate = AsyncMock(return_value=response)
    agent.config = MagicMock(name='QueryProbeAgent')
    agent.config.name = 'QueryProbeAgent'
    return agent


async def _execute(agent, payload):
    return await DirectPipeline()._execute_pipeline(agent, payload)


@pytest.mark.asyncio
async def test_happy_path_returns_probe_completed():
    probe = {"probe_goal_summary": "g", "steps": [
        {"step_order": 1, "prerequisite": "p", "action": "a",
         "observable_signal_and_criterion": "s"},
        {"step_order": 2, "prerequisite": "p2", "action": "a2",
         "observable_signal_and_criterion": "s2"},
    ]}
    agent = _agent(json.dumps({"result": probe, "termination_reason": "completed"}))
    result = await _execute(agent, {"target": "q", "context": "c"})
    assert result["result"] == probe and result["termination_reason"] == "completed" and len(result["proposals"]) == len(probe["steps"])


@pytest.mark.asyncio
async def test_null_probe_returns_no_signal():
    agent = _agent(json.dumps({"result": None, "proposals": [], "termination_reason": "no_signal"}))
    assert await _execute(agent, {"target": "q"}) == {
        "result": None, "proposals": [], "termination_reason": "no_signal"}


@pytest.mark.asyncio
async def test_empty_steps_returns_no_signal():
    probe = {"probe_goal_summary": "g", "steps": []}
    agent = _agent(json.dumps({"result": probe, "termination_reason": "completed"}))
    assert await _execute(agent, {"target": "q"}) == {
        "result": None, "proposals": [], "termination_reason": "no_signal"}


@pytest.mark.asyncio
async def test_unparseable_output_returns_no_signal():
    agent = _agent("not json")
    assert await _execute(agent, {"target": "q"}) == {
        "result": None, "proposals": [], "termination_reason": "no_signal"}


def test_build_messages_maps_source_node_payload():
    agent = _agent("{}")
    agent.build_direct_messages(agent, {
        "source_node": {"label": "L", "content": "C"},
        "nearby_context": "ctx",
    })
    agent.format_stage_message.assert_called_once_with(
        stage_name="probe", target="C", context="ctx")


def test_router_advances_to_graph_agent_on_completed_envelope():
    from auraflux_core.canvases.orchestrators import GraphRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState

    state = OrchestratorState(
        session_id="s",
        payload={"action_type": "QueryProbe", "source_node": {"id": "n1"}},
        history=[ExecutionStep(actor_name="QueryProbeAgent", method_name="_execute_pipeline", input_params={})],
    )
    envelope = {"proposals": [{"proposition": "p"}], "termination_reason": "completed"}
    assert GraphRouter().get_next_agent(state, {}, envelope) == "GraphAgent"


def test_registry_and_direct_config():
    from auraflux_core.agents import AGENT_REGISTRY
    assert "QueryProbeAgent" in AGENT_REGISTRY
    config = QueryProbeAgentConfig(provider="x", model="y")
    assert config.pipeline_name == "direct"


def test_router_stays_on_probe_flow_after_handoff():
    from auraflux_core.canvases.orchestrators import GraphRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState

    state = OrchestratorState(
        session_id="s",
        payload={"action_type": "QueryProbe", "source_node": {"id": "n1"}},
        history=[ExecutionStep(actor_name="QueryProbeAgent", method_name="_execute_pipeline", input_params={})],
    )
    envelope = {"proposals": [{"proposition": "p"}], "termination_reason": "completed"}
    router = GraphRouter()
    assert router.get_next_agent(state, {}, envelope) == "GraphAgent"
    state.history.append(
        ExecutionStep(actor_name="GraphAgent", method_name="_step_format", input_params={}))
    assert router.get_next_agent(state, {}, {"nodes": [], "edges": []}) is None
