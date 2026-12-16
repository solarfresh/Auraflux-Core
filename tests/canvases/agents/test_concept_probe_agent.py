import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from auraflux_core.canvases.orchestrators import GraphRouter
from auraflux_core.canvases.probe.agents import QueryProbeAgent
from auraflux_core.core.agents.pipelines.direct import DirectPipeline


def _agent(content):
    agent = QueryProbeAgent.__new__(QueryProbeAgent)
    agent.format_stage_message = MagicMock(return_value=MagicMock())
    response = MagicMock()
    response.content = content
    agent.generate = AsyncMock(return_value=response)
    agent.config = MagicMock(name='ConceptProbeAgent')
    agent.config.name = 'ConceptProbeAgent'
    return agent


@pytest.mark.asyncio
async def test_happy_path_steps_to_proposals():
    result_data = {"probe_goal_summary": "g", "steps": [
        {"step_order": 1, "prerequisite": "p", "action": "a",
         "observable_signal_and_criterion": "s"}]}
    agent = _agent(json.dumps({"result": result_data, "termination_reason": "completed"}))
    result = await DirectPipeline()._execute_pipeline(agent, {"target": "proposition", "context": "c"})
    assert result["result"] == result_data
    assert result["proposals"][0]["proposition"] == "a"


@pytest.mark.asyncio
async def test_no_steps_empty():
    agent = _agent(json.dumps({"result": None, "termination_reason": "no_probe"}))
    result = await DirectPipeline()._execute_pipeline(agent, {"target": "p"})
    assert result["proposals"] == []


@pytest.mark.asyncio
async def test_unparseable_surfaces_as_empty():
    agent = _agent("not json")
    result = await DirectPipeline()._execute_pipeline(agent, {"target": "p"})
    assert result["result"] is None and result["proposals"] == []


def test_router_concept_probe():
    required, flow = GraphRouter.spec_for("ConceptProbe")
    assert required == ("ConceptProbeAgent", "GraphAgent")
    assert flow == "forward_graph"
