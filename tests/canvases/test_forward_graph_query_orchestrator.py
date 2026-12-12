from unittest.mock import MagicMock

import pytest

from auraflux_core.canvases.forward_graph.query.orchestrators import \
    ForwardGraphQueryOrchestrator
from auraflux_core.core.schemas.orchestrators import OrchestratorConfig
from auraflux_core.orchestrators import ORCHESTRATOR_REGISTRY


def _config(agents):
    strategy = MagicMock()
    return OrchestratorConfig(strategy=strategy, agents=agents)


def test_registry_contains_forward_graph_query():
    impl = ORCHESTRATOR_REGISTRY["forward_graph_query"]
    assert impl.orchestrator_class is ForwardGraphQueryOrchestrator


def test_build_with_required_agents():
    agents = {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}
    orchestrator = ForwardGraphQueryOrchestrator(config=_config(agents))
    assert orchestrator.agents == agents


def test_missing_agent_raises():
    with pytest.raises(ValueError, match="Missing required agents"):
        ForwardGraphQueryOrchestrator(config=_config({}))


@pytest.mark.asyncio
async def test_execute_transfers_proposals_to_graph():
    from unittest.mock import AsyncMock
    orchestrator = ForwardGraphQueryOrchestrator(config=_config(
        {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}))
    forward_state = MagicMock()
    forward_state.metadata = {"last_result": {"proposals": [{"proposition": "p"}], "termination_reason": "completed"}}
    graph_state = MagicMock()
    graph_state.metadata = {"last_result": {"nodes": [], "edges": []}}
    orchestrator.strategy.execute = AsyncMock(side_effect=[forward_state, graph_state])
    result = await orchestrator.execute({"source_node": {"id": "q1"}})
    assert result == {"nodes": [], "edges": []}
    graph_payload = orchestrator.strategy.execute.call_args_list[1].kwargs["payload"]
    assert graph_payload["proposals"] == [{"proposition": "p"}]


@pytest.mark.asyncio
async def test_execute_non_completed_returns_none():
    from unittest.mock import AsyncMock
    orchestrator = ForwardGraphQueryOrchestrator(config=_config(
        {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}))
    forward_state = MagicMock()
    forward_state.metadata = {"last_result": {"proposals": [], "termination_reason": "all_rejected"}}
    orchestrator.strategy.execute = AsyncMock(return_value=forward_state)
    assert await orchestrator.execute({"source_node": {}}) is None
    assert orchestrator.strategy.execute.call_count == 1


@pytest.mark.asyncio
async def test_execute_completed_empty_proposals_returns_none():
    from unittest.mock import AsyncMock
    orchestrator = ForwardGraphQueryOrchestrator(config=_config(
        {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}))
    forward_state = MagicMock()
    forward_state.metadata = {"last_result": {"proposals": [], "termination_reason": "completed"}}
    orchestrator.strategy.execute = AsyncMock(return_value=forward_state)
    assert await orchestrator.execute({"source_node": {}}) is None
