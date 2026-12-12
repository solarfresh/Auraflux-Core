from unittest.mock import MagicMock

import pytest

from auraflux_core.canvases.forward_graph.query.orchestrators import \
    GraphOrchestrator
from auraflux_core.core.schemas.orchestrators import OrchestratorConfig
from auraflux_core.orchestrators import ORCHESTRATOR_REGISTRY


def _config(agents):
    strategy = MagicMock()
    return OrchestratorConfig(strategy=strategy, agents=agents)


def test_registry_contains_graph():
    impl = ORCHESTRATOR_REGISTRY["graph"]
    assert impl.orchestrator_class is GraphOrchestrator


def test_build_with_required_agents():
    agents = {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}
    orchestrator = GraphOrchestrator(config=_config(agents))
    assert orchestrator.agents == agents


@pytest.mark.asyncio
async def test_missing_agent_raises():
    orchestrator = GraphOrchestrator(config=_config({}))
    with pytest.raises(ValueError, match="Missing required agents"):
        await orchestrator.execute({"action_type": "QueryExplore"})


@pytest.mark.asyncio
async def test_execute_returns_graph_result():
    from unittest.mock import AsyncMock
    orchestrator = GraphOrchestrator(config=_config(
        {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}))
    state = MagicMock()
    state.metadata = {"last_result": {"nodes": [], "edges": []}}
    orchestrator.strategy.execute = AsyncMock(return_value=state)
    assert await orchestrator.execute({"source_node": {}}) == {"nodes": [], "edges": []}


@pytest.mark.asyncio
async def test_execute_non_completed_returns_none():
    from unittest.mock import AsyncMock
    orchestrator = GraphOrchestrator(config=_config(
        {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}))
    state = MagicMock()
    state.metadata = {"last_result": {"proposals": [], "termination_reason": "all_rejected"}}
    orchestrator.strategy.execute = AsyncMock(return_value=state)
    assert await orchestrator.execute({"source_node": {}}) is None


