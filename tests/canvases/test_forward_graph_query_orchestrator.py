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


@pytest.mark.asyncio
async def test_missing_agent_raises():
    orchestrator = ForwardGraphQueryOrchestrator(config=_config({}))
    with pytest.raises(ValueError, match="Missing required agents"):
        await orchestrator.execute({"action_type": "QueryExplore"})


@pytest.mark.asyncio
async def test_execute_returns_graph_result():
    from unittest.mock import AsyncMock
    orchestrator = ForwardGraphQueryOrchestrator(config=_config(
        {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}))
    state = MagicMock()
    state.metadata = {"last_result": {"nodes": [], "edges": []}}
    orchestrator.strategy.execute = AsyncMock(return_value=state)
    assert await orchestrator.execute({"source_node": {}}) == {"nodes": [], "edges": []}


@pytest.mark.asyncio
async def test_execute_non_completed_returns_none():
    from unittest.mock import AsyncMock
    orchestrator = ForwardGraphQueryOrchestrator(config=_config(
        {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}))
    state = MagicMock()
    state.metadata = {"last_result": {"proposals": [], "termination_reason": "all_rejected"}}
    orchestrator.strategy.execute = AsyncMock(return_value=state)
    assert await orchestrator.execute({"source_node": {}}) is None


