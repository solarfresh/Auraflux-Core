from unittest.mock import MagicMock

import pytest

from auraflux_core.canvases.orchestrators import \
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
    agents = {"QueryExploreAgent": MagicMock(), "GraphAgent": MagicMock()}
    orchestrator = GraphOrchestrator(config=_config(agents))
    assert orchestrator.agents == agents


@pytest.mark.asyncio
async def test_missing_agent_raises():
    orchestrator = GraphOrchestrator(config=_config({}))
    with pytest.raises(ValueError, match="Missing required agents"):
        await orchestrator.execute({"action_type": "QueryExplore", "source_node": {"id": "n1"}})


@pytest.mark.asyncio
async def test_execute_returns_graph_result():
    from unittest.mock import AsyncMock
    orchestrator = GraphOrchestrator(config=_config(
        {"QueryExploreAgent": MagicMock(), "GraphAgent": MagicMock()}))
    state = MagicMock()
    state.metadata = {"last_result": {"nodes": [], "edges": []}}
    orchestrator.strategy.execute = AsyncMock(return_value=state)
    assert await orchestrator.execute({"action_type": "QueryExplore", "source_node": {"id": "n1"}}) == {"nodes": [], "edges": []}


@pytest.mark.asyncio
async def test_execute_non_completed_returns_none():
    from unittest.mock import AsyncMock
    orchestrator = GraphOrchestrator(config=_config(
        {"QueryExploreAgent": MagicMock(), "GraphAgent": MagicMock()}))
    state = MagicMock()
    state.metadata = {"last_result": {"proposals": [], "termination_reason": "all_rejected"}}
    orchestrator.strategy.execute = AsyncMock(return_value=state)
    assert await orchestrator.execute({"action_type": "QueryExplore", "source_node": {"id": "n1"}}) is None




@pytest.mark.asyncio
async def test_missing_strategy_raises():
    agents = {"QueryExploreAgent": MagicMock(), "GraphAgent": MagicMock()}
    orchestrator = GraphOrchestrator(config=OrchestratorConfig(agents=agents))
    with pytest.raises(ValueError, match="Strategy is not defined"):
        await orchestrator.execute({"action_type": "QueryExplore", "source_node": {"id": "n1"}})


def test_handoff_keeps_source_node_after_context_overwrite():
    # plan_and_execute overwrites state.payload with the serialized step
    # context; the handoff must still carry the original source_node.
    from auraflux_core.canvases.orchestrators import _next_forward_graph
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState

    state = OrchestratorState()
    caller_payload = {
        "action_type": "ConceptExplore",
        "source_node": {"id": "src-1", "label": "L"},
    }
    state.payload = {"input": caller_payload, "initial_plan": {}}
    state.history = [ExecutionStep(actor_name="ConceptExploreAgent", method_name="step", input_params={})]
    envelope = {"termination_reason": "completed", "proposals": [{"proposition": "p"}]}
    assert _next_forward_graph(
        state, {}, envelope, ("ConceptExploreAgent", "GraphAgent")
    ) == "GraphAgent"
    assert state.payload["source_node"] == {"id": "src-1", "label": "L"}
    assert state.payload["action_type"] == "ConceptExplore"


def test_handoff_missing_source_node_raises():
    from auraflux_core.canvases.orchestrators import _next_forward_graph
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState

    state = OrchestratorState()
    state.payload = {"input": {"action_type": "ConceptExplore"}, "initial_plan": {}}
    state.history = [ExecutionStep(actor_name="ConceptExploreAgent", method_name="step", input_params={})]
    envelope = {"termination_reason": "completed", "proposals": [{"proposition": "p"}]}
    with pytest.raises(ValueError, match="source_node"):
        _next_forward_graph(state, {}, envelope, ("ConceptExploreAgent", "GraphAgent"))


@pytest.mark.asyncio
async def test_execute_rejects_payload_without_source_node():
    orchestrator = GraphOrchestrator(config=_config(
        {"QueryExploreAgent": MagicMock(), "GraphAgent": MagicMock()}))
    with pytest.raises(Exception):
        await orchestrator.execute({"action_type": "QueryExplore"})
