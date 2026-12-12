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


def test_router_transfers_proposals_via_state_payload():
    from auraflux_core.canvases.forward_graph.query.routers import ForwardGraphQueryRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState
    router = ForwardGraphQueryRouter()
    state = OrchestratorState()
    state.payload = {"source_node": {"id": "q1"}, "context": []}
    agents = {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}
    assert router.get_next_agent(state, agents) == "ForwardExplorationQueryAgent"
    state.history.append(ExecutionStep(actor_name="ForwardExplorationQueryAgent", method_name="step", input_params={}))
    envelope = {"proposals": [{"proposition": "p"}], "termination_reason": "completed"}
    assert router.get_next_agent(state, agents, envelope) == "GraphQueryAgent"
    assert state.payload == {"source_node": {"id": "q1"}, "proposals": [{"proposition": "p"}]}


def test_router_stops_on_empty_proposals():
    from auraflux_core.canvases.forward_graph.query.routers import ForwardGraphQueryRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState
    router = ForwardGraphQueryRouter()
    state = OrchestratorState()
    state.history.append(ExecutionStep(actor_name="ForwardExplorationQueryAgent", method_name="step", input_params={}))
    assert router.get_next_agent(state, {}, {"proposals": [], "termination_reason": "completed"}) is None


@pytest.mark.parametrize(
    "termination_reason", ["no_proposals", "no_framing_items", "all_rejected"]
)
def test_router_stops_on_non_completed_even_with_proposals(termination_reason):
    from auraflux_core.canvases.forward_graph.query.routers import ForwardGraphQueryRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState
    router = ForwardGraphQueryRouter()
    state = OrchestratorState()
    state.history.append(ExecutionStep(actor_name="ForwardExplorationQueryAgent", method_name="step", input_params={}))
    envelope = {"proposals": [{"proposition": "p"}], "termination_reason": termination_reason}
    assert router.get_next_agent(state, {}, envelope) is None


def test_router_stops_after_graph():
    from auraflux_core.canvases.forward_graph.query.routers import ForwardGraphQueryRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState
    router = ForwardGraphQueryRouter()
    state = OrchestratorState()
    for actor in ("ForwardExplorationQueryAgent", "GraphQueryAgent"):
        state.history.append(ExecutionStep(actor_name=actor, method_name="step", input_params={}))
    assert router.get_next_agent(state, {}, {"nodes": [], "edges": []}) is None
