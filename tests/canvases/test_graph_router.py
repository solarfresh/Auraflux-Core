from unittest.mock import MagicMock

import pytest

def test_router_transfers_proposals_via_state_payload():
    from auraflux_core.canvases.forward_graph.query.routers import GraphRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState
    router = GraphRouter()
    state = OrchestratorState()
    state.payload = {"source_node": {"id": "q1"}, "context": []}
    agents = {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}
    assert router.get_next_agent(state, agents) == "ForwardExplorationQueryAgent"
    state.history.append(ExecutionStep(actor_name="ForwardExplorationQueryAgent", method_name="step", input_params={}))
    envelope = {"proposals": [{"proposition": "p"}], "termination_reason": "completed"}
    assert router.get_next_agent(state, agents, envelope) == "GraphQueryAgent"
    assert state.payload == {"source_node": {"id": "q1"}, "proposals": [{"proposition": "p"}]}


def test_router_stops_on_empty_proposals():
    from auraflux_core.canvases.forward_graph.query.routers import GraphRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState
    router = GraphRouter()
    state = OrchestratorState()
    state.history.append(ExecutionStep(actor_name="ForwardExplorationQueryAgent", method_name="step", input_params={}))
    assert router.get_next_agent(state, {}, {"proposals": [], "termination_reason": "completed"}) is None


@pytest.mark.parametrize(
    "termination_reason", ["no_proposals", "no_framing_items", "all_rejected"]
)
def test_router_stops_on_non_completed_even_with_proposals(termination_reason):
    from auraflux_core.canvases.forward_graph.query.routers import GraphRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState
    router = GraphRouter()
    state = OrchestratorState()
    state.history.append(ExecutionStep(actor_name="ForwardExplorationQueryAgent", method_name="step", input_params={}))
    envelope = {"proposals": [{"proposition": "p"}], "termination_reason": termination_reason}
    assert router.get_next_agent(state, {}, envelope) is None


def test_router_stops_after_graph():
    from auraflux_core.canvases.forward_graph.query.routers import GraphRouter
    from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState
    router = GraphRouter()
    state = OrchestratorState()
    for actor in ("ForwardExplorationQueryAgent", "GraphQueryAgent"):
        state.history.append(ExecutionStep(actor_name=actor, method_name="step", input_params={}))
    assert router.get_next_agent(state, {}, {"nodes": [], "edges": []}) is None
