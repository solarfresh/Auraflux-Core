from unittest.mock import MagicMock

import pytest

from auraflux_core.canvases.orchestrators import GraphRouter
from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState

def test_router_transfers_proposals_via_state_payload():
    router = GraphRouter()
    state = OrchestratorState()
    state.payload = {"action_type": "QueryExplore", "source_node": {"id": "q1"}, "context": []}
    agents = {"QueryExploreAgent": MagicMock(), "GraphAgent": MagicMock()}
    assert router.get_next_agent(state, agents) == "QueryExploreAgent"
    state.history.append(ExecutionStep(actor_name="QueryExploreAgent", method_name="step", input_params={}))
    envelope = {"proposals": [{"proposition": "p"}], "termination_reason": "completed"}
    assert router.get_next_agent(state, agents, envelope) == "GraphAgent"
    assert state.payload == {"action_type": "QueryExplore", "source_node": {"id": "q1"}, "proposals": [{"proposition": "p"}]}


def test_router_stops_on_empty_proposals():
    router = GraphRouter()
    state = OrchestratorState()
    state.payload = {"action_type": "QueryExplore"}
    state.history.append(ExecutionStep(actor_name="QueryExploreAgent", method_name="step", input_params={}))
    assert router.get_next_agent(state, {}, {"proposals": [], "termination_reason": "completed"}) is None


@pytest.mark.parametrize(
    "termination_reason", ["no_proposals", "no_framing_items", "all_rejected"]
)
def test_router_stops_on_non_completed_even_with_proposals(termination_reason):
    router = GraphRouter()
    state = OrchestratorState()
    state.payload = {"action_type": "QueryExplore"}
    state.history.append(ExecutionStep(actor_name="QueryExploreAgent", method_name="step", input_params={}))
    envelope = {"proposals": [{"proposition": "p"}], "termination_reason": termination_reason}
    assert router.get_next_agent(state, {}, envelope) is None


def test_router_stops_after_graph():
    router = GraphRouter()
    state = OrchestratorState()
    state.payload = {"action_type": "QueryExplore"}
    for actor in ("QueryExploreAgent", "GraphAgent"):
        state.history.append(ExecutionStep(actor_name=actor, method_name="step", input_params={}))
    assert router.get_next_agent(state, {}, {"nodes": [], "edges": []}) is None


def test_router_missing_action_type_raises():
    state = OrchestratorState()
    state.payload = {"source_node": {"id": "q1"}}
    with pytest.raises(ValueError, match="Unknown or missing action_type"):
        GraphRouter().get_next_agent(state, {})


def test_router_unknown_action_type_raises():
    state = OrchestratorState()
    state.payload = {"action_type": "Nope"}
    with pytest.raises(ValueError, match="Unknown or missing action_type"):
        GraphRouter().get_next_agent(state, {})


def test_router_reads_action_type_from_initial_payload():
    # Agent steps overwrite state.payload with their step context; routing
    # fields come from initial_payload, which is never overwritten.
    state = OrchestratorState()
    state.initial_payload = {"action_type": "QueryProbe", "source_node": {"id": "q1"}}
    state.payload = {"input": state.initial_payload, "initial_plan": {}}
    for actor in ("QueryProbeAgent", "GraphAgent"):
        state.history.append(ExecutionStep(actor_name=actor, method_name="step", input_params={}))
    assert GraphRouter().get_next_agent(state, {}, {"nodes": [], "edges": []}) is None
