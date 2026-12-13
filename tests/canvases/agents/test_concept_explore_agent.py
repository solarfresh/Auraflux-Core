import json

from auraflux_core.canvases.exploration.agents import ForwardExplorationQueryAgent
from auraflux_core.canvases.orchestrators import GraphRouter


def _agent():
    return ForwardExplorationQueryAgent.__new__(ForwardExplorationQueryAgent)


def test_happy_path_classified_proposals():
    agent = _agent()
    raw = json.dumps({"proposals": [{"type": "deepening", "proposition": "p", "extension_question": "q?"}]})
    result = agent.parse_final_output({}, {"kept_framing_items": [{}]}, raw)
    assert result["termination_reason"] == "completed"
    assert result["proposals"][0]["type"] == "deepening"


def test_all_rejected_ends():
    agent = _agent()
    result = agent.parse_final_output({}, {"raw_items": [{}], "kept_framing_items": []}, "")
    assert result == {"proposals": [], "termination_reason": "all_rejected"}


def test_unparseable_empty():
    agent = _agent()
    result = agent.parse_final_output({}, {"kept_framing_items": [{}]}, "not json")
    assert result["proposals"] == []


def test_router_concept_explore():
    required, flow = GraphRouter.spec_for("ConceptExplore")
    assert required == ("ConceptExploreAgent", "GraphAgent")
    assert flow == "forward_graph"
