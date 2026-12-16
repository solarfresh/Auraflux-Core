import json

from auraflux_core.canvases.exploration.agents import QueryExploreAgent
from auraflux_core.canvases.orchestrators import GraphRouter


def _agent():
    return QueryExploreAgent.__new__(QueryExploreAgent)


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


def test_contexts_map_source_node_payload():
    agent = _agent()
    payload = {
        "source_node": {"label": "L", "content": "C"},
        "nearby_context": "ctx",
    }
    plan = agent.get_plan_context(payload)
    assert plan == {"target": "C", "context": "ctx"}
    synthesis = agent.get_synthesis_context(payload, {"kept_framing_items": []}, [])
    assert synthesis["target"] == "C" and synthesis["context"] == "ctx"


def _merge(agent, refined):
    from auraflux_core.core.schemas.pipelines import ValidationResult

    current = {"items": [{"perspective": "p", "sub_question": "q?"}]}
    return agent.merge_refined_plan(
        {}, current, refined, ValidationResult(is_valid=False, reasons=[])
    )


def test_merge_refined_plan_list_verdicts():
    result = _merge(_agent(), [{"item_id": "item-1", "verdict": "qualified"}])
    assert len(result["kept_framing_items"]) == 1


def test_merge_refined_plan_dict_verdicts():
    result = _merge(
        _agent(), {"verdicts": [{"item_id": "item-1", "verdict": "rejected"}]}
    )
    assert result["kept_framing_items"] == []


def test_merge_refined_plan_garbage_retries():
    result = _merge(_agent(), "not verdicts")
    assert result["audit_error"]
    assert result["kept_framing_items"] == []
