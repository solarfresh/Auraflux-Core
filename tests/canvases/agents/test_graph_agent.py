"""Tests for GraphAgent landing and per-item filtering (#74)."""
import json
import pytest
from auraflux_core.agents import AGENT_REGISTRY
from auraflux_core.canvases.graph.agents import GraphAgent
from auraflux_core.canvases.graph.schemas import GraphAgentConfig
from auraflux_core.core.schemas.pipelines import ValidationResult

@pytest.fixture
def agent(mock_agent_config, mock_client_manager):
    return GraphAgent(config=mock_agent_config, client_manager=mock_client_manager)

def _node(id, type="CONCEPT"):
    return {"id": id, "label": f"title-{id}", "type": type,
            "content": f"full description {id}", "rationale": "why"}

def _edge(source="c1", target="q1", type="REF"):
    return {"source": source, "target": target, "type": type,
            "label": "link", "evidence": "ev", "rationale": "why"}

def test_config_defaults():
    config = GraphAgentConfig(provider="p", model="m")
    assert config.max_refine_retries == 2
    assert config.pipeline_name == "plan_and_execute"

def test_registry():
    entry = AGENT_REGISTRY["GraphAgent"]
    assert entry.agent_class is GraphAgent
    assert entry.config_class is GraphAgentConfig

def test_plan_context(agent):
    payload = {"source_node": {"id": "s1"}, "proposals": [{"proposition": "p"}]}
    assert agent.get_plan_context(payload) == payload

def test_refinement_context(agent):
    assert agent.get_plan_refinement_context({}, {}, ValidationResult(is_valid=True, reasons=[])) is None
    ctx = agent.get_plan_refinement_context(
        {"source_node": {"id": "s1"}}, {"nodes": []},
        ValidationResult(is_valid=False, reasons=["bad edge"]))
    assert ctx["validation_warnings"] == ["bad edge"]

def test_bypass_synthesis(agent):
    assert agent.should_bypass_synthesis({}, {}, []) is True

def test_parse_valid(agent):
    plan = {"nodes": [_node("c1"), _node("q1", "QUERY")], "edges": [_edge()]}
    graph = agent.parse_final_output({}, plan, "")
    assert set(graph["nodes"]) == {"c1", "q1"}
    assert graph["nodes"]["c1"]["label"] == "title-c1"
    assert len(graph["edges"]) == 1

def test_discard_wrong_types_and_malformed(agent):
    plan = {"nodes": [_node("c1"), _node("x1", "OUTCOME"), {"id": "bad"}],
            "edges": [_edge(), _edge(type="LINK"), {"source": "c1"}]}
    graph = agent.parse_final_output({}, plan, "")
    assert set(graph["nodes"]) == {"c1"}
    assert len(graph["edges"]) == 1

def test_empty_and_invalid_json(agent):
    assert agent.parse_final_output({}, {"nodes": [], "edges": []}, "") == {"nodes": {}, "edges": []}
    plan = {"nodes": [_node("c1")], "edges": []}
    graph = agent.parse_final_output({}, plan, "not json")
    assert set(graph["nodes"]) == {"c1"}

SOURCE = {"id": "s1", "label": "source title", "type": "QUERY", "content": "source content"}

def test_parse_drops_duplicated_source_and_remaps_edge(agent):
    copy = {"id": "copy1", "label": "source title", "type": "QUERY",
            "content": "source content", "rationale": "keep original"}
    concept = {**_node("c1"), "anchor_id": "s1"}
    plan = {"nodes": [copy, concept], "edges": [_edge(source="copy1", target="c1")]}
    graph = agent.parse_final_output({"source_node": SOURCE}, plan, "")
    assert set(graph["nodes"]) == {"c1"}
    assert graph["nodes"]["c1"]["anchor_id"] == "s1"
    assert graph["edges"][0]["source"] == "s1"

def test_parse_drops_reoutput_source_and_invalid_anchor(agent):
    plan = {"nodes": [_node("s1", "QUERY"), {**_node("c1"), "anchor_id": "missing"},
                      {**_node("q1", "QUERY"), "anchor_id": "q1"}],
            "edges": [_edge(source="s1", target="c1")]}
    graph = agent.parse_final_output({"source_node": SOURCE}, plan, "")
    assert graph["nodes"] == {}
    assert graph["edges"] == []

@pytest.mark.asyncio
async def test_inspect_edge_to_source_is_not_orphaned(agent):
    plan = {"nodes": [{**_node("c1"), "anchor_id": "s1"}],
            "edges": [_edge(source="s1", target="c1")]}
    result = await agent.inspect_plan_output({"source_node": SOURCE}, plan)
    assert result.is_valid
    assert [n["id"] for n in plan["nodes"]] == ["c1"]

def test_parse_accepts_null_optional_fields(agent):
    # OpenAI strict structured output expresses optional fields as
    # required-but-nullable, so anchor_id/weight/metadata arrive as
    # null instead of being omitted; the node and edge must survive
    # with defaults applied.
    plan = {
        "nodes": [{**_node("c1"), "anchor_id": None}, _node("q1", "QUERY")],
        "edges": [{**_edge(), "weight": None, "metadata": None}],
    }
    graph = agent.parse_final_output({}, plan, "")
    assert set(graph["nodes"]) == {"c1", "q1"}
    assert graph["nodes"]["c1"]["anchor_id"] is None
    assert len(graph["edges"]) == 1
    assert graph["edges"][0]["weight"] == 1.0
    assert graph["edges"][0]["metadata"] == {}
