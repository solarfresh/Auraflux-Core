"""Tests for GraphQueryAgent landing and per-item filtering (#74)."""
import json
import pytest
from auraflux_core.agents import AGENT_REGISTRY
from auraflux_core.canvases.graph.query.agents import GraphQueryAgent
from auraflux_core.canvases.graph.query.schemas import GraphQueryAgentConfig
from auraflux_core.core.schemas.pipelines import ValidationResult

@pytest.fixture
def agent(mock_agent_config, mock_client_manager):
    return GraphQueryAgent(config=mock_agent_config, client_manager=mock_client_manager)

def _node(id, type="CONCEPT"):
    return {"id": id, "label": f"title-{id}", "type": type,
            "content": f"full description {id}", "rationale": "why"}

def _edge(source="c1", target="q1", type="REF"):
    return {"source": source, "target": target, "type": type,
            "label": "link", "evidence": "ev", "rationale": "why"}

def test_config_defaults():
    config = GraphQueryAgentConfig(provider="p", model="m")
    assert config.max_refine_retries == 2
    assert config.pipeline_name == "plan_and_execute"

def test_registry():
    entry = AGENT_REGISTRY["GraphQueryAgent"]
    assert entry.agent_class is GraphQueryAgent
    assert entry.config_class is GraphQueryAgentConfig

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
    plan = {"nodes": [_node("c1"), _node("x1", "EVENT"), {"id": "bad"}],
            "edges": [_edge(), _edge(type="LINK"), {"source": "c1"}]}
    graph = agent.parse_final_output({}, plan, "")
    assert set(graph["nodes"]) == {"c1"}
    assert len(graph["edges"]) == 1

def test_empty_and_invalid_json(agent):
    assert agent.parse_final_output({}, {"nodes": [], "edges": []}, "") == {"nodes": {}, "edges": []}
    plan = {"nodes": [_node("c1")], "edges": []}
    graph = agent.parse_final_output({}, plan, "not json")
    assert set(graph["nodes"]) == {"c1"}
