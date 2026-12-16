"""Contract tests: a new canvas action/agent must satisfy these or fail here.

Covers the three silent-loss classes seen in production: handoff fields
dropped between agents, stage templates without an output-format section,
and forward envelopes missing proposals/termination_reason.
"""

import pytest

from auraflux_core.canvases.boundary.schemas import BoundaryAgentConfig
from auraflux_core.canvases.constants import ACTION_SPECS
from auraflux_core.canvases.decomposition.schemas import DecompositionAgentConfig
from auraflux_core.canvases.exploration.schemas import (
    ConceptExploreAgentConfig,
    QueryExploreAgentConfig,
)
from auraflux_core.canvases.graph.schemas import GraphAgentConfig
from auraflux_core.canvases.hypothesis_analysis.schemas import (
    HypothesisAnalysisAgentConfig,
)
from auraflux_core.canvases.logic_critique.schemas import LogicCritiqueAgentConfig
from auraflux_core.canvases.orchestrators import _next_forward_graph
from auraflux_core.canvases.probe.schemas import (
    ConceptProbeAgentConfig,
    QueryProbeAgentConfig,
)
from auraflux_core.core.orchestrators.state import ExecutionStep, OrchestratorState

CANVAS_AGENT_CONFIGS = [
    QueryExploreAgentConfig,
    ConceptExploreAgentConfig,
    QueryProbeAgentConfig,
    ConceptProbeAgentConfig,
    GraphAgentConfig,
    DecompositionAgentConfig,
    BoundaryAgentConfig,
    HypothesisAnalysisAgentConfig,
    LogicCritiqueAgentConfig,
]

FORWARD_ACTIONS = [
    (action, required)
    for action, (required, flow) in ACTION_SPECS.items()
    if flow == "forward_graph"
]


@pytest.mark.parametrize("action,required", FORWARD_ACTIONS)
def test_forward_handoff_preserves_routing_fields(action, required):
    # Simulate the first agent having run as plan_and_execute: payload is
    # the serialized step context, caller payload nested under "input".
    caller_payload = {
        "action_type": action,
        "source_node": {"id": "src-1", "label": "L"},
        "nearby_context": "ctx",
    }
    state = OrchestratorState()
    state.payload = {"input": caller_payload, "initial_plan": {}}
    state.history = [
        ExecutionStep(actor_name=required[0], method_name="step", input_params={})
    ]
    envelope = {"termination_reason": "completed", "proposals": [{"proposition": "p"}]}
    assert _next_forward_graph(state, {}, envelope, required) == "GraphAgent"
    assert state.payload["action_type"] == action
    assert state.payload["source_node"] == {"id": "src-1", "label": "L"}
    assert state.payload["proposals"] == envelope["proposals"]


@pytest.mark.parametrize("config_cls", CANVAS_AGENT_CONFIGS)
def test_stage_templates_declare_output_format(config_cls):
    config = config_cls(provider="p", model="m")
    for stage_name, stage in config.prompt_config.stages.items():
        for template in stage.templates.values():
            assert "OUTPUT FORMAT" in template.upper() or "Output JSON" in template, (
                f"{config_cls.__name__}.{stage_name} template lacks an "
                "output-format section"
            )


def test_forward_envelope_shape():
    from auraflux_core.canvases.exploration.agents import QueryExploreAgent
    from auraflux_core.canvases.probe.agents import QueryProbeAgent

    explore = QueryExploreAgent.__new__(QueryExploreAgent)
    result = explore.parse_final_output({}, {"raw_items": []}, "")
    assert set(result) == {"proposals", "termination_reason"}

    probe = QueryProbeAgent.__new__(QueryProbeAgent)
    from unittest.mock import MagicMock

    probe.config = MagicMock()
    probe.config.name = "QueryProbeAgent"
    parsed = probe.parse_direct_result(
        probe, '{"result": null, "termination_reason": "no_signal"}'
    )
    assert parsed["termination_reason"] == "no_signal"
    assert "proposals" in parsed


def test_graph_prompt_judges_type_by_description():
    from auraflux_core.canvases.graph.constants import (
        GRAPH_EDGE_SPEC_EN, GRAPH_EDGE_TYPES, GRAPH_NODE_SPEC_EN,
        GRAPH_NODE_TYPES, GRAPH_PLAN_REFINE_TEMPLATE,
        GRAPH_PLAN_TEMPLATE, GRAPH_SYSTEM_PROMPT_EN)

    # Descriptions cover exactly the producible types, with the EVENT
    # criterion and the general CONCEPT criterion.
    for node_type in GRAPH_NODE_TYPES:
        assert f"[{node_type.value}]" in GRAPH_NODE_SPEC_EN
    for absent in ("[OUTCOME]", "[ENTITY]", "[RESOURCE]", "[INSIGHT]"):
        assert absent not in GRAPH_NODE_SPEC_EN
    assert "state transition" in GRAPH_NODE_SPEC_EN
    assert "scope or premises" in GRAPH_NODE_SPEC_EN
    assert "Definitions, criteria, timing rules, and principles are CONCEPT" in GRAPH_NODE_SPEC_EN
    assert GRAPH_NODE_SPEC_EN in GRAPH_SYSTEM_PROMPT_EN
    for edge_type in GRAPH_EDGE_TYPES:
        assert f"[{edge_type.value}]" in GRAPH_EDGE_SPEC_EN
    assert GRAPH_EDGE_SPEC_EN in GRAPH_SYSTEM_PROMPT_EN

    # No step-to-type mapping anywhere in the Graph prompts.
    for text in (GRAPH_SYSTEM_PROMPT_EN, GRAPH_PLAN_TEMPLATE, GRAPH_PLAN_REFINE_TEMPLATE):
        for mapping in ("Map the proposition", "Map the extension question",
                        "verification steps may land", "proposition nodes are CONCEPT",
                        "question nodes are QUERY", "all edges are REF"):
            assert mapping not in text
