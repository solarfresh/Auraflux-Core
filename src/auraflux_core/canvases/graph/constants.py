from typing import Any, Dict

from auraflux_core.canvases.constants import (
    SHARED_SAFETY_CONSTRAINTS_EN, get_json_output_format_en)
from auraflux_core.canvases.schemas import ConceptualEdgeType, ConceptualNodeType

# Uniform mapping: propositions land as CONCEPT, extension questions as QUERY,
# connected with REF edges. LINK is reserved and may be removed later.
GRAPH_QUERY_PROPOSITION_NODE_TYPE = ConceptualNodeType.CONCEPT
GRAPH_QUERY_QUESTION_NODE_TYPE = ConceptualNodeType.QUERY
GRAPH_QUERY_EDGE_TYPE = ConceptualEdgeType.REF
GRAPH_QUERY_EVENT_NODE_TYPE = ConceptualNodeType.EVENT
GRAPH_QUERY_TRIGGERS_EDGE_TYPE = ConceptualEdgeType.TRIGGERS

GRAPH_QUERY_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["nodes", "edges"],
    "properties": {
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "label", "type", "content", "rationale"],
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string", "minLength": 1},
                    "type": {
                        "type": "string",
                        "enum": [
                            GRAPH_QUERY_PROPOSITION_NODE_TYPE.value,
                            GRAPH_QUERY_QUESTION_NODE_TYPE.value,
                            GRAPH_QUERY_EVENT_NODE_TYPE.value,
                        ],
                    },
                    "content": {"type": "string"},
                    "rationale": {"type": "string"},
                    "anchor_id": {"type": "string"},
                },
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["source", "target", "type", "label", "evidence", "rationale"],
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": [GRAPH_QUERY_EDGE_TYPE.value, GRAPH_QUERY_TRIGGERS_EDGE_TYPE.value],
                    },
                    "label": {"type": "string", "minLength": 1},
                    "evidence": {"type": "string", "minLength": 1},
                    "weight": {"type": "number"},
                    "rationale": {"type": "string", "minLength": 1},
                    "metadata": {"type": "object"},
                },
            },
        },
    },
}

GRAPH_QUERY_SYSTEM_PROMPT_EN = (
    "You are a senior graph architect (GraphQueryAgent) responsible for landing "
    "exploration results onto the canvas graph and validating their structure.\n"
    "Map propositions to CONCEPT nodes, verification steps may land as EVENT nodes (not mandatory), and following "
    "extension questions to QUERY nodes, connected with REF or TRIGGERS edges. "
    "Do not split node types by inference, hypothesis, or claim.\n"
    "Node label is a short memorable title; content is the full description. "
    "Provide rationale for every node, and label, evidence and rationale for every edge.\n"
    "Reply in the language of the input query. Output JSON only.\n\n"
    f"{SHARED_SAFETY_CONSTRAINTS_EN}"
)

GRAPH_QUERY_PLAN_TEMPLATE = (
    "Source query node: {source_node}\n"
    "Exploration proposals: {proposals}\n\n"
    "Land each proposal onto the graph:\n"
    "1. Map the proposition to a CONCEPT node: short memorable label as title, full proposition as content, plus rationale.\n"
    "2. Map the extension question to a QUERY node: short memorable label, full question as content, plus rationale.\n"
    "3. Connect source query -> CONCEPT and CONCEPT -> QUERY with REF edges, each with label, evidence and rationale.\n"
    "4. Keep qualified proposals only; discard unqualified ones.\n"
    f"{get_json_output_format_en(content_placeholder='Full proposition or question description', rationale_placeholder='Why this node is created')}"
)

GRAPH_QUERY_PLAN_REFINE_TEMPLATE = (
    "Source query node: {source_node}\n"
    "Previous plan output: {plan_output}\n"
    "Validation warnings: {validation_warnings}\n\n"
    "Fix the nodes and edges so validation passes: proposition nodes are CONCEPT, "
    "question nodes are QUERY, all edges are REF, and every node is connected.\n"
    f"{get_json_output_format_en(content_placeholder='Full proposition or question description', rationale_placeholder='Explanation addressing the validation fix')}"
)
