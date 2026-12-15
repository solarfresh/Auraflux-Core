from typing import Any, Dict

from auraflux_core.canvases.constants import (
    NODE_SPEC_EN, SHARED_SAFETY_CONSTRAINTS_EN, get_json_output_format_en)
from auraflux_core.canvases.schemas import ConceptualEdgeType, ConceptualNodeType

# Uniform mapping: propositions land as CONCEPT, extension questions as QUERY,
# connected with REF edges. LINK is reserved and may be removed later.
GRAPH_NODE_TYPES = [ConceptualNodeType.CONCEPT, ConceptualNodeType.QUERY, ConceptualNodeType.EVENT]
GRAPH_EDGE_TYPES = [ConceptualEdgeType.REF, ConceptualEdgeType.TRIGGERS]

GRAPH_OUTPUT_SCHEMA: Dict[str, Any] = {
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
"enum": [node_type.value for node_type in GRAPH_NODE_TYPES],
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
                        "enum": [edge_type.value for edge_type in GRAPH_EDGE_TYPES],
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

GRAPH_SYSTEM_PROMPT_EN = (
    "You are a senior graph architect responsible for landing "
    "exploration results onto the canvas graph and validating their structure.\n"
    "Map propositions to CONCEPT nodes, verification steps may land as EVENT nodes (not mandatory), and following "
    "extension questions to QUERY nodes, connected with REF or TRIGGERS edges. "
    "Do not split node types by inference, hypothesis, or claim.\n"
    "Node label is a short memorable title; content is the full description. "
    "Provide rationale for every node, and label, evidence and rationale for every edge.\n"
    "Reply in the language of the input. Output JSON only.\n\n"
    f"{NODE_SPEC_EN}"
    f"{SHARED_SAFETY_CONSTRAINTS_EN}"
)

GRAPH_PLAN_TEMPLATE = (
    "Source node: {source_node}\n"
    "Exploration proposals: {proposals}\n\n"
    "Land each proposal onto the graph:\n"
    "1. Map the proposition to a CONCEPT node: short memorable label as title, full proposition as content, plus rationale.\n"
    "2. Map the extension question to a QUERY node: short memorable label, full question as content, plus rationale.\n"
    "3. Connect source query -> CONCEPT and CONCEPT -> QUERY with REF edges, each with label, evidence and rationale.\n"
    "4. Output new nodes only: do NOT include the source node in nodes. Set each CONCEPT anchor_id to the source node id, each QUERY anchor_id to its CONCEPT node id, and use the exact source node id as the edge source.\n"
    "5. Keep qualified proposals only; discard unqualified ones.\n"
    f"{get_json_output_format_en(content_placeholder='Full proposition or question description', rationale_placeholder='Why this node is created')}"
)

GRAPH_PLAN_REFINE_TEMPLATE = (
    "Source node: {source_node}\n"
    "Previous plan output: {plan_output}\n"
    "Validation warnings: {validation_warnings}\n\n"
    "Fix the nodes and edges so validation passes: proposition nodes are CONCEPT, "
    "question nodes are QUERY, all edges are REF, and every node is connected. "
    "Output new nodes only: do NOT include the source node in nodes; set CONCEPT anchor_id to the source node id, QUERY anchor_id to its CONCEPT node id, and use the exact source node id as the edge source.\n"
    f"{get_json_output_format_en(content_placeholder='Full proposition or question description', rationale_placeholder='Explanation addressing the validation fix')}"
)
