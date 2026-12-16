from typing import Any, Dict

from auraflux_core.canvases.constants import (
    SHARED_SAFETY_CONSTRAINTS_EN, get_json_output_format_en)
from auraflux_core.canvases.schemas import ConceptualEdgeType, ConceptualNodeType

# Node type is judged from the type descriptions below, not from which
# step produced the content: a step-to-type mapping is rigid and can
# never cover every case. LINK is reserved.
GRAPH_NODE_TYPES = [ConceptualNodeType.CONCEPT, ConceptualNodeType.QUERY,
                    ConceptualNodeType.EVENT, ConceptualNodeType.BOUNDARY]
GRAPH_EDGE_TYPES = [ConceptualEdgeType.REF, ConceptualEdgeType.TRIGGERS,
                    ConceptualEdgeType.CONSTRAINS]

GRAPH_NODE_SPEC_EN = (
    "### Node Types (judge each node's type from these descriptions):\n"
    "- [CONCEPT]: A proposition, hypothesis, or direction temporarily held in thinking. "
    "Definitions, criteria, timing rules, and principles are CONCEPT.\n"
    "- [QUERY]: An unresolved question or need-to-know that following work should answer.\n"
    "- [EVENT]: A concrete occurrence that has happened or will happen, carrying a time "
    "or a state transition. Talking about an event is not an event.\n"
    "- [BOUNDARY]: A limit on the scope or premises of the thinking: what is inside the "
    "scope, what is excluded, and where a conclusion stops applying when its premises "
    "no longer hold.\n"
)

GRAPH_EDGE_SPEC_EN = (
    "### Edge Types (judge each edge's type from these descriptions):\n"
    "- [REF]: The source refers to, is based on, or points to the target as relevant "
    "context, without causing or constraining it.\n"
    "- [TRIGGERS]: The source brings about or leads to the target, through a causal or "
    "temporal triggering relation.\n"
    "- [CONSTRAINS]: The source limits the scope or premises within which the target "
    "holds; the target is valid only inside that limit.\n"
)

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
    "Judge each node's type from the node type descriptions below, not from which step "
    "produced the content, and each edge's type from the edge type descriptions.\n"
    "Node label is a short memorable title; content is the full description. "
    "Provide rationale for every node, and label, evidence and rationale for every edge.\n"
    "Reply in the language of the input. Output JSON only.\n\n"
    f"{GRAPH_NODE_SPEC_EN}"
    f"{GRAPH_EDGE_SPEC_EN}"
    f"{SHARED_SAFETY_CONSTRAINTS_EN}"
)

GRAPH_PLAN_TEMPLATE = (
    "Source node: {source_node}\n"
    "Exploration proposals: {proposals}\n\n"
    "Land each proposal onto the graph:\n"
    "1. Create one node per landed item: short memorable label as title, full description as content, plus rationale. "
    "Judge the node type from the node type descriptions, not from which part of the proposal it came from.\n"
    "2. Connect the source node and the new nodes with edges judged from the edge type descriptions, each with label, evidence and rationale, "
    "so every new node is reachable from the source node.\n"
    "3. Output new nodes only: do NOT include the source node in nodes. Set each node's anchor_id to the id of the node "
    "it hangs from (the source node id, or another new node's id), and use the exact source node id as the edge source "
    "for edges leaving the source node.\n"
    "4. Keep qualified proposals only; discard unqualified ones.\n"
    f"{get_json_output_format_en(content_placeholder='Full node description', rationale_placeholder='Why this node is created')}"
)

GRAPH_PLAN_REFINE_TEMPLATE = (
    "Source node: {source_node}\n"
    "Previous plan output: {plan_output}\n"
    "Validation warnings: {validation_warnings}\n\n"
    "Fix the nodes and edges so validation passes. Re-judge each node's and edge's type from the type descriptions "
    "when a type looks wrong, and make sure every node is connected. "
    "Output new nodes only: do NOT include the source node in nodes; set each node's anchor_id to the id of the node "
    "it hangs from, and use the exact source node id as the edge source for edges leaving the source node.\n"
    f"{get_json_output_format_en(content_placeholder='Full node description', rationale_placeholder='Explanation addressing the validation fix')}"
)
