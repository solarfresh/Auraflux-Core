from typing import Any, Dict

from auraflux_core.canvases.schemas import ConceptualEdgeType, ConceptualNodeType

# Uniform mapping: propositions land as CONCEPT, extension questions as QUERY,
# connected with REF edges. LINK is reserved and may be removed later.
GRAPH_QUERY_PROPOSITION_NODE_TYPE = ConceptualNodeType.CONCEPT
GRAPH_QUERY_QUESTION_NODE_TYPE = ConceptualNodeType.QUERY
GRAPH_QUERY_EDGE_TYPE = ConceptualEdgeType.REF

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
                "required": ["id", "label", "type"],
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string", "minLength": 1},
                    "type": {
                        "type": "string",
                        "enum": [
                            GRAPH_QUERY_PROPOSITION_NODE_TYPE.value,
                            GRAPH_QUERY_QUESTION_NODE_TYPE.value,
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
                "required": ["source", "target", "type"],
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": [GRAPH_QUERY_EDGE_TYPE.value],
                    },
                    "rationale": {"type": "string"},
                },
            },
        },
    },
}

GRAPH_QUERY_SYSTEM_PROMPT_EN = (
    "You are a senior graph architect (GraphQueryAgent) responsible for landing "
    "exploration results onto the canvas graph and validating their structure.\n"
    "Map every proposition uniformly to a CONCEPT node and its following "
    "extension question to a QUERY node, connected with REF edges. "
    "Do not split node types by inference, hypothesis, or claim.\n"
    "Reply in the language of the input query. Output JSON only."
)

GRAPH_QUERY_PLAN_TEMPLATE = (
    "Source query node: {source_node}\n"
    "Exploration proposals: {proposals}\n\n"
    "Land each proposal onto the graph:\n"
    "1. Map the proposition to a CONCEPT node (label and content from the proposition).\n"
    "2. Map the extension question to a QUERY node.\n"
    "3. Connect source query -> CONCEPT and CONCEPT -> QUERY with REF edges.\n"
    "4. Keep qualified proposals only; discard unqualified ones.\n"
    "Output JSON with nodes and edges only."
)

GRAPH_QUERY_PLAN_REFINE_TEMPLATE = (
    "Source query node: {source_node}\n"
    "Previous plan output: {plan_output}\n"
    "Validation warnings: {validation_warnings}\n\n"
    "Fix the nodes and edges so validation passes: proposition nodes are CONCEPT, "
    "question nodes are QUERY, all edges are REF, and every node is connected. "
    "Output JSON with nodes and edges only."
)
