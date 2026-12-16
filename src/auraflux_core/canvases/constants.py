import json
from typing import Any, Dict, Tuple

# Canvas action payload contract (single source of truth for new actions):
# - Chess sends payload as {action_type, source_node, nearby_context}.
#   action_type is required; the router rejects missing/unknown values.
# - Agents read the neutral fields target/context, mapped from
#   source_node (content, then label) and nearby_context in each agent's
#   context builder. Do not add node-type-specific aliases (query,
#   proposition, neighbor_context, ...): one name per concept, so a new
#   node type reuses the same fields instead of forking the contract.
# - forward_graph actions return an envelope {proposals,
#   termination_reason}; only "completed" with proposals advances to
#   GraphAgent. The handoff payload keeps action_type, source_node, and
#   proposals.
#
# action_type -> (required agents in order, flow helper name)
ACTION_SPECS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "DecompositionAgent": (("DecompositionAgent",), "single"),
    "HypothesisAnalysisAgent": (("HypothesisAnalysisAgent",), "single"),
    "BoundaryAgent": (("BoundaryAgent",), "single"),
    "LogicCritiqueAgent": (("LogicCritiqueAgent",), "single"),
    "QueryProbe": (("QueryProbeAgent", "GraphAgent"), "forward_graph"),
    "ConceptProbe": (("ConceptProbeAgent", "GraphAgent"), "forward_graph"),
    "ConceptExplore": (("ConceptExploreAgent", "GraphAgent"), "forward_graph"),
    "QueryExplore": (
        ("QueryExploreAgent", "GraphAgent"),
        "forward_graph",
    ),
}


def get_expected_json_format_en(example: Dict[str, Any]) -> str:
    """Shared output-format section for canvas stage templates.

    Built from a plain dict via json.dumps, then braces are doubled so the
    section can sit inside a str.format template without f-string brace
    errors. Wording follows the knowledge extraction prompts: a single
    JSON object, never a top-level array.
    """
    keys = " and ".join(f"'{key}'" for key in example)
    body = json.dumps(example, indent=2, ensure_ascii=False)
    escaped = body.replace("{", "{{").replace("}", "}}")
    return (
        "### REQUIRED OUTPUT FORMAT (JSON)\n"
        f"CRITICAL: Your output MUST be a SINGLE JSON OBJECT containing {keys}. "
        "DO NOT return a top-level JSON Array/List [].\n\n"
        f"{escaped}\n\n"
    )


def get_json_output_format_en(content_placeholder: str, rationale_placeholder: str) -> str:
    return (
        "### Required Output JSON Format:\n"
        "```json\n"
        "{{\n"
        '  "nodes": [\n'
        '    {{\n'
        '      "id": "unique_english_id",\n'
        '      "label": "Localized Label",\n'
        '      "type": "EVENT",\n'
        f'     "content": "{content_placeholder}",\n'
        f'     "rationale": "{rationale_placeholder}"\n'
        '    }}\n'
        '  ],\n'
        '  "edges": [\n'
        '    {{\n'
        '      "source": "<Exact ID of source_node>",\n'
        '      "target": "unique_english_id",\n'
        '      "type": "TRIGGERS",\n'
        '      "rationale": "Logic explaining why this edge connects source and target"\n'
        '    }}\n'
        '  ]\n'
        "}}\n"
        "```"
    )

SHARED_SAFETY_CONSTRAINTS_EN = (
    "### Safety & Parsing Constraints:\n"
    "- Strictly Prohibit LaTeX: Do NOT output backslashes, dollar signs, or mathematical escape sequences.\n"
    "- Plain Text Standard: All labels and attributes must use plain text and standard punctuation only."
)

NODE_SPEC_EN = (
    "### Node Types:\n"
    "- [EVENT]: Specific occurrences, actions, interactions, or observed phenomena.\n"
    "- [OUTCOME]: Final results or proven hypotheses.\n"
    "- [BOUNDARY]: Constraints, limitations, or scope.\n"
    "- [ENTITY]: Subjects, instruments, agents, or tools.\n"
    "- [RESOURCE]: External evidence items or documents.\n"
    "- [CONCEPT]: Propositions, hypotheses, or directions temporarily held in thinking.\n"
    "- [INSIGHT]: Synthesis from analysis or reflection.\n"
    "- [QUERY]: Research gap or unanswered need-to-know.\n"
)
