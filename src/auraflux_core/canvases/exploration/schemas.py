from typing import Any, Dict, Literal

from pydantic import Field, NonNegativeInt

from auraflux_core.canvases.exploration.constants import (
    FORWARD_EXPLORATION_QUERY_PLAN_REFINE_TEMPLATE,
    FORWARD_EXPLORATION_QUERY_PLAN_TEMPLATE,
    FORWARD_EXPLORATION_QUERY_SYNTHESIS_TEMPLATE,
    FORWARD_EXPLORATION_QUERY_SYSTEM_PROMPT_EN,
    CONCEPT_EXPLORE_PLAN_REFINE_TEMPLATE,
    CONCEPT_EXPLORE_PLAN_TEMPLATE,
    CONCEPT_EXPLORE_SYNTHESIS_TEMPLATE,
    CONCEPT_EXPLORE_SYSTEM_PROMPT_EN)
from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.core.schemas.messages import (OutputFormat, PromptConfig,
                                                 StageSpec, SystemPromptSpec)

PLAN_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "maxItems": 2,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["perspective", "sub_question"],
                "properties": {
                    "perspective": {"type": "string", "minLength": 1},
                    "sub_question": {"type": "string", "minLength": 1},
                },
            },
        }
    },
}

PLAN_REFINE_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdicts"],
    "properties": {
        "verdicts": {
            "type": "array",
            "maxItems": 2,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["item_id", "verdict"],
                "properties": {
                    "item_id": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["qualified", "rejected"]},
                },
            },
        }
    },
}

SYNTHESIS_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["proposals"],
    "properties": {
        "proposals": {
            "type": "array",
            "maxItems": 2,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["type", "proposition", "extension_question"],
                "properties": {
                    "type": {"type": "string", "enum": ["inference", "hypothesis", "claim"]},
                    "proposition": {"type": "string", "minLength": 1},
                    "extension_question": {"type": "string", "minLength": 1},
                },
            },
        }
    },
}


class ForwardExplorationQueryAgentConfig(AgentConfig):
    """Configuration for ForwardExplorationQueryAgent."""
    name: str = 'ForwardExplorationQueryAgent'
    output_format: Literal['TEXT', 'JSON'] = 'JSON'
    pipeline_name: Literal['direct', 'plan_and_execute'] = 'plan_and_execute'
    prompt_config: PromptConfig = Field(
        default_factory=lambda: PromptConfig(
            system=SystemPromptSpec(
                templates={'default': FORWARD_EXPLORATION_QUERY_SYSTEM_PROMPT_EN}
            ),
            stages={
                'plan': StageSpec(
                    templates={'default': FORWARD_EXPLORATION_QUERY_PLAN_TEMPLATE},
                    template_variables={
                        "query": "The target query to decompose.",
                        "context": "Read-only neighborhood context descriptions.",
                    },
                    output_format=OutputFormat.JSON,
                    output_schema=PLAN_OUTPUT_SCHEMA,
                ),
                'plan_refinement': StageSpec(
                    templates={'default': FORWARD_EXPLORATION_QUERY_PLAN_REFINE_TEMPLATE},
                    template_variables={
                        "query": "The target query.",
                        "items": "Framing items to audit, each with item_id and sub_question.",
                        "audit_feedback": "Correction guidance when a previous audit output was invalid.",
                    },
                    output_format=OutputFormat.JSON,
                    output_schema=PLAN_REFINE_OUTPUT_SCHEMA,
                ),
                'synthesis': StageSpec(
                    templates={'default': FORWARD_EXPLORATION_QUERY_SYNTHESIS_TEMPLATE},
                    template_variables={
                        "query": "The target query.",
                        "kept_framing_items": "Qualified framing items from the audit.",
                        "context": "Read-only neighborhood context descriptions.",
                    },
                    output_format=OutputFormat.JSON,
                    output_schema=SYNTHESIS_OUTPUT_SCHEMA,
                ),
            },
        )
    )
    max_refine_retries: int = Field(default=2, ge=0)
    audit_validation_retries: int = Field(default=1, ge=0)
    max_tokens: NonNegativeInt = 32768
    temperature: float = 0.0


CONCEPT_SYNTHESIS_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["proposals"],
    "properties": {
        "proposals": {
            "type": "array",
            "maxItems": 2,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["type", "proposition", "extension_question"],
                "properties": {
                    "type": {"type": "string", "enum": ["deepening", "questioning", "supporting"]},
                    "proposition": {"type": "string", "minLength": 1},
                    "extension_question": {"type": "string", "minLength": 1},
                },
            },
        }
    },
}


class ConceptExploreAgentConfig(AgentConfig):
    """Configuration for ConceptExplore, sharing ForwardExplorationQueryAgent."""
    name: str = 'ConceptExploreAgent'
    output_format: Literal['TEXT', 'JSON'] = 'JSON'
    pipeline_name: Literal['direct', 'plan_and_execute'] = 'plan_and_execute'
    prompt_config: PromptConfig = Field(
        default_factory=lambda: PromptConfig(
            system=SystemPromptSpec(templates={'default': CONCEPT_EXPLORE_SYSTEM_PROMPT_EN}),
            stages={
                'plan': StageSpec(
                    templates={'default': CONCEPT_EXPLORE_PLAN_TEMPLATE},
                    template_variables={"target": "The target proposition.", "context": "Read-only neighborhood context."},
                    output_format=OutputFormat.JSON,
                    output_schema=PLAN_OUTPUT_SCHEMA,
                ),
                'plan_refinement': StageSpec(
                    templates={'default': CONCEPT_EXPLORE_PLAN_REFINE_TEMPLATE},
                    template_variables={"target": "The target proposition.", "items": "Items to audit.", "audit_feedback": "Correction guidance when a previous audit output was invalid."},
                    output_format=OutputFormat.JSON,
                    output_schema=PLAN_REFINE_OUTPUT_SCHEMA,
                ),
                'synthesis': StageSpec(
                    templates={'default': CONCEPT_EXPLORE_SYNTHESIS_TEMPLATE},
                    template_variables={"target": "The target proposition.", "kept_framing_items": "Qualified items.", "context": "Read-only neighborhood context."},
                    output_format=OutputFormat.JSON,
                    output_schema=CONCEPT_SYNTHESIS_OUTPUT_SCHEMA,
                ),
            },
        )
    )
    max_refine_retries: int = Field(default=2, ge=0)
    audit_validation_retries: int = Field(default=1, ge=0)
    max_tokens: NonNegativeInt = 32768
    temperature: float = 0.0
