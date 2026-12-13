from typing import Any, Dict, Literal

from pydantic import Field, NonNegativeInt

from auraflux_core.canvases.probe.constants import (
    CONCEPT_PROBE_SYSTEM_PROMPT_EN, CONCEPT_PROBE_TEMPLATE,
    SIGNAL_PROBING_QUERY_SYSTEM_PROMPT_EN, SIGNAL_PROBING_QUERY_TEMPLATE)
from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.core.schemas.messages import (OutputFormat, PromptConfig,
                                                 StageSpec, SystemPromptSpec)

PROBE_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["result", "termination_reason"],
    "properties": {
        "result": {
            "type": ["object", "null"],
            "additionalProperties": False,
            "required": ["probe_goal_summary", "steps"],
            "properties": {
                "probe_goal_summary": {"type": "string", "minLength": 1},
                "steps": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "step_order", "prerequisite", "action",
                            "observable_signal_and_criterion",
                        ],
                        "properties": {
                            "step_order": {"type": "integer", "minimum": 1, "maximum": 3},
                            "prerequisite": {"type": "string", "minLength": 1},
                            "action": {"type": "string", "minLength": 1},
                            "observable_signal_and_criterion": {"type": "string", "minLength": 1},
                            "control_boundary": {"type": "string"},
                        },
                    },
                },
            },
        },
        "termination_reason": {"type": "string", "enum": ["completed", "no_signal"]},
    },
}


class SignalProbingQueryAgentConfig(AgentConfig):
    """Configuration for SignalProbingQueryAgent."""
    name: str = 'SignalProbingQueryAgent'
    output_format: Literal['TEXT', 'JSON'] = 'JSON'
    pipeline_name: Literal['direct', 'plan_and_execute'] = 'direct'
    prompt_config: PromptConfig = Field(
        default_factory=lambda: PromptConfig(
            system=SystemPromptSpec(
                templates={'default': SIGNAL_PROBING_QUERY_SYSTEM_PROMPT_EN}
            ),
            stages={
                'probe': StageSpec(
                    templates={'default': SIGNAL_PROBING_QUERY_TEMPLATE},
                    template_variables={
                        "target": "The target query to probe.",
                        "context": "Read-only neighborhood context descriptions.",
                    },
                    output_format=OutputFormat.JSON,
                    output_schema=PROBE_OUTPUT_SCHEMA,
                ),
            },
        )
    )
    max_tokens: NonNegativeInt = 32768
    temperature: float = 0.0


class ConceptProbeAgentConfig(AgentConfig):
    """Configuration for ConceptProbe (shared probe class)."""
    name: str = 'ConceptProbeAgent'
    output_format: Literal['TEXT', 'JSON'] = 'JSON'
    pipeline_name: Literal['direct', 'plan_and_execute'] = 'direct'
    prompt_config: PromptConfig = Field(
        default_factory=lambda: PromptConfig(
            system=SystemPromptSpec(
                templates={'default': CONCEPT_PROBE_SYSTEM_PROMPT_EN}
            ),
            stages={
                'probe': StageSpec(
                    templates={'default': CONCEPT_PROBE_TEMPLATE},
                    template_variables={
                        "target": "The target proposition to verify.",
                        "context": "Read-only neighborhood context descriptions.",
                    },
                    output_format=OutputFormat.JSON,
                    output_schema=PROBE_OUTPUT_SCHEMA,
                ),
            },
        )
    )
    max_tokens: NonNegativeInt = 32768
    temperature: float = 0.0
