from typing import Literal

from pydantic import Field, NonNegativeInt

from auraflux_core.canvases.framing.concept.constants import (
    DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_REFINE_TEMPLATE,
    DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_STAGE_OUTPUT_SCHEMA,
    DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_TEMPLATE,
    DEFAULT_CONCEPT_FRAMING_AGENT_SYSTEM_PROMPT_EN,
    DEFAULT_CONCEPT_FRAMING_AGENT_SYSTEM_PROMPT_ZH,
)
from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.core.schemas.messages import (
    OutputFormat,
    PromptConfig,
    StageSpec,
    SystemPromptSpec,
)


class ConceptFramingAgentConfig(AgentConfig):
    """Configuration for ConceptFramingAgent."""

    name: str = "ConceptFramingAgent"
    output_format: Literal["TEXT", "JSON"] = "JSON"
    pipeline_name: Literal["direct", "plan_and_execute"] = "plan_and_execute"
    prompt_config: PromptConfig = Field(
        default_factory=lambda: PromptConfig(
            system=SystemPromptSpec(
                templates={
                    "zh": DEFAULT_CONCEPT_FRAMING_AGENT_SYSTEM_PROMPT_ZH,
                    "en": DEFAULT_CONCEPT_FRAMING_AGENT_SYSTEM_PROMPT_EN,
                    "default": DEFAULT_CONCEPT_FRAMING_AGENT_SYSTEM_PROMPT_EN,
                }
            ),
            stages={
                "plan": StageSpec(
                    templates={"default": DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_TEMPLATE},
                    template_variables={
                        "source_node": "The source CONCEPT node to be framed into 1-hop targets.",
                        "nearby_context": "Optional read-only 1-hop neighborhood context around the CONCEPT node.",
                    },
                    output_format=OutputFormat.JSON,
                    output_schema=DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_STAGE_OUTPUT_SCHEMA,
                ),
                "plan_refinement": StageSpec(
                    templates={"default": DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_REFINE_TEMPLATE},
                    template_variables={
                        "source_node": "The source CONCEPT node to be framed into 1-hop targets.",
                        "nearby_context": "Optional read-only 1-hop neighborhood context around the CONCEPT node.",
                        "plan_output": "The output generated from the previous planning stage.",
                        "validation_warnings": "Validation error reasons and warnings.",
                    },
                    output_format=OutputFormat.JSON,
                    output_schema=DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_STAGE_OUTPUT_SCHEMA,
                ),
            },
        )
    )
    max_refine_retries: int = Field(default=3, ge=0)
    max_tokens: NonNegativeInt = 32768
    temperature: float = 0.0