from typing import Literal

from pydantic import Field, NonNegativeInt

from auraflux_core.canvases.graph.query.constants import (
    GRAPH_QUERY_OUTPUT_SCHEMA, GRAPH_QUERY_PLAN_REFINE_TEMPLATE,
    GRAPH_QUERY_PLAN_TEMPLATE, GRAPH_QUERY_SYSTEM_PROMPT_EN)
from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.core.schemas.messages import (OutputFormat, PromptConfig,
                                                 StageSpec, SystemPromptSpec)


class GraphQueryAgentConfig(AgentConfig):
    """Configuration for GraphQueryAgent (Graph Architect & Validator)."""
    name: str = 'GraphQueryAgent'
    output_format: Literal['TEXT', 'JSON'] = 'JSON'
    pipeline_name: Literal['direct', 'plan_and_execute'] = 'plan_and_execute'
    prompt_config: PromptConfig = Field(
        default_factory=lambda: PromptConfig(
            system=SystemPromptSpec(
                templates={'default': GRAPH_QUERY_SYSTEM_PROMPT_EN}
            ),
            stages={
                'plan': StageSpec(
                    templates={'default': GRAPH_QUERY_PLAN_TEMPLATE},
                    template_variables={
                        "source_node": "The source QUERY node proposals attach to.",
                        "proposals": "Exploration proposals to land on the graph.",
                    },
                    output_format=OutputFormat.JSON,
                    output_schema=GRAPH_QUERY_OUTPUT_SCHEMA,
                ),
                'plan_refinement': StageSpec(
                    templates={'default': GRAPH_QUERY_PLAN_REFINE_TEMPLATE},
                    template_variables={
                        "source_node": "The source QUERY node.",
                        "plan_output": "Previous nodes/edges output.",
                        "validation_warnings": "Graph validation errors to fix.",
                    },
                    output_format=OutputFormat.JSON,
                    output_schema=GRAPH_QUERY_OUTPUT_SCHEMA,
                ),
            },
        )
    )
    max_refine_retries: int = Field(default=2, ge=0)
    max_tokens: NonNegativeInt = 32768
    temperature: float = 0.0
