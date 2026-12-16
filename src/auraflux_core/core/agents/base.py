import json
import time
from abc import ABC
from copy import deepcopy
from typing import Any, Dict, Generator, List, Optional

from auraflux_core.core.agents.pipelines.base import (BaseAgentPipeline,
                                                      PipelineRegistry)
from auraflux_core.core.clients.client_manager import ClientManager
from auraflux_core.core.configs.logging_config import get_logger
from auraflux_core.core.messages import PromptFormatter
from auraflux_core.core.parsers import OutputParser
from auraflux_core.core.protocols.clients import ClientManagerProtocol
from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.core.schemas.clients import LLMRequest, LLMResponse
from auraflux_core.core.schemas.messages import Message
from auraflux_core.core.tools import ToolExecutor

logger = get_logger(__name__)


class BaseAgent(ABC):
    """
    Base class for all agents in the Auraflux system.

    Provides infrastructure capabilities (LLM clients, PromptFormatter, OutputParser, ToolExecutor)
    and delegates execution flow control to a stateless BasePipeline strategy.
    """
    def __init__(self, config: AgentConfig, client_manager: ClientManagerProtocol):
        self.config = config
        self.client_manager = client_manager

        self.prompt_formatter = PromptFormatter(
            config=self.config,
        )

        self.tool_executor = ToolExecutor(
            tools=self.config.tools or [],
            tool_call_protocol=self.config.tool_call_protocol
        )

        self.output_parser = OutputParser()

        # Pipeline selection: config.pipeline_name (e.g. "plan_and_execute")
        # resolves via PipelineRegistry to a pipeline instance. Execution
        # stage methods (_execute_*) live on the pipeline, not on the agent;
        # the agent only provides handler hooks (get_plan_context, etc.).
        pipeline_name = getattr(self.config, "pipeline_name", "direct")
        self.pipeline: BaseAgentPipeline = PipelineRegistry.get(pipeline_name)

        logger.info(
            "agent_initialized",
            agent_name=self.name,
            provider=self.provider,
            model=self.model,
            pipeline=pipeline_name,
        )

    @property
    def provider(self) -> str:
        return self.config.provider

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def system_message(self) -> str:
        """Dynamically format the system message using PromptFormatter."""
        return self.prompt_formatter.format_system_message()

    def stage_output_schema(self, stage_key: Optional[str]) -> Optional[Dict[str, Any]]:
        """Return the stage's declared output_schema, or None.

        The stage schema is the single source of truth for API-enforced
        structured output; there is no config-level fallback. A stage
        without a schema passes nothing and relies on the prompt.
        """
        if not stage_key:
            return None
        prompt_config = getattr(self.config, "prompt_config", None)
        stages = getattr(prompt_config, "stages", None)
        if not isinstance(stages, dict):
            return None
        stage_spec = stages.get(stage_key)
        schema = getattr(stage_spec, "output_schema", None)
        return schema or None

    async def generate(
        self,
        messages: List[Message],
        output_schema: Optional[Dict[str, Any]] = None,
    ) -> Message:
        """Pure LLM inference execution capability.

        output_schema is the current stage's declared schema; when
        present it is put on the LLMRequest so the provider handler
        enforces it at the API level.
        """
        copied_messages = [deepcopy(msg) for msg in messages]
        start_time = time.perf_counter()

        try:
            request = LLMRequest(
                provider=self.provider,
                model=self.model,
                messages=copied_messages,
                system_message=self.system_message,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                thinking_level=self.config.thinking_level,
                output_format="JSON" if output_schema else self.config.output_format,
                output_schema=output_schema
            )

            logger.debug(
                "llm_generate_started",
                agent_name=self.name,
                provider=self.provider,
                model=self.model,
                message_count=len(copied_messages),
            )

            response: LLMResponse = await self.client_manager.generate(request)
            latency_sec = time.perf_counter() - start_time
            output_string = self.postprocess_output(response.text)

            logger.info(
                "llm_generate_completed",
                agent_name=self.name,
                provider=self.provider,
                model=self.model,
                token_usage=response.token_usage,
                latency_sec=round(latency_sec, 4),
                output_format=self.config.output_format,
                status="success",
            )

            return Message(
                role='assistant',
                content=output_string,
                name=self.name,
                token_usage=response.token_usage
            )
        except Exception as e:
            latency_sec = time.perf_counter() - start_time
            logger.error(
                "llm_generate_failed",
                agent_name=self.name,
                provider=self.provider,
                model=self.model,
                error_type=type(e).__name__,
                error_msg=str(e),
                latency_sec=round(latency_sec, 4),
                exc_info=True,
            )
            raise e

    def generate_stream(self, message: Message, chat_history: List[Message]) -> Generator[Message, Any, Any]:
        """Supports streaming response generation."""
        messages = [deepcopy(msg) for msg in chat_history]
        messages.append(message)

        request = LLMRequest(
            provider=self.provider,
            model=self.model,
            messages=messages,
            system_message=self.system_message,
        )

        logger.info(
            "llm_stream_started",
            agent_name=self.name,
            provider=self.provider,
            model=self.model,
            history_length=len(chat_history),
        )

        response_stream = self.client_manager.generate_stream(request)
        for response in response_stream:
            yield Message(role='assistant', content=response.text, name=self.name)

    def register_tools(self, tools: Any) -> "BaseAgent":
        """Delegates tool registration directly to the underlying ToolExecutor."""
        if self.tool_executor:
            self.tool_executor.register_tools(tools)
            logger.info(
                "tools_registered",
                agent_name=self.name,
                active_tools=list(self.tool_executor.tool_registry.keys()),
            )
        return self

    def postprocess_output(self, output_string: str) -> str:
        """Post-processes raw LLM text based on configuration format."""
        if self.config.output_format == 'JSON':
            json_object = self.output_parser.parse_json(output_string)
            return json.dumps(json_object, ensure_ascii=False)

        return self.output_parser.strip_thinking_tags(output_string)

    async def execute(self, payload: Dict[str, Any]) -> Any:
        """
        Main execution entry point.
        Delegates control flow execution directly to the bound Pipeline strategy.
        """
        if not isinstance(payload, dict):
            raise TypeError(f"Payload must be a dictionary, got {type(payload)}")
        return await self.pipeline.execute(agent=self, payload=payload)

    def get_prompt_formatter(self) -> Any:
        """
        Safely retrieves the agent's formatter.
        Raises ValueError if formatter is missing or not configured.
        """
        if not self.prompt_formatter:
            raise ValueError(f"Agent '{self.name}' does not have a valid 'formatter' configured.")
        return self.prompt_formatter

    def format_stage_message(self, stage_name: str, **kwargs) -> Message:
        """
        Formats a stage user message directly via PromptFormatter.
        Raises ValueError if rendered message is empty or missing.
        """
        if not self.prompt_formatter:
            raise ValueError(f"Agent '{self.name}' does not have a valid PromptFormatter.")

        stage_message = self.prompt_formatter.format_stage_message(
            agent_name=self.name,
            stage_name=stage_name,
            **kwargs
        )

        if not stage_message or not stage_message.content:
            raise ValueError(
                f"Failed to render stage prompt for Agent '{self.name}', Stage '{stage_name}'. "
                f"Template is missing in PromptConfig or rendered to an empty string."
            )

        return stage_message
