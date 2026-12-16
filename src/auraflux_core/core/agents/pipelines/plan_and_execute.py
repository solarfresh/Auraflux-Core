import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

import structlog
from pydantic import BaseModel, Field

from auraflux_core.core.agents.pipelines.base import (AgentHandler,
                                                      BaseAgentPipeline,
                                                      PipelineRegistry)
from auraflux_core.core.configs.logging_config import get_logger
from auraflux_core.core.schemas.messages import Message
from auraflux_core.core.schemas.pipelines import ValidationResult

if TYPE_CHECKING:
    from auraflux_core.core.agents.base import BaseAgent

logger = get_logger(__name__)


class PlanAndExecuteHandler(AgentHandler):
    """
    Handler interface for PlanAndExecutePipeline.
    Decouples stage-specific contracts and validation logic from BaseAgent.
    """

    PLAN_STAGE_KEY: str = "plan"
    PLAN_REFINE_STAGE_KEY: str = "plan_refinement"
    SYNTHESIS_STAGE_KEY: str = "synthesis"

    def get_plan_context(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Hook for extracting variables needed by the planning stage template."""
        return payload

    def build_plan_messages(
        self,
        payload: Dict[str, Any],
        agent: "BaseAgent"
    ) -> List[Message]:
        """
        Stage 1: Constructs initial messages for intent planning or extraction.
        """
        context = self.get_plan_context(payload)
        stage_message = self.render_stage_message(agent, self.PLAN_STAGE_KEY, context)

        return [stage_message]

    async def inspect_plan_output(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any]
    ) -> Any:
        """
        Stage 1.5 Inspection Hook.
        Executes deterministic rules (e.g., Rule Checker Tool) to inspect the plan_output.
        Must return an object with an `is_valid` boolean attribute and a `reasons` list.

        Default: always valid. Handlers that don't need inspection incur only one
        cheap await per pipeline run, no LLM call.
        """
        class DefaultValidationResult:
            is_valid = True
            reasons = []
        return DefaultValidationResult()

    def get_plan_refinement_context(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        validation_result: ValidationResult,
    ) -> Optional[Dict[str, Any]]:
        """Hook for extracting variables for plan refinement template. Return None to skip."""
        return None

    def build_plan_refinement_messages(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        validation_result: ValidationResult,
        agent: "BaseAgent",
    ) -> Optional[List[Message]]:
        """
        Stage 1.5 Reflection Prompt Hook.
        Constructs refinement messages based on validation failure reasons.

        Returning None signals that this handler has no repair capability for the
        current failure (or chooses not to repair it). The pipeline records the
        validation reasons on the plan output and stops the loop immediately for
        this attempt, instead of spinning through remaining retries.
        """
        context = self.get_plan_refinement_context(payload, plan_output, validation_result)
        if context is None:
            return None

        try:
            refine_message = self.render_stage_message(
                agent, self.PLAN_REFINE_STAGE_KEY, context
            )
            return [refine_message]
        except ValueError as err:
            agent_name = getattr(agent, "name", agent.__class__.__name__)
            logger.warning(
                "plan_refinement_skipped",
                agent_name=agent_name,
                stage_name=self.PLAN_REFINE_STAGE_KEY,
                error=str(err),
                exc_info=True,
            )

            return None

    def merge_refined_plan(
        self,
        payload: Dict[str, Any],
        current_plan: Dict[str, Any],
        refined_plan: Dict[str, Any],
        validation_result: ValidationResult,
    ) -> Dict[str, Any]:
        """
        Stage 1.5 Plan Merger Hook.
        Merges the refined plan into the current plan.

        Default implementation returns `refined_plan`, optionally retaining metadata/warnings.
        Override this method if customized field-level merging logic is needed.
        """
        return refined_plan

    @abstractmethod
    async def execute_tool_workflow(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any]
    ) -> List[Message]:
        """
        Stage 2: Executes deterministic code-controlled tool workflows (e.g., RAG, Calculators).
        """
        pass

    def should_bypass_synthesis(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        tool_results: List[Message]
    ) -> bool:
        """
        Hook for determining if the synthesis stage should be bypassed.
        Default: False (synthesis is executed).
        """
        return False

    def get_synthesis_context(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        tool_results: List[Message]
    ) -> Dict[str, Any]:
        """
        Hook for extracting and structuring template context variables
        required by the synthesis stage prompt template.

        Args:
            payload: The initial input payload passed to the pipeline.
            plan_output: The parsed output generated from the planning stage.
            tool_results: Execution results collected from Stage 2 tool workflows.

        Returns:
            Dict[str, Any]: Key-value mapping consumed by PromptFormatter.
        """
        # Default context structure provided to the prompt template renderer
        return {
            "payload": payload,
            "plan_output": plan_output,
            "tool_results": tool_results,
        }

    def build_synthesis_messages(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        tool_results: List[Message],
        agent: "BaseAgent",
    ) -> List[Message]:
        """
        Stage 3: Constructs final synthesis and report generation messages.
        """
        context = self.get_synthesis_context(payload, plan_output, tool_results)
        stage_message = self.render_stage_message(agent, self.SYNTHESIS_STAGE_KEY, context)
        return [stage_message]

    async def validate_synthesis_output(
        self, payload: Dict[str, Any], synth_output: str, tool_results: List[Message]
    ) -> Optional[Any]:
        """
        Stage 3.5 Post-Synthesis Boundary Verification Hook.
        Validates synthesized responses against domain constraints.

        Returning None signals the pipeline to bypass Stage 3.5 validation.
        """
        return None

    @abstractmethod
    def parse_final_output(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any], raw_llm_output: str
    ) -> Any:
        """
        Parses and formats the final pipeline result for the client.
        """
        pass



class PipelineStepContext(BaseModel):
    """Typed carrier for stage-to-stage parameters.

    One object name for every step; each stage reads the fields it
    needs and fills the field it owns. Serializes into checkpoint
    payload via to_payload/from_payload.
    """
    input: Dict[str, Any] = Field(default_factory=dict)
    initial_plan: Optional[Dict[str, Any]] = None
    refined_plan: Optional[Dict[str, Any]] = None
    tool_results: List[Message] = Field(default_factory=list)
    synthesis_output: str = ""

    def to_payload(self) -> Dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "PipelineStepContext":
        if "input" in payload or "initial_plan" in payload:
            return cls.model_validate(payload)
        return cls(input=payload)

@PipelineRegistry.register("plan_and_execute")
class PlanAndExecutePipeline(BaseAgentPipeline):
    """
    Deterministic Plan-and-Execute Pipeline structured into purpose-driven stage functions.
    Supports dynamic hook detection for automatic stage bypassing.
    """

    def get_execute_pipeline(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Declares the sequence of fine-grained execution steps and their arguments
        for Strategy dispatch, keeping handlers and pipelines completely agnostic of OrchestratorState.

        The method_name values are methods on this pipeline (signature
        includes the agent), not on the agent itself; dispatch must
        resolve them against agent.pipeline. See #76 T02a.
        """
        context = PipelineStepContext.from_payload(payload)
        return [
            {"method_name": name, "kwargs": {"context": context}}
            for name in ("_step_planning", "_step_validation", "_step_tool_workflow",
                         "_step_synthesis", "_step_verify", "_step_format")
        ]

    async def _execute_pipeline(self, agent: "BaseAgent", payload: Dict[str, Any]) -> Any:
        if not isinstance(agent, PlanAndExecuteHandler):
            logger.error(
                "invalid_agent_interface",
                expected_interface="PlanAndExecuteHandler",
                actual_agent_class=agent.__class__.__name__,
            )
            raise TypeError(f"Agent '{agent.name}' must implement PlanAndExecuteHandler interface.")

        # Stage 1: Initial Planning & Extraction
        structlog.contextvars.bind_contextvars(stage_name="planning")
        plan_output = await self._execute_planning_stage(agent, payload)

        # Stage 1.5: Pre-Execution Validation & Reflection Loop
        structlog.contextvars.bind_contextvars(stage_name="pre_execution_validation")
        refined_plan_output = await self._execute_pre_execution_validation_loop(agent, payload, plan_output)

        # Stage 2: Code-Controlled Tool Execution Workflow
        structlog.contextvars.bind_contextvars(stage_name="tool_workflow")
        tool_results = await self._execute_tool_workflow_stage(agent, payload, refined_plan_output)

        # Stage 3: Response Synthesis
        structlog.contextvars.bind_contextvars(stage_name="synthesis")
        raw_synthesis_output = await self._execute_synthesis_stage(
            agent, payload, refined_plan_output, tool_results
        )

        # Stage 3.5: Post-Synthesis Verification
        structlog.contextvars.bind_contextvars(stage_name="post_synthesis_verification")
        verified_synthesis_output = raw_synthesis_output
        if raw_synthesis_output and hasattr(self, "_verify_post_synthesis_boundary"):
            verified_synthesis_output = await self._verify_post_synthesis_boundary(
                agent, payload, raw_synthesis_output, tool_results
            )

        # Output Formatting
        structlog.contextvars.bind_contextvars(stage_name="formatting")
        return agent.parse_final_output(payload, refined_plan_output, verified_synthesis_output)


    async def _step_planning(self, agent: "BaseAgent", context: PipelineStepContext) -> PipelineStepContext:
        context.initial_plan = await self._execute_planning_stage(agent, context.input)
        return context

    async def _step_validation(self, agent: "BaseAgent", context: PipelineStepContext) -> PipelineStepContext:
        context.refined_plan = await self._execute_pre_execution_validation_loop(
            agent, context.input, context.initial_plan or {})
        return context

    async def _step_tool_workflow(self, agent: "BaseAgent", context: PipelineStepContext) -> PipelineStepContext:
        context.tool_results = await self._execute_tool_workflow_stage(
            agent, context.input, context.refined_plan or {})
        return context

    async def _step_synthesis(self, agent: "BaseAgent", context: PipelineStepContext) -> PipelineStepContext:
        context.synthesis_output = await self._execute_synthesis_stage(
            agent, context.input, context.refined_plan or {}, context.tool_results)
        return context

    async def _step_verify(self, agent: "BaseAgent", context: PipelineStepContext) -> PipelineStepContext:
        if context.synthesis_output:
            context.synthesis_output = await self._verify_post_synthesis_boundary(
                agent, context.input, context.synthesis_output, context.tool_results)
        return context

    async def _step_format(self, agent: "BaseAgent", context: PipelineStepContext) -> Any:
        # Declared-steps path must end with the agent's envelope, same as
        # _execute_pipeline; returning the context leaks the internal
        # carrier to the router, which expects the envelope dict.
        return agent.parse_final_output(
            context.input, context.refined_plan or {}, context.synthesis_output)

    async def _execute_planning_stage(
        self, agent: "BaseAgent", payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generates and parses the initial plan or extracted structured output.
        """
        start_time = time.perf_counter()
        logger.info("stage_started")

        handler = cast(PlanAndExecuteHandler, agent)
        plan_messages = handler.build_plan_messages(payload, agent)
        plan_response = await agent.generate(
            plan_messages,
            output_schema=agent.stage_output_schema(handler.PLAN_STAGE_KEY),
        )
        parsed_plan = agent.output_parser.parse_json(plan_response.content)

        latency_sec = time.perf_counter() - start_time
        logger.info("stage_completed", latency_sec=round(latency_sec, 4))
        return parsed_plan

    async def _execute_pre_execution_validation_loop(
        self, agent: "BaseAgent", payload: Dict[str, Any], initial_plan: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Executes an iterative inspection and reflection loop on the plan output.
        """
        start_time = time.perf_counter()
        logger.info("stage_started")

        handler = cast(PlanAndExecuteHandler, agent)
        current_plan = initial_plan
        max_retries = agent.config.max_refine_retries or payload.get('max_refine_retries', 0)
        for attempt in range(max_retries + 1):
            validation_result = await handler.inspect_plan_output(payload, current_plan)
            is_valid = getattr(validation_result, "is_valid", True)

            # Stop Criteria 1: Passed deterministic validation
            if is_valid:
                logger.info(
                    "inspection_passed",
                    attempt=attempt,
                )
                break

            reasons = getattr(validation_result, "reasons", [])
            logger.warning(
                "inspection_failed",
                attempt=attempt,
                reasons=reasons,
            )

            refinement_messages = handler.build_plan_refinement_messages(
                payload, current_plan, validation_result, agent
            )

            # Stop Criteria 2: Handler has no repair path
            if refinement_messages is None:
                logger.info(
                    "refinement_halted",
                    reason="no_repair_messages_provided",
                    attempt=attempt,
                )
                current_plan["validation_warnings"] = reasons
                break

            # Stop Criteria 3: Maximum retries reached
            if attempt >= max_retries:
                logger.warning(
                    "refinement_halted",
                    reason="max_retries_exceeded",
                    max_retries=max_retries,
                )
                current_plan["validation_warnings"] = reasons
                break

            # Generate Pass 2 reflection messages and execute repair
            logger.info("refinement_attempt_started", attempt=attempt + 1)
            refinement_response = await agent.generate(
                refinement_messages,
                output_schema=agent.stage_output_schema(handler.PLAN_REFINE_STAGE_KEY),
            )
            refined_plan = agent.output_parser.parse_json(refinement_response.content)
            current_plan = handler.merge_refined_plan(payload, current_plan, refined_plan, validation_result)

        latency_sec = time.perf_counter() - start_time
        logger.info("stage_completed", latency_sec=round(latency_sec, 4))
        return current_plan

    async def _execute_tool_workflow_stage(
        self, agent: "BaseAgent", payload: Dict[str, Any], plan_output: Dict[str, Any]
    ) -> List[Message]:
        """
        Executes code-controlled tools (e.g., database queries, calculators) deterministically.
        """
        start_time = time.perf_counter()
        logger.info("stage_started")

        handler = cast(PlanAndExecuteHandler, agent)
        results = await handler.execute_tool_workflow(payload, plan_output)

        latency_sec = time.perf_counter() - start_time
        logger.info(
            "stage_completed",
            latency_sec=round(latency_sec, 4),
            tool_results_count=len(results),
        )
        return results

    async def _execute_synthesis_stage(
        self,
        agent: "BaseAgent",
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        tool_results: List[Message],
    ) -> str:
        """
        Synthesizes tool execution results and plan output into a raw LLM response.
        """
        handler = cast(PlanAndExecuteHandler, agent)

        prompt_config = agent.prompt_formatter.prompt_config
        stages = None
        if prompt_config is not None:
            stages = prompt_config.stages

        if stages is None or handler.SYNTHESIS_STAGE_KEY not in stages:
            return ""

        if handler.should_bypass_synthesis(payload, plan_output, tool_results):
            logger.info("synthesis_stage_bypassed")
            return ""

        start_time = time.perf_counter()
        logger.info("stage_started")

        synth_messages = handler.build_synthesis_messages(payload, plan_output, tool_results, agent)
        synth_response = await agent.generate(
            synth_messages,
            output_schema=agent.stage_output_schema(handler.SYNTHESIS_STAGE_KEY),
        )

        latency_sec = time.perf_counter() - start_time
        logger.info("stage_completed", latency_sec=round(latency_sec, 4))
        return synth_response.content

    async def _verify_post_synthesis_boundary(
        self,
        agent: "BaseAgent",
        payload: Dict[str, Any],
        raw_synthesis_output: str,
        tool_results: List[Message],
    ) -> str:
        """
        Runs post-synthesis verification checks against mathematical or policy constraints.
        Bypasses automatically if validate_synthesis_output is not implemented.
        """
        start_time = time.perf_counter()
        logger.info("stage_started")

        handler = cast(PlanAndExecuteHandler, agent)
        validated_synth = await handler.validate_synthesis_output(
            payload, raw_synthesis_output, tool_results
        )

        bypassed = validated_synth is None
        latency_sec = time.perf_counter() - start_time
        logger.info(
            "stage_completed",
            latency_sec=round(latency_sec, 4),
            bypassed=bypassed,
        )
        return raw_synthesis_output if bypassed else validated_synth
