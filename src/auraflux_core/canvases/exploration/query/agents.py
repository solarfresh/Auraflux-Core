from typing import Any, Dict, List, Optional

from auraflux_core.core.agents.base import BaseAgent
from auraflux_core.core.agents.pipelines.plan_and_execute import \
    PlanAndExecuteHandler
from auraflux_core.core.configs.logging_config import get_logger
from auraflux_core.core.schemas.messages import Message
from auraflux_core.core.schemas.pipelines import ValidationResult

logger = get_logger(__name__)


class ForwardExplorationQueryAgent(BaseAgent, PlanAndExecuteHandler):
    """
    ForwardExplorationQueryAgent breaks down a query into framing perspectives
    and sub-questions, utilizing the ForwardExplorationPlanAndExecuteHandler.
    """

    def get_plan_context(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "query": payload.get("query", ""),
            "context": payload.get("context", payload.get("neighbor_context", "")),
        }

    async def inspect_plan_output(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any]
    ) -> ValidationResult:
        if plan_output.get("audit_completed"):
            return ValidationResult(is_valid=True, reasons=[])

        items = plan_output.get("items", plan_output.get("sub_questions", plan_output.get("framing_items", [])))
        if len(items) == 0:
            return ValidationResult(is_valid=True, reasons=[])
        return ValidationResult(
            is_valid=False,
            reasons=["Please audit the generated framing items to determine which ones are paraphrases of the original query."],
            metadata={"items": items}
        )

    def get_plan_refinement_context(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        validation_result: ValidationResult,
    ) -> Optional[Dict[str, Any]]:
        return {
            "query": payload.get("query", ""),
            "plan_output": plan_output,
        }

    def merge_refined_plan(
        self,
        payload: Dict[str, Any],
        current_plan: Dict[str, Any],
        refined_plan: Dict[str, Any],
        validation_result: ValidationResult,
    ) -> Dict[str, Any]:
        # Filter out paraphrase items and mark audit_completed = True
        items = refined_plan.get("items", refined_plan.get("sub_questions", refined_plan.get("framing_items", [])))
        kept_items = [
            item for item in items
            if not item.get("is_paraphrase", False) and not item.get("paraphrase", False)
        ]
        return {
            "kept_framing_items": kept_items,
            "raw_items": items,
            "audit_completed": True,
        }

    async def execute_tool_workflow(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any]
    ) -> List[Message]:
        return []

    def should_bypass_synthesis(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        tool_results: List[Message]
    ) -> bool:
        # Unified routing rule (Auraflux-Core #71): each framing item is
        # audited independently; at least one qualified (non-paraphrase)
        # item proceeds to Stage 3, and rejected items do not veto it.
        # The run ends only when zero items were produced or all were
        # rejected, i.e. when no qualified item remains.
        qualified_items = plan_output.get("kept_framing_items", [])

        # At least one qualified item proceeds to Stage 3 (do not bypass).
        if len(qualified_items) >= 1:
            return False

        # Zero qualified items, or any unconsidered case: bypass Stage 3
        # and end the run.
        return True

    def get_synthesis_context(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        tool_results: List[Message]
    ) -> Dict[str, Any]:
        return {
            "query": payload.get("query", ""),
            "kept_framing_items": plan_output.get("kept_framing_items", []),
            "context": payload.get("context", payload.get("neighbor_context", "")),
        }

    def parse_final_output(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any], raw_llm_output: str
    ) -> Any:
        if not raw_llm_output:
            return plan_output.get("kept_framing_items", [])
        return raw_llm_output
