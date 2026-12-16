import json
from typing import Any, Dict, List, Optional

from auraflux_core.core.agents.base import BaseAgent
from auraflux_core.core.agents.pipelines.plan_and_execute import \
    PlanAndExecuteHandler
from auraflux_core.core.configs.logging_config import get_logger
from auraflux_core.core.schemas.messages import Message
from auraflux_core.core.schemas.pipelines import ValidationResult

logger = get_logger(__name__)


class QueryExploreAgent(BaseAgent, PlanAndExecuteHandler):
    """
    QueryExploreAgent breaks down a query into framing perspectives
    and sub-questions, utilizing the ForwardExplorationPlanAndExecuteHandler.
    """

    @staticmethod
    def _target(payload: Dict[str, Any]) -> str:
        source_node = payload.get("source_node") or {}
        return (
            payload.get("target")
            or source_node.get("content")
            or source_node.get("label")
            or ""
        )

    @staticmethod
    def _context(payload: Dict[str, Any]) -> Any:
        return (
            payload.get("context")
            or payload.get("nearby_context")
            or ""
        )

    def get_plan_context(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        target = self._target(payload)
        return {
            "target": target,
            "context": self._context(payload),
        }

    @staticmethod
    def _framing_items(plan_output: Dict[str, Any]) -> List[Dict[str, Any]]:
        return plan_output.get(
            "items",
            plan_output.get("sub_questions", plan_output.get("framing_items", [])),
        )

    @staticmethod
    def _audit_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Blind audit input: code-assigned item_id plus sub_question only.
        # Perspectives and neighborhood context are not passed (D10).
        return [
            {"item_id": f"item-{index + 1}", "sub_question": item.get("sub_question", "")}
            for index, item in enumerate(items)
        ]

    async def inspect_plan_output(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any]
    ) -> ValidationResult:
        items = self._framing_items(plan_output)
        if len(items) == 0:
            return ValidationResult(is_valid=True, reasons=[])
        audit_attempts = plan_output.get("audit_attempts", 0)
        audit_retries = getattr(self.config, "audit_validation_retries", 1)
        if plan_output.get("audit_error") and audit_attempts > audit_retries:
            # Retry budget exhausted; end as audit_failed.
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
        target = self._target(payload)
        return {
            "target": target,
            "items": self._audit_items(self._framing_items(plan_output)),
            "audit_feedback": plan_output.get("audit_error", ""),
        }

    def merge_refined_plan(
        self,
        payload: Dict[str, Any],
        current_plan: Dict[str, Any],
        refined_plan: Dict[str, Any],
        validation_result: ValidationResult,
    ) -> Dict[str, Any]:
        # Audit returns verdicts only; kept items come from the original
        # plan by item_id, so the audit cannot rewrite/add/remove items.
        items = self._framing_items(current_plan)
        # Tolerate a bare verdicts list; other shapes fall into the
        # invalid-verdict retry path below instead of crashing.
        if isinstance(refined_plan, list):
            verdicts = refined_plan
        elif isinstance(refined_plan, dict):
            verdicts = refined_plan.get("verdicts", [])
        else:
            verdicts = None
        verdict_by_id = {
            v.get("item_id"): v.get("verdict")
            for v in (verdicts if isinstance(verdicts, list) else [])
            if isinstance(v, dict)
        }
        expected_ids = {f"item-{i + 1}" for i in range(len(items))}
        if (
            not isinstance(verdicts, list)
            or len(verdicts) != len(items)
            or set(verdict_by_id) != expected_ids
            or not set(verdict_by_id.values()) <= {"qualified", "rejected"}
        ):
            logger.warning("Audit verdicts invalid, will retry if budget remains: %r", verdicts)
            return {
                "items": items,
                "kept_framing_items": [],
                "raw_items": items,
                "audit_attempts": current_plan.get("audit_attempts", 0) + 1,
                "audit_error": (
                    "Previous audit output was invalid: return exactly one verdict per item, "
                    "using the given item_id values, with verdict 'qualified' or 'rejected' only. "
                    "Do not add, remove, duplicate, or rewrite items."
                ),
            }
        kept_items = [
            item for i, item in enumerate(items)
            if verdict_by_id[f"item-{i + 1}"] == "qualified"
        ]
        return {
            "kept_framing_items": kept_items,
            "raw_items": items,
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
        target = self._target(payload)
        return {
            "target": target,
            "kept_framing_items": plan_output.get("kept_framing_items", []),
            "context": self._context(payload),
        }

    def parse_final_output(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any], raw_llm_output: str
    ) -> Dict[str, Any]:
        # Unified envelope (D09): proposals only, with termination reason.
        if raw_llm_output:
            try:
                proposals = json.loads(raw_llm_output).get("proposals", [])
            except (ValueError, AttributeError):
                logger.warning("Stage 3 output is not valid JSON: %r", raw_llm_output)
                proposals = []
            if not isinstance(proposals, list):
                proposals = []
            reason = "completed" if proposals else "no_proposals"
            return {"proposals": proposals, "termination_reason": reason}
        if plan_output.get("audit_error"):
            return {"proposals": [], "termination_reason": "audit_failed"}
        if not plan_output.get("raw_items", self._framing_items(plan_output)):
            return {"proposals": [], "termination_reason": "no_framing_items"}
        return {"proposals": [], "termination_reason": "all_rejected"}
