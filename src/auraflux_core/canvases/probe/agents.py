import json
from typing import Any, Dict

from auraflux_core.core.agents.base import BaseAgent
from auraflux_core.core.configs.logging_config import get_logger

logger = get_logger(__name__)


class SignalProbingQueryAgent(BaseAgent):
    """Signal Probing: backward from a query to observable signals (direct)."""

    async def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        message = self.format_stage_message(
            "probe",
            target=payload.get("target", payload.get("query", "")),
            context=payload.get("context", payload.get("neighbor_context", "")),
        )
        response = await self.generate([message])
        try:
            envelope = json.loads(response.content)
        except (TypeError, ValueError):
            logger.warning("signal_probing_unparseable_output")
            return {"result": None, "proposals": [], "termination_reason": "no_signal"}
        probe = envelope.get("result")
        if not probe or not probe.get("steps"):
            return {"result": None, "proposals": [], "termination_reason": "no_signal"}
        proposals = [
            {
                "type": "hypothesis",
                "proposition": step.get("action", ""),
                "extension_question": step.get("observable_signal_and_criterion", ""),
            }
            for step in probe["steps"]
        ]
        return {"result": probe, "proposals": proposals, "termination_reason": "completed"}
