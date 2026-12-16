import json
from typing import Any, Dict, List

from auraflux_core.core.agents.base import BaseAgent
from auraflux_core.core.agents.pipelines.direct import DirectHandler
from auraflux_core.core.configs.logging_config import get_logger
from auraflux_core.core.schemas.messages import Message

logger = get_logger(__name__)


class QueryProbeAgent(BaseAgent, DirectHandler):
    """Signal Probing: backward from a query to observable signals (direct)."""

    def build_direct_messages(
        self, agent: BaseAgent, payload: Dict[str, Any]
    ) -> List[Message]:
        source_node = payload.get("source_node") or {}
        target = (
            payload.get("target")
            or payload.get("query")
            or source_node.get("content")
            or source_node.get("label")
            or ""
        )
        context = (
            payload.get("context")
            or payload.get("neighbor_context")
            or payload.get("nearby_context")
            or ""
        )
        return [
            self.render_stage_message(
                agent, "probe", {"target": target, "context": context}
            )
        ]

    def parse_direct_result(self, agent: BaseAgent, content: str) -> Dict[str, Any]:
        empty_reason = "no_probe" if agent.name == "ConceptProbeAgent" else "no_signal"
        try:
            envelope = json.loads(content)
        except (TypeError, ValueError):
            logger.warning("signal_probing_unparseable_output")
            return {"result": None, "proposals": [], "termination_reason": empty_reason}
        probe = envelope.get("result") if isinstance(envelope, dict) else None
        if not probe or not probe.get("steps"):
            return {"result": None, "proposals": [], "termination_reason": empty_reason}
        proposals = [
            {
                "type": "hypothesis",
                "proposition": step.get("action", ""),
                "extension_question": step.get("observable_signal_and_criterion", ""),
            }
            for step in probe["steps"]
        ]
        return {"result": probe, "proposals": proposals, "termination_reason": "completed"}
