from typing import Any, Dict, Optional, Tuple

from auraflux_core.core.orchestrators.router import BaseAgentRouter
from auraflux_core.core.orchestrators.state import OrchestratorState


class ForwardGraphQueryRouter(BaseAgentRouter):
    """Forward Exploration first; on completed, hand proposals to Graph."""

    required_agents: Tuple[str, ...] = (
        "ForwardExplorationQueryAgent",
        "GraphQueryAgent",
    )

    def get_next_agent(
        self, state: OrchestratorState, agents: Dict[str, Any], last_result: Any = None
    ) -> Optional[str]:
        actors = [step.actor_name for step in state.history]
        if "ForwardExplorationQueryAgent" not in actors:
            return "ForwardExplorationQueryAgent"
        if "GraphQueryAgent" in actors:
            return None
        envelope = last_result if isinstance(last_result, dict) else {}
        proposals = envelope.get("proposals") or []
        if envelope.get("termination_reason") != "completed" or not proposals:
            return None
        state.payload = {
            "source_node": state.payload.get("source_node"),
            "proposals": proposals,
        }
        return "GraphQueryAgent"
