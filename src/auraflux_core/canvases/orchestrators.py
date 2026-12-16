from typing import Any, Dict, Optional, Tuple

from auraflux_core.core.orchestrators.base import BaseOrchestrator
from auraflux_core.core.orchestrators.router import BaseAgentRouter
from auraflux_core.core.schemas.orchestrators import OrchestratorConfig
from auraflux_core.canvases.constants import ACTION_SPECS
from auraflux_core.core.configs.logging_config import get_logger
from auraflux_core.core.orchestrators.state import OrchestratorState

logger = get_logger(__name__)


def _next_single(state, agents, last_result, required):
    actors = [step.actor_name for step in state.history]
    return None if required[0] in actors else required[0]


def _next_forward_graph(state, agents, last_result, required):
    actors = [step.actor_name for step in state.history]
    if required[0] not in actors:
        return required[0]
    if "GraphAgent" in actors:
        return None
    envelope = last_result if isinstance(last_result, dict) else {}
    proposals = envelope.get("proposals") or []
    if envelope.get("termination_reason") != "completed" or not proposals:
        return None
    state.payload = {
        "action_type": state.payload.get("action_type"),
        "source_node": state.payload.get("source_node"),
        "proposals": proposals,
    }
    return "GraphAgent"


HELPERS = {"single": _next_single, "forward_graph": _next_forward_graph}


class GraphRouter(BaseAgentRouter):
    """Business router: judge action_type via spec table + flow helpers."""

    @staticmethod
    def spec_for(action_type: Optional[str]):
        if action_type not in ACTION_SPECS:
            logger.error(
                "graph_router_unknown_action_type",
                action_type=action_type,
                known_actions=sorted(ACTION_SPECS),
            )
            raise ValueError(
                f"Unknown or missing action_type: {action_type!r}. "
                f"Known actions: {sorted(ACTION_SPECS)}"
            )
        return ACTION_SPECS[action_type]

    def get_next_agent(
        self, state: OrchestratorState, agents: Dict[str, Any], last_result: Any = None
    ) -> Optional[str]:
        payload = state.payload if isinstance(state.payload, dict) else {}
        action_type = payload.get("action_type")
        if action_type is None and isinstance(payload.get("input"), dict):
            # After a plan_and_execute agent, state.payload holds the
            # serialized PipelineStepContext; the routing payload is nested.
            action_type = payload["input"].get("action_type")
        required, helper = self.spec_for(action_type)
        return HELPERS[helper](state, agents, last_result, required)


class GraphOrchestrator(BaseOrchestrator):
    """
    Connects Forward Exploration to GraphAgent.

    TODO: agents are built by the caller and injected via config for now;
    revisit the agents/orchestrators association when more agents are added.
    """

    def __init__(self, config: OrchestratorConfig):
        super().__init__(config=config)

    async def execute(self, payload):
        required, _ = GraphRouter.spec_for(payload.get("action_type"))
        missing = [name for name in required if name not in self.agents]
        if missing:
            raise ValueError(f"Missing required agents: {', '.join(missing)}")
        if self.strategy is None:
            raise ValueError("Strategy is not defined in the configuration.")
        self.state.payload = payload
        state = await self.strategy.execute(
            payload=payload, tools=self.tools, agents=self.agents, state=self.state
        )
        last_result = state.metadata.get("last_result")
        actors = [step.actor_name for step in state.history]
        if isinstance(last_result, dict) and "termination_reason" in last_result:
            logger.info(
                "graph_orchestration_no_output",
                action_type=payload.get("action_type"),
                termination_reason=last_result.get("termination_reason"),
                proposal_count=len(last_result.get("proposals") or []),
                actors=actors,
            )
            return None
        logger.info(
            "graph_orchestration_completed",
            action_type=payload.get("action_type"),
            node_count=len(last_result.get("nodes") or []) if isinstance(last_result, dict) else None,
            edge_count=len(last_result.get("edges") or []) if isinstance(last_result, dict) else None,
            actors=actors,
        )
        return last_result
