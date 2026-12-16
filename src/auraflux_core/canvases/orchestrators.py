from typing import Any, Dict, Optional, Tuple

from auraflux_core.core.orchestrators.base import BaseOrchestrator
from auraflux_core.core.orchestrators.router import BaseAgentRouter
from auraflux_core.core.schemas.orchestrators import OrchestratorConfig
from auraflux_core.core.orchestrators.state import OrchestratorState

# action_type -> (required agents in order, flow helper name)
ACTION_SPECS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "DecompositionAgent": (("DecompositionAgent",), "single"),
    "HypothesisAnalysisAgent": (("HypothesisAnalysisAgent",), "single"),
    "BoundaryAgent": (("BoundaryAgent",), "single"),
    "LogicCritiqueAgent": (("LogicCritiqueAgent",), "single"),
    "QueryProbe": (("QueryProbeAgent", "GraphAgent"), "forward_graph"),
    "ConceptProbe": (("ConceptProbeAgent", "GraphAgent"), "forward_graph"),
    "ConceptExplore": (("ConceptExploreAgent", "GraphAgent"), "forward_graph"),
    "QueryExplore": (
        ("QueryExploreAgent", "GraphAgent"),
        "forward_graph",
    ),
}

DEFAULT_ACTION = "QueryExplore"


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

    required_agents: Tuple[str, ...] = ACTION_SPECS[DEFAULT_ACTION][0]

    @staticmethod
    def spec_for(action_type: Optional[str]):
        action = action_type or DEFAULT_ACTION
        if action not in ACTION_SPECS:
            raise ValueError(f"Unknown action_type: {action}")
        return ACTION_SPECS[action]

    def get_next_agent(
        self, state: OrchestratorState, agents: Dict[str, Any], last_result: Any = None
    ) -> Optional[str]:
        required, helper = self.spec_for(state.payload.get("action_type"))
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
        if isinstance(last_result, dict) and "termination_reason" in last_result:
            return None
        return last_result
