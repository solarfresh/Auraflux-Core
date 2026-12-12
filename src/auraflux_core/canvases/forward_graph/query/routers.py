from typing import Any, Dict, Optional, Tuple

from auraflux_core.core.orchestrators.router import BaseAgentRouter
from auraflux_core.core.orchestrators.state import OrchestratorState

# action_type -> (required agents in order, flow helper name)
ACTION_SPECS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "DecompositionAgent": (("DecompositionAgent",), "single"),
    "ConceptFramingAgent": (("ConceptFramingAgent",), "single"),
    "ConceptInquiryAgent": (("ConceptInquiryAgent",), "single"),
    "HypothesisAnalysisAgent": (("HypothesisAnalysisAgent",), "single"),
    "BoundaryAgent": (("BoundaryAgent",), "single"),
    "LogicCritiqueAgent": (("LogicCritiqueAgent",), "single"),
    "SignalProbe": (("SignalProbingQueryAgent",), "single"),
    "QueryExplore": (
        ("ForwardExplorationQueryAgent", "GraphQueryAgent"),
        "forward_graph",
    ),
}

DEFAULT_ACTION = "QueryExplore"


def _next_single(state, agents, last_result, required):
    actors = [step.actor_name for step in state.history]
    return None if required[0] in actors else required[0]


def _next_forward_graph(state, agents, last_result, required):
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
