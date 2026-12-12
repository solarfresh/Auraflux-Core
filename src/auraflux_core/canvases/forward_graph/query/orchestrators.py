from auraflux_core.core.orchestrators.base import BaseOrchestrator
from auraflux_core.core.schemas.orchestrators import OrchestratorConfig


class ForwardGraphQueryOrchestrator(BaseOrchestrator):
    """
    Connects Forward Exploration to GraphQueryAgent.

    TODO: agents are built by the caller and injected via config for now;
    revisit the agents/orchestrators association when more agents are added.
    """

    def __init__(self, config: OrchestratorConfig):
        super().__init__(config=config)
        missing = [
            name
            for name in ("ForwardExplorationQueryAgent", "GraphQueryAgent")
            if name not in self.agents
        ]
        if missing:
            raise ValueError(f"Missing required agents: {', '.join(missing)}")
