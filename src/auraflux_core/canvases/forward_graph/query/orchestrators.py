from auraflux_core.canvases.forward_graph.query.routers import \
    ForwardGraphQueryRouter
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

    async def execute(self, payload):
        required, _ = ForwardGraphQueryRouter.spec_for(payload.get("action_type"))
        missing = [name for name in required if name not in self.agents]
        if missing:
            raise ValueError(f"Missing required agents: {', '.join(missing)}")
        self.state.payload = payload
        state = await self.strategy.execute(
            payload=payload, tools=self.tools, agents=self.agents, state=self.state
        )
        last_result = state.metadata.get("last_result")
        if isinstance(last_result, dict) and "termination_reason" in last_result:
            return None
        return last_result
