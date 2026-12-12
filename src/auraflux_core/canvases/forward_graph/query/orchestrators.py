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

    async def execute(self, payload):
        forward_state = await self.strategy.execute(
            payload=payload,
            tools=self.tools,
            agents={"ForwardExplorationQueryAgent": self.agents["ForwardExplorationQueryAgent"]},
            state=self.state,
        )
        envelope = forward_state.metadata.get("last_result") or {}
        proposals = envelope.get("proposals") or []
        if envelope.get("termination_reason") != "completed" or not proposals:
            return None
        graph_payload = {
            "source_node": payload.get("source_node"),
            "proposals": proposals,
        }
        graph_state = await self.strategy.execute(
            payload=graph_payload,
            tools=self.tools,
            agents={"GraphQueryAgent": self.agents["GraphQueryAgent"]},
            state=self.state,
        )
        return graph_state.metadata.get("last_result")
