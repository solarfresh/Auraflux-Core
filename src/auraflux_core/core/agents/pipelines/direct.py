import json
from typing import TYPE_CHECKING, Any, Dict, List

from auraflux_core.core.agents.pipelines.base import (AgentHandler,
                                                      BaseAgentPipeline,
                                                      PipelineRegistry)
from auraflux_core.core.schemas.messages import Message

if TYPE_CHECKING:
    from auraflux_core.core.agents.base import BaseAgent


class DirectHandler(AgentHandler):
    """
    Handler interface for DirectPipeline.

    Agents customize the single direct turn through these hooks; both
    defaults preserve the plain payload-JSON behavior, so existing
    direct agents are unaffected until they opt in.
    """

    # Stage whose output_schema is enforced for the direct turn.
    # None means no stage schema is passed (prompt-only format).
    DIRECT_STAGE_KEY = None

    def build_direct_messages(
        self, agent: "BaseAgent", payload: Dict[str, Any]
    ) -> List[Message]:
        if "messages" in payload and isinstance(payload["messages"], list):
            return payload["messages"]
        if "prompt" in payload:
            return [Message(role="user", content=str(payload["prompt"]), name=agent.name)]
        content = json.dumps(payload, ensure_ascii=False)
        return [Message(role="user", content=content, name=agent.name)]

    def parse_direct_result(self, agent: "BaseAgent", content: str) -> Any:
        return content


@PipelineRegistry.register("direct")
class DirectPipeline(BaseAgentPipeline):
    """
    Default fallback pipeline for direct single-turn LLM generation.
    Completely decoupled and universal with zero handler requirements.
    """

    def get_execute_pipeline(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Declares a single direct execution step for Strategy dispatching.
        """
        return [
            {"method_name": "_execute_pipeline", "kwargs": {"payload": payload}}
        ]

    async def _execute_pipeline(self, agent: "BaseAgent", payload: Dict[str, Any], **kwargs) -> Any:
        handler = agent if isinstance(agent, DirectHandler) else DirectHandler()
        messages = handler.build_direct_messages(agent, payload)
        response = await agent.generate(
            messages,
            output_schema=agent.stage_output_schema(handler.DIRECT_STAGE_KEY),
        )
        return handler.parse_direct_result(agent, response.content)
