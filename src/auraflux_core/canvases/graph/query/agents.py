import json
from typing import Any, Dict, List, Optional
from uuid import uuid4

from auraflux_core.canvases.graph.query.constants import (
    GRAPH_QUERY_EDGE_TYPE, GRAPH_QUERY_PROPOSITION_NODE_TYPE,
    GRAPH_QUERY_QUESTION_NODE_TYPE)
from auraflux_core.canvases.pipelines import CanvasPlanAndExecuteHandler
from auraflux_core.canvases.schemas import (ConceptualEdge, ConceptualGraph,
                                            ConceptualNode)
from auraflux_core.core.agents.base import BaseAgent
from auraflux_core.core.configs.logging_config import get_logger
from auraflux_core.core.schemas.messages import Message
from auraflux_core.core.schemas.pipelines import ValidationResult

logger = get_logger(__name__)


class GraphQueryAgent(BaseAgent, CanvasPlanAndExecuteHandler):
    """Graph Architect & Validator: lands exploration proposals on the graph.

    Mapping is deterministic code (proposition -> CONCEPT, extension
    question -> QUERY, REF edges); graph relations are validated by
    OntologyValidatorTool via CanvasPlanAndExecuteHandler. Unqualified
    proposals are discarded per item.
    """

    def get_plan_context(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "source_node": payload.get("source_node", {}),
            "proposals": payload.get("proposals", []),
        }

    def get_plan_refinement_context(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        validation_result: ValidationResult,
    ) -> Optional[Dict[str, Any]]:
        if not getattr(validation_result, "reasons", []):
            return None
        return {
            "source_node": payload.get("source_node", {}),
            "plan_output": plan_output,
            "validation_warnings": validation_result.reasons,
        }

    async def execute_tool_workflow(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any]
    ) -> List[Message]:
        return []

    def should_bypass_synthesis(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        tool_results: List[Message],
    ) -> bool:
        # No synthesis stage: plan output is landed directly.
        return True

    def get_synthesis_context(
        self,
        payload: Dict[str, Any],
        plan_output: Dict[str, Any],
        tool_results: List[Message],
    ) -> Dict[str, Any]:
        return {}

    def parse_final_output(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any], raw_llm_output: str
    ) -> Dict[str, Any]:
        # LLM refined output provides full node/edge fields (short label,
        # content, rationale, evidence); code only filters per item.
        data = plan_output
        if raw_llm_output:
            try:
                parsed = json.loads(raw_llm_output)
                if isinstance(parsed, dict) and parsed.get("nodes"):
                    data = parsed
            except ValueError:
                logger.warning("Refined output is not valid JSON: %r", raw_llm_output)
        nodes: Dict[str, ConceptualNode] = {}
        for item in data.get("nodes", []):
            try:
                node = ConceptualNode(**item)
            except Exception:
                logger.warning("Discarding unqualified node: %r", item)
                continue
            if node.type not in (
                GRAPH_QUERY_PROPOSITION_NODE_TYPE,
                GRAPH_QUERY_QUESTION_NODE_TYPE,
            ):
                logger.warning("Discarding node with wrong type: %r", item)
                continue
            nodes[node.id] = node
        edges: List[ConceptualEdge] = []
        for item in data.get("edges", []):
            try:
                edge = ConceptualEdge(**item)
            except Exception:
                logger.warning("Discarding unqualified edge: %r", item)
                continue
            if edge.type != GRAPH_QUERY_EDGE_TYPE:
                logger.warning("Discarding edge with wrong type: %r", item)
                continue
            edges.append(edge)
        graph = ConceptualGraph(nodes=nodes, edges=edges)
        logger.info(
            "graph_query_output_parsed",
            nodes_count=len(graph.nodes),
            edges_count=len(graph.edges),
        )
        return graph.model_dump()
