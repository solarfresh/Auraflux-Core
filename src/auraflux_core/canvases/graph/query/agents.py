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

    @staticmethod
    def _land_proposals(
        source_id: str, proposals: List[Dict[str, Any]]
    ) -> ConceptualGraph:
        nodes: Dict[str, ConceptualNode] = {}
        edges: List[ConceptualEdge] = []
        for proposal in proposals:
            proposition = str(proposal.get("proposition", "")).strip()
            question = str(proposal.get("extension_question", "")).strip()
            # Per-item filtering: unqualified proposals are discarded.
            if not proposition or not question:
                logger.warning("Discarding unqualified proposal: %r", proposal)
                continue
            concept = ConceptualNode(
                id=str(uuid4()),
                label=proposition,
                type=GRAPH_QUERY_PROPOSITION_NODE_TYPE,
                content=proposition,
                anchor_id=source_id,
            )
            query = ConceptualNode(
                id=str(uuid4()),
                label=question,
                type=GRAPH_QUERY_QUESTION_NODE_TYPE,
                content=question,
                anchor_id=concept.id,
            )
            nodes[concept.id] = concept
            nodes[query.id] = query
            edges.append(ConceptualEdge(
                source=source_id, target=concept.id,
                type=GRAPH_QUERY_EDGE_TYPE,
            ))
            edges.append(ConceptualEdge(
                source=concept.id, target=query.id,
                type=GRAPH_QUERY_EDGE_TYPE,
            ))
        return ConceptualGraph(nodes=nodes, edges=edges)

    def parse_final_output(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any], raw_llm_output: str
    ) -> Dict[str, Any]:
        source_node = payload.get("source_node", {})
        source_id = (
            source_node.get("id", "unknown")
            if isinstance(source_node, dict)
            else getattr(source_node, "id", "unknown")
        )
        proposals = payload.get("proposals", [])
        if not isinstance(proposals, list):
            proposals = []
        graph = self._land_proposals(source_id, proposals)
        logger.info(
            "graph_query_output_parsed",
            source_node_id=source_id,
            nodes_count=len(graph.nodes),
            edges_count=len(graph.edges),
        )
        return graph.model_dump()
