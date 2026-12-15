import json
from typing import Any, Dict, List, Optional
from uuid import uuid4

from auraflux_core.canvases.graph.constants import (
    GRAPH_EDGE_TYPES, GRAPH_NODE_TYPES)
from auraflux_core.canvases.pipelines import CanvasPlanAndExecuteHandler
from auraflux_core.canvases.schemas import (ConceptualEdge, ConceptualGraph,
                                            ConceptualNode)
from auraflux_core.core.agents.base import BaseAgent
from auraflux_core.core.configs.logging_config import get_logger
from auraflux_core.core.schemas.messages import Message
from auraflux_core.core.schemas.pipelines import ValidationResult

logger = get_logger(__name__)


class GraphAgent(BaseAgent, CanvasPlanAndExecuteHandler):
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

    async def inspect_plan_output(
        self, payload: Dict[str, Any], plan_output: Dict[str, Any]
    ) -> ValidationResult:
        # The source node already exists on the canvas and must not be
        # re-output; inject it into the validation copy only, so edges
        # pointing at its id are not orphaned and the LLM has no reason
        # to duplicate it into nodes.
        source_node = payload.get("source_node") or {}
        source_id = source_node.get("id")
        nodes = list(plan_output.get("nodes", []))
        if source_id and all(n.get("id") != source_id for n in nodes if isinstance(n, dict)):
            nodes = [dict(source_node), *nodes]
            plan_output = {**plan_output, "nodes": nodes}
        return await super().inspect_plan_output(payload, plan_output)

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
        source_node = payload.get("source_node") or {}
        source_id = source_node.get("id")
        candidates: Dict[str, ConceptualNode] = {}
        remap: Dict[str, str] = {}
        for item in data.get("nodes", []):
            try:
                node = ConceptualNode(**item)
            except Exception:
                logger.warning("Discarding unqualified node: %r", item)
                continue
            if node.type not in GRAPH_NODE_TYPES:
                logger.warning("Discarding node with wrong type: %r", item)
                continue
            if source_id and node.id == source_id:
                logger.warning("Discarding re-output source node: %r", item)
                continue
            if source_id and source_node.get("label") and node.label == source_node.get("label") \
                    and node.content == source_node.get("content") \
                    and node.type.value == source_node.get("type"):
                # LLM duplicated the existing source node under a new id.
                logger.warning("Discarding duplicated source node: %r", item)
                remap[node.id] = source_id
                continue
            candidates[node.id] = node
        nodes: Dict[str, ConceptualNode] = {}
        for node in candidates.values():
            if node.anchor_id:
                anchor_id = remap.get(node.anchor_id, node.anchor_id)
                if anchor_id == node.id or (anchor_id != source_id and anchor_id not in candidates):
                    logger.warning("Discarding node with invalid anchor_id: %r", node)
                    continue
                node.anchor_id = anchor_id
            nodes[node.id] = node
        edges: List[ConceptualEdge] = []
        for item in data.get("edges", []):
            try:
                edge = ConceptualEdge(**item)
            except Exception:
                logger.warning("Discarding unqualified edge: %r", item)
                continue
            if edge.type not in GRAPH_EDGE_TYPES:
                logger.warning("Discarding edge with wrong type: %r", item)
                continue
            edge.source = remap.get(edge.source, edge.source)
            edge.target = remap.get(edge.target, edge.target)
            endpoints = set(nodes) | ({source_id} if source_id else set())
            if source_id and (edge.source not in endpoints or edge.target not in endpoints):
                logger.warning("Discarding orphaned edge: %r", item)
                continue
            edges.append(edge)
        graph = ConceptualGraph(nodes=nodes, edges=edges)
        logger.info(
            "graph_query_output_parsed",
            nodes_count=len(graph.nodes),
            edges_count=len(graph.edges),
        )
        return graph.model_dump()
