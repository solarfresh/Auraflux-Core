from dataclasses import dataclass, field
from typing import Callable, Dict, Type, Union

from auraflux_core.alignment.mental_model.agents import MentalModelAgent
from auraflux_core.alignment.objective_claim.agents import ObjectiveClaimAgent
from auraflux_core.alignment.threshold_claim.agents import ThresholdClaimAgent
from auraflux_core.canvases.agents import KnowledgeArchitect
from auraflux_core.canvases.boundary.schemas import BoundaryAgentConfig
from auraflux_core.canvases.exploration.agents import \
    ForwardExplorationQueryAgent
from auraflux_core.canvases.exploration.schemas import \
    ConceptExploreAgentConfig,
    ForwardExplorationQueryAgentConfig
from auraflux_core.canvases.decomposition.schemas import \
    DecompositionAgentConfig
from auraflux_core.canvases.framing.concept.schemas import \
    ConceptFramingAgentConfig
from auraflux_core.canvases.framing.query.schemas import \
    QueryFramingAgentConfig
from auraflux_core.canvases.graph.agents import GraphAgent
from auraflux_core.canvases.graph.schemas import \
    GraphAgentConfig
from auraflux_core.canvases.hypothesis_analysis.schemas import \
    HypothesisAnalysisAgentConfig
from auraflux_core.canvases.inquiry.concept.schemas import \
    ConceptInquiryAgentConfig
from auraflux_core.canvases.probe.agents import SignalProbingQueryAgent
from auraflux_core.canvases.probe.schemas import (
    ConceptProbeAgentConfig, SignalProbingQueryAgentConfig)
from auraflux_core.canvases.logic_critique.schemas import \
    LogicCritiqueAgentConfig
from auraflux_core.core.agents.base import BaseAgent
from auraflux_core.core.protocols.agents import AgentProtocol
from auraflux_core.core.protocols.clients import ClientManagerProtocol
from auraflux_core.core.protocols.tools import ToolProtocol
from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.rag.agents.keywords_extractor import ExtractKeywordsAgent
from auraflux_core.rag.schemas.agents import ExtractKeywordsAgentConfig, SynthesizeConceptAgentConfig

Agent = Union[
    MentalModelAgent,
    ObjectiveClaimAgent,
    ThresholdClaimAgent,
    ExtractKeywordsAgent,
    KnowledgeArchitect,
    # TODO: interfaces of BaseAgent were changed, so these agents are
    # TODO: temporarily disabled until they are updated to match
    # TODO: the new interface.
    # GraphSynthesistAgent,
    # OntologyAuditor
]


@dataclass
class AgentImplementation:
    agent_class: Callable[[AgentConfig, ClientManagerProtocol], AgentProtocol]
    config_class: Type[AgentConfig]
    tool_config_mapping: Dict[str, ToolProtocol] = field(default_factory=dict)

    def build_agent(self, config: AgentConfig, client_manager: ClientManagerProtocol) -> AgentProtocol:
        if config is None:
            raise ValueError("config cannot be None; AgentConfig requires mandatory fields (name, provider, model)")

        if not isinstance(config, self.config_class):
            raise ValueError(f"config must be an instance of {self.config_class.__name__}")

        return self.agent_class(config, client_manager)

# Central Registry
AGENT_REGISTRY: Dict[str, AgentImplementation] = {
    # Alignment Agents
    'MentalModelAgent': AgentImplementation(
        agent_class=MentalModelAgent,
        config_class=AgentConfig
    ),
    'ObjectiveClaimAgent': AgentImplementation(
        agent_class=ObjectiveClaimAgent,
        config_class=AgentConfig
    ),
    'ThresholdClaimAgent': AgentImplementation(
        agent_class=ThresholdClaimAgent,
        config_class=AgentConfig
    ),
    # RAG Agents
    'ExtractKeywordsAgent': AgentImplementation(
        agent_class=ExtractKeywordsAgent,
        config_class=ExtractKeywordsAgentConfig
    ),
    'SynthesizeConceptAgent': AgentImplementation(
        agent_class=BaseAgent,
        config_class=SynthesizeConceptAgentConfig
    ),
    # Canvas Agents
    'BoundaryAgent': AgentImplementation(
        agent_class=KnowledgeArchitect,
        config_class=BoundaryAgentConfig
    ),
    'DecompositionAgent': AgentImplementation(
        agent_class=KnowledgeArchitect,
        config_class=DecompositionAgentConfig
    ),
    'ConceptFramingAgent': AgentImplementation(
        agent_class=KnowledgeArchitect,
        config_class=ConceptFramingAgentConfig
    ),
    'QueryFramingAgent': AgentImplementation(
        agent_class=KnowledgeArchitect,
        config_class=QueryFramingAgentConfig
    ),
    'ConceptInquiryAgent': AgentImplementation(
        agent_class=KnowledgeArchitect,
        config_class=ConceptInquiryAgentConfig
    ),
    'HypothesisAnalysisAgent': AgentImplementation(
        agent_class=KnowledgeArchitect,
        config_class=HypothesisAnalysisAgentConfig
    ),
    'LogicCritiqueAgent': AgentImplementation(
        agent_class=KnowledgeArchitect,
        config_class=LogicCritiqueAgentConfig
    ),
    'ConceptExploreAgent': AgentImplementation(
        agent_class=ForwardExplorationQueryAgent,
        config_class=ConceptExploreAgentConfig
    ),
    'ForwardExplorationQueryAgent': AgentImplementation(
        agent_class=ForwardExplorationQueryAgent,
        config_class=ForwardExplorationQueryAgentConfig
    ),
    'GraphAgent': AgentImplementation(
        agent_class=GraphAgent,
        config_class=GraphAgentConfig
    ),
    'SignalProbingQueryAgent': AgentImplementation(
        agent_class=SignalProbingQueryAgent,
        config_class=SignalProbingQueryAgentConfig
    ),
    'ConceptProbeAgent': AgentImplementation(
        agent_class=SignalProbingQueryAgent,
        config_class=ConceptProbeAgentConfig
    ),
    # 'OntologyAuditor': AgentImplementation(
    #     agent_class=OntologyAuditor,
    #     config_class=AgentConfig,
    # ),
    # Default fallback or other agents
    'default': AgentImplementation(
        agent_class=BaseAgent,
        config_class=AgentConfig
    )
}