from unittest.mock import MagicMock

import pytest

from auraflux_core.canvases.forward_graph.query.orchestrators import \
    ForwardGraphQueryOrchestrator
from auraflux_core.core.schemas.orchestrators import OrchestratorConfig
from auraflux_core.orchestrators import ORCHESTRATOR_REGISTRY


def _config(agents):
    strategy = MagicMock()
    return OrchestratorConfig(strategy=strategy, agents=agents)


def test_registry_contains_forward_graph_query():
    impl = ORCHESTRATOR_REGISTRY["forward_graph_query"]
    assert impl.orchestrator_class is ForwardGraphQueryOrchestrator


def test_build_with_required_agents():
    agents = {"ForwardExplorationQueryAgent": MagicMock(), "GraphQueryAgent": MagicMock()}
    orchestrator = ForwardGraphQueryOrchestrator(config=_config(agents))
    assert orchestrator.agents == agents


def test_missing_agent_raises():
    with pytest.raises(ValueError, match="Missing required agents"):
        ForwardGraphQueryOrchestrator(config=_config({}))
