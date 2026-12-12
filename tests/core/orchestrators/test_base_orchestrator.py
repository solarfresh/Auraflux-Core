from typing import cast
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from auraflux_core.core.orchestrators.base import BaseOrchestrator
from auraflux_core.core.orchestrators.state import (OrchestratorState,
                                                    OrchestratorStatus)
from auraflux_core.core.orchestrators.strategies.base import \
    OrchestrationStrategy
from auraflux_core.core.protocols.agents import AgentProtocol
from auraflux_core.core.schemas.orchestrators import OrchestratorConfig


class MockStrategy(OrchestrationStrategy):
    async def execute(self, payload, tools, agents, state):
        return state

@pytest.fixture
def mock_orchestrator_config():
    strategy = MockStrategy()
    tools = []
    agents = {"agent1": cast(AgentProtocol, MagicMock())}
    return OrchestratorConfig(strategy=strategy, tools=tools, agents=agents)


@pytest.mark.asyncio
async def test_base_orchestrator_initialization(mock_orchestrator_config):
    mock_orchestrator_config.timeout = 15.0
    mock_orchestrator_config.max_retries = 2
    orchestrator = BaseOrchestrator(config=mock_orchestrator_config)
    assert orchestrator.strategy == mock_orchestrator_config.strategy
    assert orchestrator.agents == mock_orchestrator_config.agents
    assert orchestrator.config.timeout == 15.0
    assert orchestrator.config.max_retries == 2

@pytest.mark.asyncio
async def test_orchestrator_config_validation():
    # Test valid config
    config = OrchestratorConfig(timeout=10.0, max_retries=1)
    assert config.timeout == 10.0
    assert config.max_retries == 1

    # Test invalid timeout (<= 0)
    with pytest.raises(ValidationError):
        OrchestratorConfig(timeout=0)

    with pytest.raises(ValidationError):
        OrchestratorConfig(timeout=-5.0)

    # Test invalid max_retries (< 0)
    with pytest.raises(ValidationError):
        OrchestratorConfig(max_retries=-1)

    # Test extra forbidden fields
    with pytest.raises(ValidationError):
        OrchestratorConfig(unknown_field="not_allowed")  # type: ignore

@pytest.mark.asyncio
async def test_base_orchestrator_invalid_agents():
    strategy = MockStrategy()
    tools = []
    with pytest.raises(ValidationError):
        OrchestratorConfig(strategy=strategy, tools=tools, agents=["invalid_type"])  # type: ignore

@pytest.mark.asyncio
async def test_base_orchestrator_run_success(mock_orchestrator_config):
    orchestrator = BaseOrchestrator(config=mock_orchestrator_config)
    state = await orchestrator.execute(payload={"task": "do something"})

    assert orchestrator.state.status == OrchestratorStatus.COMPLETED



def test_state_payload_defaults_to_empty_dict():
    from auraflux_core.core.orchestrators.state import OrchestratorState
    state = OrchestratorState()
    assert state.payload == {}
    state.payload = {"source_node": {"id": "q1"}}
    restored = OrchestratorState.load_checkpoint(state.dump_checkpoint())
    assert restored.payload == {"source_node": {"id": "q1"}}
