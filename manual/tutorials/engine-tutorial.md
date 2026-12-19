# Auraflux Engine Tutorial (`engine-tutorial.md`)

This tutorial introduces the core concepts, initialization workflow, and execution patterns of [`AurafluxEngine`](../../src/auraflux_core/engine.py:11) within the **Auraflux-Core** framework. The engine serves as the high-level entry point orchestrating LLM clients, agent registries, orchestrator registries, and embedding registries.

---

## 1. Core Architecture & Concepts

[`AurafluxEngine`](../../src/auraflux_core/engine.py:11) coordinates several internal components to provide a unified interface for executing agents, orchestrators, and embeddings:

```mermaid
graph TD
    A[EngineConfig] --> B[AurafluxEngine]
    B --> C[ClientManager]
    B --> D[AGENT_REGISTRY]
    B --> E[ORCHESTRATOR_REGISTRY]
    B --> H[EMBEDDING_REGISTRY]
    B --> F[execute_agent]
    B --> G[execute_orchestrator]
    B --> I[execute_embedding]
```

Key responsibilities:
- **Lifecycle Management**: Ensuring safe initialization via [`initialize()`](../../src/auraflux_core/engine.py:32) and defensive checks via [`_ensure_initialized()`](../../src/auraflux_core/engine.py:59).
- **Client Management**: Initializing and wrapping [`ClientManager`](../../src/auraflux_core/core/clients/client_manager.py) using [`EngineConfig`](../../src/auraflux_core/core/schemas/engine.py).
- **Execution Dispatching**: Providing unified methods [`execute_agent`](../../src/auraflux_core/engine.py:79), [`execute_orchestrator`](../../src/auraflux_core/engine.py:122), and [`execute_embedding`](../../src/auraflux_core/engine.py:168) to run registered components.

---

## 2. Basic Initialization and Execution Example

Below is a complete example demonstrating how to configure, initialize, and execute agents, orchestrators, and embeddings using [`AurafluxEngine`](../../src/auraflux_core/engine.py:11):

```python
import asyncio
import os

from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.core.schemas.clients import ClientConfig, ModelConfig, ProviderConfig
from auraflux_core.core.schemas.embeddings import EmbeddingConfig
from auraflux_core.core.schemas.engine import EngineConfig
from auraflux_core.core.schemas.orchestrators import OrchestratorConfig
from auraflux_core.engine import AurafluxEngine


def build_engine_config() -> EngineConfig:
    """Build the engine configuration.

    A provider is identified by `id`; agents and embeddings refer to that
    id through their `provider` field. `supported_families` lists the
    models the provider serves. API keys come from the environment, never
    from source code.
    """
    provider_config = ProviderConfig(
        id="gemini",
        type="GOOGLE",
        api_key=os.environ["GEMINI_API_KEY"],
        supported_families=[
            ModelConfig(id="gemini-flash", name="Gemini Flash"),
            ModelConfig(id="text-embedding-004", name="Text Embedding 004"),
        ],
    )
    return EngineConfig(
        client_config=ClientConfig(providers=[provider_config])
    )


async def main():
    # 1. Instantiate and initialize the engine
    engine = AurafluxEngine(config=build_engine_config())
    await engine.initialize()

    # 2. Execute a registered agent. "default" is the plain BaseAgent;
    #    AGENT_REGISTRY also holds named agents such as GraphAgent and
    #    ExtractKeywordsAgent, each with its own config class.
    agent_config = AgentConfig(
        name="assistant",
        provider="gemini",
        model="gemini-flash",
    )
    agent_response = await engine.execute_agent(
        agent_type="default",
        payload={"prompt": "Hello, Auraflux!"},
        config=agent_config,
    )
    print("Agent Execution Result:", agent_response)

    # 3. Execute a registered orchestrator. ORCHESTRATOR_REGISTRY holds
    #    "default" and "graph".
    orchestrator_response = await engine.execute_orchestrator(
        orchestrator_type="default",
        payload={"task": "Coordinate multi-agent workflow"},
        config=OrchestratorConfig(timeout=60.0, max_retries=5),
    )
    print("Orchestrator Execution Result:", orchestrator_response)

    # 4. Execute embedding generation. EMBEDDING_REGISTRY holds "default".
    embedding_config = EmbeddingConfig(
        provider="gemini",
        model="text-embedding-004",
    )
    embedding_response = await engine.execute_embedding(
        embedding_type="default",
        payload={"text": "Auraflux Core embedding vector test."},
        config=embedding_config,
    )
    print("Embedding Execution Result:", embedding_response)


if __name__ == "__main__":
    asyncio.run(main())
```

---

## 3. Best Practices & Defensive Patterns

1. **Defensive Guard**: Always await `engine.initialize()` before invoking execution methods. Internal helper `_ensure_initialized()` will raise a `RuntimeError` if invoked prematurely.
2. **Exception Resilience**: [`execute_agent`](../../src/auraflux_core/engine.py:79), [`execute_orchestrator`](../../src/auraflux_core/engine.py:122), and [`execute_embedding`](../../src/auraflux_core/engine.py:168) capture exceptions gracefully, returning standardized dictionaries containing `status="failed"` and error details.
3. **Configuration Pydantic Models**: Leverage [`EngineConfig`](../../src/auraflux_core/core/schemas/engine.py), [`OrchestratorConfig`](../../src/auraflux_core/core/schemas/orchestrators.py:15), and [`EmbeddingConfig`](../../src/auraflux_core/core/schemas/embeddings.py) for robust configuration validation.
