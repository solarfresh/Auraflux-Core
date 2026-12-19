# Basic Agent Creation Tutorial (`basic-agent-tutorial.md`)

This tutorial demonstrates how to build a basic agent using [`BaseAgent`](../../src/auraflux_core/core/agents/base.py) and [`ClientManager`](../../src/auraflux_core/core/clients/client_manager.py) within the **Auraflux-Core** framework before progressing to advanced RAG scenarios.

---

## 1. Introduction

In **Auraflux-Core**, the foundational building block for AI interactions is [`BaseAgent`](../../src/auraflux_core/core/agents/base.py). Understanding how to initialize a basic agent sets the stage for utilizing specialized extractors like [`ExtractKeywordsAgent`](../../src/auraflux_core/rag/agents/keywords_extractor.py).

---

## 2. Architecture Overview

```mermaid
graph TD
    User([User Prompt]) --> Agent[BaseAgent]
    subgraph Core Execution
        Agent --> Formatter[PromptFormatter]
        Formatter --> Client[ClientManager / LLM]
    end
    Client --> Response([Agent Response])
```

---

## 3. Implementation Code

Below is a simple example showing how to configure and run a basic summarization/greeting agent by subclassing `BaseAgent`.

```python
import asyncio
import os

from auraflux_core.core.agents.base import BaseAgent
from auraflux_core.core.clients.client_manager import ClientManager
from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.core.schemas.clients import ClientConfig, ModelConfig, ProviderConfig
from auraflux_core.core.schemas.messages import PromptConfig, SystemPromptSpec


class BasicAssistantAgent(BaseAgent):
    """A simple concrete assistant agent implementation."""
    pass


def build_client_manager() -> ClientManager:
    """ClientManager requires a ClientConfig listing its providers.

    A provider is identified by `id`; the agent config below refers to
    that id through its `provider` field.
    """
    provider_config = ProviderConfig(
        id="gemini",
        type="GOOGLE",
        api_key=os.environ["GEMINI_API_KEY"],
        supported_families=[
            ModelConfig(id="gemini-flash-lite-latest", name="Gemini Flash Lite"),
        ],
    )
    return ClientManager(config=ClientConfig(providers=[provider_config]))


def build_agent_config() -> AgentConfig:
    """AgentConfig requires name, provider, and model."""
    prompt_config = PromptConfig(
        system=SystemPromptSpec(
            templates={
                "default": "You are a helpful and concise assistant. Answer user requests directly."
            }
        )
    )
    return AgentConfig(
        name="BasicAssistant",
        provider="gemini",
        model="gemini-flash-lite-latest",
        temperature=0.7,
        prompt_config=prompt_config,
        pipeline_name="direct",
    )


async def main():
    # 1. Initialize the client manager (instantiates provider handlers)
    client_manager = build_client_manager()
    await client_manager.initialize()

    # 2. Instantiate the agent
    agent = BasicAssistantAgent(
        config=build_agent_config(),
        client_manager=client_manager,
    )

    # 3. Execute with a dictionary payload containing the prompt/input
    payload = {"prompt": "Explain what an AI agent is in one sentence."}
    result = await agent.execute(payload=payload)

    print("Agent Response:")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
```

---

## 4. Next Steps

Once you are comfortable with creating basic agents, you can proceed to the advanced RAG example:
- [`Orchestrator & ExtractKeywordsAgent Example`](../examples/rag/orchestrator-keywords-example.md)
