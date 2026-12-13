# Auraflux Core

`auraflux_core` is the agent engine for Auraflux: a model-agnostic framework
for building multi-agent systems where judgments stay traceable to their
basis. It provides the shared machinery — agents, clients, tools,
orchestration, retrieval — and the domain subsystems built on top of it.

## Key Features

* **Unified LLM orchestration**: multiple providers through a centralized
  `ClientManager`, model-agnostic agent configs, queue-based dispatching for
  Celery-style workers.
* **Extensible base architecture**: `BaseAgent`, `BaseTool`, and handler
  pipelines (direct, plan-and-execute) for custom agents, registered through
  agent/orchestrator registries the engine resolves by name.
* **Orchestration**: strategies dispatch agent steps with state, history, and
  checkpointing, so multi-agent flows can be controlled, resumed, and traced.
* **Retrieval (RAG)**: chunking, embedding, filtering, and retrieval
  components for grounding agents in documents.
* **Alignment**: mental-model and claim subsystems for checking statements
  against thresholds and objectives.
* **Canvases**: agents that grow an explicit structure of propositions,
  questions, boundaries, and events — exploration with blind self-audit,
  observable-signal probes, and graph landing with ontology validation,
  dispatched by user action through `GraphOrchestrator`.

## Architecture

| Module | Description |
| :--- | :--- |
| `core` | Agents, clients, configs, embeddings, messages, orchestrators, parsers, protocols, schemas, tools. |
| `engine.py` | `AurafluxEngine` entry point and registries. |
| `rag` | Chunkers, processors, retrievers, filters, and RAG agents/tools. |
| `alignment` | Mental model, objective/threshold claims, alignment orchestrators. |
| `canvases` | Exploration, probe, and graph agents plus action orchestration. |

## Setup

Requirements: Python 3.12+, Pydantic V2.

```bash
pip install -e .
# Provider keys depend on the handlers you use, e.g. GEMINI_API_KEY, OPENAI_API_KEY
```

## Development

```bash
python -m pytest tests/ -o addopts=''
```

Tests live under `tests/`, split by scope.
