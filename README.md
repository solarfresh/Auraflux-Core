# Auraflux Core

`auraflux_core` is the agent engine for Auraflux. It gives agents a persistent,
explicit structure to reason over — a mesh of propositions, questions,
boundaries, and events — instead of re-judging from scratch on every turn.
Domain experts discuss and confirm that structure; agents act inside it, with
each judgment traceable to its basis and verification.

## Key Features

* **Canvas agents**: dedicated agents that grow the structure —
  exploration with blind self-audit (`ForwardExplorationQueryAgent`,
  `ConceptExploreAgent`), observable-signal probes (`SignalProbingQueryAgent`
  behind QueryProbe/ConceptProbe), and graph landing with ontology
  validation (`GraphAgent`).
* **GraphOrchestrator**: one entry point (`graph`) dispatching user actions
  (QueryExplore, QueryProbe, ConceptExplore, ConceptProbe, and legacy
  single-agent actions) through a business router that owns ordering,
  termination splits, and payload handoff.
* **Node types**: QUERY, CONCEPT, EVENT, and BOUNDARY have defined usage today;
  further types are confirmed and implemented one by one. Node type assignment
  is the Graph agent's job — generation agents stay node-type unaware in their
  output.
* **Unified LLM orchestration**: multiple providers through a centralized
  `ClientManager`, model-agnostic agent configs, queue-based dispatching for
  Celery-style workers.
* **Extensible base architecture**: `BaseAgent`, `BaseTool`, and handler
  pipelines (direct, plan-and-execute) for custom agents.

## Architecture

| Module | Description |
| :--- | :--- |
| `canvases/exploration` | Exploration agents: framing, blind audit, proposals. |
| `canvases/probe` | Probe agents: steps with observable signals and criteria. |
| `canvases/graph` | Graph landing and ontology validation. |
| `canvases/orchestrators.py` | GraphOrchestrator and GraphRouter action dispatch. |
| `core` | Agents, clients, schemas, tools, pipelines, orchestrator base. |
| `alignment` | Alignment subsystem (mental model, claims). |
| `rag` | Retrieval-augmented generation utilities. |
| `engine.py` | Engine entry points and registries. |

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

Tests live under `tests/`, split by scope (for example
`tests/canvases/agents/` per agent, `tests/canvases/test_graph_router.py`).
