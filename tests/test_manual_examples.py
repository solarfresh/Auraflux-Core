"""Smoke tests for the manual examples.

The manual drifted from the schema and registries once already: examples
used configuration shapes and registry names that no longer existed, so
copying them failed before any LLM call. These tests execute the
configuration-construction parts of the tutorials (no network, no real
API keys) so the next schema or registry change breaks a test instead of
silently drifting the manual again.
"""

import re
from pathlib import Path

import pytest

from auraflux_core.agents import AGENT_REGISTRY
from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.core.schemas.engine import EngineConfig
from auraflux_core.embeddings import EMBEDDING_REGISTRY
from auraflux_core.orchestrators import ORCHESTRATOR_REGISTRY

MANUAL_DIR = Path(__file__).resolve().parent.parent / "manual"
TUTORIALS = MANUAL_DIR / "tutorials"

# Identifiers from the old configuration shape / registry names. They must
# not reappear in the tutorials this smoke test guards.
STALE_IDENTIFIERS = [
    "basic_agent",
    "dual_layer",
    "generic_embedding",
    "default_provider",
    "ParagraphChunker",
    "OpenSearchRetriever",
    "base_agent.py",
]

GUARDED_FILES = [
    TUTORIALS / "engine-tutorial.md",
    TUTORIALS / "backend-integration.md",
    TUTORIALS / "basic-agent-tutorial.md",
    TUTORIALS / "usage.md",
    MANUAL_DIR / "README.md",
]


def python_blocks(path: Path):
    return re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)


def exec_block(path: Path, index: int = 0) -> dict:
    """Execute a tutorial code block as a module (its main() is not run)."""
    namespace = {"__name__": "manual_example"}
    exec(compile(python_blocks(path)[index], str(path), "exec"), namespace)
    return namespace


def test_all_manual_python_blocks_compile():
    blocks = [
        (path, index, block)
        for path in sorted(MANUAL_DIR.rglob("*.md"))
        for index, block in enumerate(python_blocks(path))
    ]
    assert blocks, "no python blocks found in manual"
    for path, index, block in blocks:
        compile(block, f"{path}:{index}", "exec")


@pytest.mark.parametrize("path", GUARDED_FILES, ids=lambda p: p.name)
def test_no_stale_identifiers(path):
    text = path.read_text(encoding="utf-8")
    for identifier in STALE_IDENTIFIERS:
        assert identifier not in text, f"{identifier} reappeared in {path.name}"


@pytest.mark.parametrize(
    "path,env_var",
    [
        (TUTORIALS / "engine-tutorial.md", "GEMINI_API_KEY"),
        (TUTORIALS / "backend-integration.md", "OPENAI_API_KEY"),
    ],
    ids=["engine", "backend"],
)
def test_engine_config_builder_executes(path, env_var, monkeypatch):
    monkeypatch.setenv(env_var, "test-key")
    namespace = exec_block(path)
    config = namespace["build_engine_config"]()
    assert isinstance(config, EngineConfig)
    providers = config.client_config.providers
    assert len(providers) == 1
    assert providers[0].supported_families, "example provider lists no models"


def test_basic_agent_builders_execute(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    namespace = exec_block(TUTORIALS / "basic-agent-tutorial.md")
    config = namespace["build_agent_config"]()
    assert isinstance(config, AgentConfig)
    client_manager = namespace["build_client_manager"]()
    provider_ids = [p.id for p in client_manager.config.providers]
    # The agent's provider field must name a configured provider id.
    assert config.provider in provider_ids


def test_registry_names_used_in_tutorials_exist():
    registries = {
        "agent_type": AGENT_REGISTRY,
        "orchestrator_type": ORCHESTRATOR_REGISTRY,
        "embedding_type": EMBEDDING_REGISTRY,
    }
    checked = 0
    for path in GUARDED_FILES:
        text = path.read_text(encoding="utf-8")
        for parameter, registry in registries.items():
            for name in re.findall(rf'{parameter}="([^"]+)"', text):
                assert name in registry, f"{parameter}={name!r} in {path.name} is not registered"
                checked += 1
    assert checked, "no registry names found in tutorials"
