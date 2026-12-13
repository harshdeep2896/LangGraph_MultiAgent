"""
Shared node infrastructure: the LLM handle, logger, and registry helpers.

Every node module imports from here. Nodes never import each other, so there
is no circular-import risk — the dependency graph is a star: core ← each node.
"""
import importlib
import json
import logging
from pathlib import Path

from langchain_openai import ChatOpenAI

logger = logging.getLogger("node")   # keep the "node" logger name app.py listens on

# One shared LLM handle for all nodes (orchestrator, planner, corrections).
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

REGISTRY_PATH = Path(__file__).parent.parent / "registry.json"


def load_registry() -> dict:
    with open(REGISTRY_PATH) as f:
        return json.load(f)


def get_agent_instance(name: str):
    registry = load_registry()
    entry = next((a for a in registry["agents"] if a["name"] == name), None)
    if entry is None:
        raise ValueError(f"No agent named '{name}' in registry.json")
    module = importlib.import_module(entry["module"])
    agent_cls = getattr(module, entry["class"])
    return agent_cls()


def get_registry_entry(name: str) -> dict | None:
    registry = load_registry()
    return next((a for a in registry["agents"] if a["name"] == name), None)