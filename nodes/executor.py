from typing import Literal

from langgraph.graph import END
from langgraph.types import Command

from state import AgentState

from .core import logger, get_agent_instance, get_registry_entry


def executor_node(
    state: AgentState,
) -> Command[Literal["executor_node", "planner_node", "human_review_node", "approval_node", "__end__"]]:
    """
    Run plan[current_step_index] with its assigned worker agent (via registry).
    - success, agent requires_human_approval -> approval_node (gates continuing)
    - success + more steps left              -> advance index, loop back to self
    - success + last step                    -> go to human_review_node
    - exception                              -> mark step failed, go back to planner_node
    """
    idx = state["current_step_index"]
    step = state["plan"][idx]
    plan = state["plan"][:]

    logger.info("[executor] running step %d/%d via agent=%s", idx + 1, len(plan), step["agent_name"])

    try:
        agent = get_agent_instance(step["agent_name"])
        result = agent.run(state)
    except Exception as e:
        logger.error("[executor] step %d failed (agent=%s): %s", idx, step["agent_name"], e)
        plan[idx] = {**step, "status": "failed", "error": str(e)}
        return Command(goto="planner_node", update={"plan": plan})

    logger.info("[executor] step %d succeeded (agent=%s)", idx, step["agent_name"])
    plan[idx] = {**step, "status": "done", "result": str(result)}
    update = {**result, "plan": plan}

    entry = get_registry_entry(step["agent_name"])
    if entry and entry.get("requires_human_approval"):
        logger.info("[executor] step %d (agent=%s) requires human approval", idx, step["agent_name"])
        return Command(goto="approval_node", update=update)

    if idx + 1 < len(plan):
        update["current_step_index"] = idx + 1
        return Command(goto="executor_node", update=update)

    if state.get("direct_answer"):
        logger.info("[executor] direct answer complete, ending workflow")
        return Command(goto=END, update=update)

    logger.info("[executor] all steps complete, moving to human_review_node")
    return Command(goto="human_review_node", update=update)