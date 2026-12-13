from typing import Literal

from langgraph.types import Command, interrupt
from langgraph.graph import END

from state import AgentState

from .core import logger


def approval_node(
    state: AgentState,
) -> Command[Literal["executor_node", "planner_node", "human_review_node"]]:
    """
    Generic post-step approval gate, for any agent whose registry entry has
    requires_human_approval=true. Rejection is treated exactly like a step
    failure (funnels into the same planner_node replan path) — no separate
    rejection-handling logic needed.
    """
    idx = state["current_step_index"]
    step = state["plan"][idx]

    logger.info("[approval] pausing for approval, step=%d agent=%s", idx, step["agent_name"])
    decision = interrupt(
        {
            "question": f"Approve this step before continuing? ({step['description']})",
            "agent": step["agent_name"],
            "output": step.get("result"),
        }
    )
    approved = decision.get("approved", False) if isinstance(decision, dict) else bool(decision)
    logger.info("[approval] resumed with approved=%s", approved)

    if not approved:
        feedback = (
            decision.get("feedback", "Rejected by human reviewer.")
            if isinstance(decision, dict)
            else "Rejected by human reviewer."
        )
        plan = state["plan"][:]
        plan[idx] = {**step, "status": "failed", "error": feedback}
        return Command(goto="planner_node", update={"plan": plan})

    if idx + 1 < len(state["plan"]):
        return Command(goto="executor_node", update={"current_step_index": idx + 1})

    logger.info("[approval] all steps complete, moving to human_review_node")
    return Command(goto="human_review_node", update={})



def human_review_node(
    state: AgentState,
) -> Command[Literal["planner_node", "__end__"]]:
    # Only show artifacts this plan's steps actually produced - otherwise a
    # leftover field from an earlier, unrelated task in this same persistent
    # thread can get shown as if it were this task's output.
    plan_agents = {step["agent_name"] for step in state.get("plan", [])}

    payload = {"question": "Approve this output?"}
    if "research_agent" in plan_agents and state.get("research_output"):
        payload["research_output"] = state["research_output"]
    if "writer_agent" in plan_agents and state.get("draft"):
        payload["draft"] = state["draft"]
    if "approach_agent" in plan_agents and state.get("proposed_approach"):
        payload["proposed_approach"] = state["proposed_approach"]
    if "code_agent" in plan_agents and state.get("generated_code"):
        payload["generated_code"] = state["generated_code"]
    if "sandbox_agent" in plan_agents and state.get("execution_result"):
        payload["execution_result"] = state["execution_result"]
    if "sql_agent" in plan_agents and state.get("sql_answer"):
        payload["sql_answer"] = state["sql_answer"]
        payload["sql_query"] = state.get("sql_query")
        payload["sql_rows"] = state.get("sql_rows")
    if "artist_agent" in plan_agents and state.get("chart_json"):
        payload["chart_json"] = state["chart_json"]
        payload["chart_spec"] = state.get("chart_spec")

    logger.info("[human_review] pausing for approval, payload_keys=%s", list(payload.keys()))
    decision = interrupt(payload)
    approved = decision.get("approved", False) if isinstance(decision, dict) else bool(decision)
    logger.info("[human_review] resumed with approved=%s", approved)

    if approved:
        return Command(goto=END, update={"approved": True})

    # Rejection funnels into the same planner_node replan/rewind path as any
    # other step failure — the feedback becomes the "error" context, and if
    # the last step was sandbox_agent/evaluator_agent, this correctly
    # rewinds to code_agent instead of pointlessly re-running the last step.
    feedback = (
        decision.get("feedback", "Rejected by human reviewer.")
        if isinstance(decision, dict)
        else "Rejected by human reviewer."
    )
    idx = state["current_step_index"]
    plan = state["plan"][:]
    plan[idx] = {**plan[idx], "status": "failed", "error": feedback}
    return Command(goto="planner_node", update={"plan": plan, "approved": False})