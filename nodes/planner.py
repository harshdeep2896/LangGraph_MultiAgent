from typing import Literal

from langgraph.types import Command
from langgraph.graph import END

from output_schema import CorrectedStep, Plan
from state import AgentState, PlanStep

from .core import llm, logger, load_registry


def planner_node(
    state: AgentState,
) -> Command[Literal["executor_node", "__end__"]]:
    """
    First call: LLM builds an ordered plan from candidate_agents.
    Replan call (after a failed step): LLM repairs only the failed step,
    using the error message as context. Completed steps stay untouched.

    Routes to executor_node itself rather than relying on a static edge, so
    that exhausting the retry budget can end the run cleanly (goto=END with
    failure_reason set) instead of raising out of graph.invoke and taking
    the whole Streamlit script down with a traceback.
    """
    registry = load_registry()
    descriptions = {a["name"]: a["description"] for a in registry["agents"]}
    candidate_desc = "\n".join(f"- {name}: {descriptions[name]}" for name in state["candidate_agents"])

    MAX_RETRIES_PER_STEP = 3
    REWIND_TRIGGER_AGENTS = {"sandbox_agent", "evaluator_agent"}

    if state.get("plan"):
        idx = state["current_step_index"]
        failed_step = state["plan"][idx]

        retry_counts = dict(state.get("step_retry_counts") or {})
        attempts = retry_counts.get(idx, 0) + 1
        retry_counts[idx] = attempts

        if attempts > MAX_RETRIES_PER_STEP:
            reason = (
                f"Step {idx} (agent={failed_step['agent_name']}) failed "
                f"{MAX_RETRIES_PER_STEP} retries in a row. Giving up rather than "
                f"looping indefinitely. Last error: {failed_step['error']}"
            )
            logger.error("[planner] giving up — %s", reason)
            plan = state["plan"][:]
            plan[idx] = {**failed_step, "status": "failed"}
            return Command(
                goto=END,
                update={
                    "plan": plan,
                    "approved": False,
                    "failure_reason": reason,
                    "step_retry_counts": retry_counts,
                },
            )

        logger.info(
            "[planner] replanning step %d (agent=%s), retry %d/%d, after error: %s",
            idx, failed_step["agent_name"], attempts, MAX_RETRIES_PER_STEP, failed_step["error"],
        )

        # Find the most recent code_agent step to rewind to, if this failure
        # came from something downstream of code generation. Patching
        # sandbox_agent/evaluator_agent's own step in place just re-words
        # instructions against code that never actually changes.
        rewind_to = idx
        if failed_step["agent_name"] in REWIND_TRIGGER_AGENTS:
            for j in range(idx, -1, -1):
                if state["plan"][j]["agent_name"] == "code_agent":
                    rewind_to = j
                    break

        new_plan = state["plan"][:]

        if rewind_to != idx:
            corrected: CorrectedStep = llm.with_structured_output(CorrectedStep).invoke(
                [
                    (
                        "system",
                        "Downstream testing/evaluation of generated code failed. Produce a "
                        "revised instruction for code_agent that fixes the code to address "
                        "the failure below. Be concrete: name the exact function, endpoint "
                        "or line to change. If the failure detail is vague or contradicted "
                        "by the code and output shown, base the instruction on what the "
                        "output actually says. agent_name must be 'code_agent'.",
                    ),
                    (
                        "user",
                        f"Overall task: {state['task']}\n"
                        f"Step that failed: {failed_step['agent_name']}\n"
                        f"Failure detail: {failed_step['error']}\n\n"
                        f"Current code:\n{state.get('generated_code')}\n\n"
                        f"Execution output:\n{state.get('execution_result')}",
                    ),
                ]
            )

            for j in range(rewind_to, idx + 1):
                new_plan[j] = {**new_plan[j], "status": "pending", "result": None, "error": None}
            new_plan[rewind_to] = {
                "step_id": new_plan[rewind_to]["step_id"],
                "description": corrected.description,
                "agent_name": "code_agent",
                "status": "pending",
                "result": None,
                "error": None,
            }
            logger.info(
                "[planner] rewinding to step %d (code_agent), resetting steps %d-%d, description=%r",
                rewind_to, rewind_to, idx, corrected.description,
            )
            return Command(
                goto="executor_node",
                update={
                    "plan": new_plan,
                    "current_step_index": rewind_to,
                    "step_retry_counts": retry_counts,
                },
            )

        corrected: CorrectedStep = llm.with_structured_output(CorrectedStep).invoke(
            [
                (
                    "system",
                    "A plan step failed. Produce a corrected step to replace it. "
                    "Choose agent_name only from this list:\n" + candidate_desc,
                ),
                (
                    "user",
                    f"Overall task: {state['task']}\n"
                    f"Failed step description: {failed_step['description']}\n"
                    f"Agent used: {failed_step['agent_name']}\n"
                    f"Error: {failed_step['error']}",
                ),
            ]
        )

        fixed_step: PlanStep = {
            "step_id": failed_step["step_id"],
            "description": corrected.description,
            "agent_name": corrected.agent_name,
            "status": "pending",
            "result": None,
            "error": None,
        }
        logger.info(
            "[planner] corrected step %d -> agent=%s, description=%r",
            idx, corrected.agent_name, corrected.description,
        )

        new_plan[idx] = fixed_step
        return Command(
            goto="executor_node",
            update={"plan": new_plan, "step_retry_counts": retry_counts},
        )

    logger.info("[planner] building initial plan from candidates=%s", state["candidate_agents"])

    prior_context = ""
    if state.get("generated_code"):
        prior_context += f"\n\nPreviously generated code (from an earlier related task this session):\n{state['generated_code']}"
    if state.get("proposed_approach"):
        prior_context += f"\n\nPreviously approved approach:\n{state['proposed_approach']}"
    if state.get("draft"):
        prior_context += f"\n\nPreviously written note:\n{state['draft']}"
    if state.get("sql_answer"):
        prior_context += f"\n\nPrevious SQL result (from an earlier related task this session):\n{state['sql_answer']}"
        if state.get("sql_query"):
            prior_context += f"\nThe SQL used was:\n{state['sql_query']}"

    plan_obj: Plan = llm.with_structured_output(Plan).invoke(
        [
            (
                "system",
                "Break the task into an ordered list of steps. Each step must be assigned "
                "to exactly one agent, chosen only from this list:\n" + candidate_desc + "\n"
                "Dependencies are mandatory: when research_agent and writer_agent are both "
                "candidates, research_agent must run first and writer_agent must run after "
                "it. Do not create a plan with writer_agent first. Do not execute the same "
                "agent twice unless the task explicitly requires multiple separate work "
                "products. For a simple greeting or conversation-only message, use writer_agent "
                "as the single step.",
            ),
            ("user", state["task"] + prior_context),
        ]
    )

    plan: list[PlanStep] = [
        {
            "step_id": i,
            "description": step.description,
            "agent_name": step.agent_name,
            "status": "pending",
            "result": None,
            "error": None,
        }
        for i, step in enumerate(plan_obj.steps)
    ]

    for step in plan:
        logger.info("[planner] step %d: agent=%s, description=%r", step["step_id"], step["agent_name"], step["description"])

    return Command(goto="executor_node", update={"plan": plan, "current_step_index": 0})