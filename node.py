import importlib
import json
import logging
from pathlib import Path
from typing import Literal

from langchain_openai import ChatOpenAI
from langgraph.graph import END
from langgraph.types import Command, interrupt

from output_schema import AgentSelection, CorrectedStep, Plan, TaskContinuity
from state import AgentState, PlanStep

logger = logging.getLogger(__name__)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
REGISTRY_PATH = Path(__file__).parent / "registry.json"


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


# ---------- Nodes ----------

def orchestrator_node(state: AgentState) -> dict:
    """
    Ask the LLM which registry agents are relevant, and always reset plan
    bookkeeping (current_step_index, step_retry_counts, plan) so a fresh
    plan gets built for every new task — never "replan" a finished or
    unrelated previous plan just because one happens to still be in state.

    Separately: if this thread has prior conversation, classify whether the
    new task continues it. Only when it's genuinely unrelated do we also
    wipe prior artifacts (generated_code, draft, etc.) — a real continuation
    keeps them so planner_node can build on them.
    """
    logger.info("[orchestrator] task=%r", state["task"])

    # ── Read-only guard ──────────────────────────────────────────────
    # This whole system can only SELECT and visualise data — there is no
    # agent that mutates the database. If the task is asking to change data,
    # refuse HERE, before any LLM selection/planning call, so we burn zero
    # tokens and never spin the planner on an impossible step.
    #
    # This is a cheap pre-filter for a clean UX, NOT the safety guard —
    # run_query's keyword blocklist is the actual guarantee nothing mutates.
    # We only scan the first few words so phrases like "orders customers did
    # not delete" don't trip a false refusal.
    DESTRUCTIVE_VERBS = {
        "delete", "drop", "truncate", "update", "insert",
        "alter", "remove", "wipe", "erase", "modify", "purge",
    }
    opening_words = state["task"].lower().split()[:4]
    if any(word in DESTRUCTIVE_VERBS for word in opening_words):
        logger.info("[orchestrator] destructive intent detected, refusing without planning")
        return {
            # No agents, no plan → the graph routes straight to END (see graph.py).
            "candidate_agents": [],
            "plan": [],
            "current_step_index": 0,
            "step_retry_counts": {},
            # failure_reason is what app.py renders as the polite refusal.
            "failure_reason": (
                "This system is read-only. It can query and visualise the e-commerce "
                "database but cannot modify, delete, insert, or update any data. "
                "Try rephrasing as a question — e.g. 'how many orders are there?' "
                "or 'show revenue by category as a chart'."
            ),
            # Keep the message log consistent with the normal path.
            "messages": [("user", state["task"])],
        }
    # ─────────────────────────────────────────────────────────────────

    registry = load_registry()
    agent_list = "\n".join(f"- {a['name']}: {a['description']}" for a in registry["agents"])
    valid_names = {a["name"] for a in registry["agents"]}

    selection: AgentSelection = llm.with_structured_output(AgentSelection).invoke(
        [
            (
                "system",
                "These agents fall into two categories:\n"
                "1. General-purpose (research_agent, writer_agent) — usable standalone or "
                "together, for any kind of task, including questions ABOUT code that don't "
                "require writing any.\n"
                "2. The coding-pipeline group (approach_agent, code_agent, sandbox_agent, "
                "evaluator_agent) — an all-or-nothing unit. Include all four together only "
                "when the task genuinely requires writing, testing, and evaluating new code. "
                "evaluator_agent) — an all-or-nothing unit. Include all four together only "
                "when the task genuinely requires writing, testing, and evaluating new code. "
                "Never include just one or two of this group in isolation.\n"
                "3. The data group (sql_agent, artist_agent) — for questions about the "
                "e-commerce database. sql_agent is standalone; add artist_agent only when the "
                "task asks for a chart or visualisation. Never select artist_agent alone.\n"
                "Pick the minimal set that actually fits the task.\n"
                "Return only names from this exact list:\n" + agent_list,
            ),
            ("user", state["task"]),
        ]
    )

    candidates = [name for name in selection.selected_agents if name in valid_names]
    if not candidates:
        logger.warning("[orchestrator] LLM returned no valid agents, falling back to all: %s", valid_names)
        candidates = list(valid_names)

    # The coding-pipeline group is all-or-nothing - if the LLM picked any
    # part of it, force in the rest rather than trusting it got this right.
    CODING_PIPELINE_GROUP = {"approach_agent", "code_agent", "sandbox_agent", "evaluator_agent"}
    if CODING_PIPELINE_GROUP & set(candidates):
        missing = CODING_PIPELINE_GROUP - set(candidates)
        if missing:
            logger.info("[orchestrator] completing coding-pipeline group, adding: %s", missing)
        candidates = list(set(candidates) | CODING_PIPELINE_GROUP)
    elif "research_agent" in candidates and "writer_agent" not in candidates:
        # research_agent alone only ever produces raw search bullets, which
        # nothing renders as a final answer. For a purely informational task
        # (no coding pipeline involved), pair it with writer_agent so the run
        # ends with an actual written response.
        logger.info("[orchestrator] research_agent selected alone, adding writer_agent")
        candidates = candidates + ["writer_agent"]
    elif "artist_agent" in candidates and "sql_agent" not in candidates:
        # artist_agent can't query the DB — it only plots sql_agent's rows.
        # If the LLM picked it alone, force in its data source.
        logger.info("[orchestrator] artist_agent selected alone, adding sql_agent")
        candidates = candidates + ["sql_agent"]

    logger.info("[orchestrator] selected candidate_agents=%s", candidates)

    update: dict = {
        "candidate_agents": candidates,
        "messages": [("user", state["task"])],
        "plan": [],
        "current_step_index": 0,
        "step_retry_counts": {},
        "failure_reason": None,
    }

    prior_messages = state.get("messages") or []
    if prior_messages:
        history_text = "\n".join(f"- {getattr(m, 'content', str(m))}" for m in prior_messages)
        continuity: TaskContinuity = llm.with_structured_output(TaskContinuity).invoke(
            [
                (
                    "system",
                    "Conversation history follows, then a new task. Decide whether the new "
                    "task is a continuation/follow-up of that history or a new, unrelated task.",
                ),
                ("user", f"Conversation so far:\n{history_text}\n\nNew task: {state['task']}"),
            ]
        )
        logger.info("[orchestrator] is_continuation=%s", continuity.is_continuation)

        if not continuity.is_continuation:
            update.update(
                {
                    "generated_code": None,
                    "execution_result": None,
                    "proposed_approach": None,
                    "draft": None,
                    "research_output": None,
                    "approved": None,
                    "sql_query": None,
                    "sql_answer": None,
                    "sql_rows": None,
                    "sql_columns": None,
                    "chart_json": None,
                    "chart_spec": None,
                }
            )

    return update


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
                "to exactly one agent, chosen only from this list:\n" + candidate_desc,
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


def executor_node(
    state: AgentState,
) -> Command[Literal["executor_node", "planner_node", "human_review_node", "approval_node"]]:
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

    logger.info("[executor] all steps complete, moving to human_review_node")
    return Command(goto="human_review_node", update=update)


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
