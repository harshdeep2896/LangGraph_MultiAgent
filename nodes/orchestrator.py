from state import AgentState

from output_schema import AgentSelection, TaskClassification, TaskContinuity

from .core import llm, logger, load_registry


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

    classification: TaskClassification = llm.with_structured_output(TaskClassification).invoke(
        [
            (
                "system",
                "Classify whether this task needs a workflow plan or can be answered directly.\n"
                "Return route='direct' for greetings, introductions, casual conversation, and "
                "simple general-knowledge questions answerable from established knowledge "
                "without using tools. The writer agent can answer these in one step.\n"
                "Return route='planned' for tasks needing web research, database queries, SQL, "
                "charts, code generation/testing, approval, prior artifacts, or coordination "
                "between multiple agents. When uncertain whether current or external information "
                "is needed, choose planned.",
            ),
            ("user", state["task"]),
        ]
    )

    logger.info("[orchestrator] route=%s reason=%r", classification.route, classification.reason)

    if classification.route == "direct":
        return {
            "candidate_agents": ["writer_agent"],
            "messages": [("user", state["task"])],
            "plan": [
                {
                    "step_id": 0,
                    "description": state["task"],
                    "agent_name": "writer_agent",
                    "status": "pending",
                    "result": None,
                    "error": None,
                }
            ],
            "current_step_index": 0,
            "step_retry_counts": {},
            "failure_reason": None,
            "direct_answer": True,
        }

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
        "direct_answer": False,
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