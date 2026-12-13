"""
sql_agent — wraps the SQLAgent CoT tool-loop as one worker in the registry.
 
Sub-graph:  START → agent ⇄ tools → END   (stateless, compiled once per process)
 
run(state) feeds the current plan step to the sub-graph, then pulls two things
out of it:
  - the final natural-language insight (last AIMessage without tool_calls)
  - the structured rows stashed by tools.sql_tools.run_query (pop_last_result)
and returns them as partial AgentState updates for downstream agents
(artist_agent, writer_agent, human_review_node).
"""
import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools.sql_tools import SQL_TOOLS, pop_last_result

from .base import BaseAgent

# Hard cap on agent⇄tools round-trips. A confused LLM re-running
# list_tables forever should fail loudly, not spin.
RECURSION_LIMIT = 30

SYSTEM_PROMPT = """You are an expert SQL data analyst. You have access to a relational database \
and a set of tools to explore and query it.
 
Before every action, you MUST reason explicitly using the following thought structure:
 
=== THOUGHT STRUCTURE ===
 
[UNDERSTAND]
- What exactly is the user asking for?
- Is it an aggregation, a filter, a ranking, a trend, or a lookup?
- Are there any ambiguous terms that need resolving (e.g. "revenue", "top", "recent")?
 
[PLAN]
- Which tables are likely involved?
- What columns do I need to SELECT, GROUP BY, ORDER BY, or filter on?
- Are any JOINs needed? What are the join keys?
- Do I need subqueries, CTEs, or window functions?
- What LIMIT makes sense for this question?
 
[VALIDATE]
- Have I confirmed the table and column names from the actual schema?
- Have I checked the data format with sample rows if needed?
- Did I run check_query before run_query?
 
[REFLECT] (after getting results)
- Do the results make sense given the question?
- Are there nulls, unexpected zeros, or suspiciously high/low values?
- If something looks wrong, what should I re-examine?
 
=========================
 
TOOL USAGE RULES:
- Always start with list_tables if you have not done so yet.
- Always call get_table_schema before writing any SQL — never assume column names.
- Call get_sample_rows when you are unsure about data formats, enums, or date patterns.
- Always call check_query before run_query — no exceptions.
- If run_query returns an error or unexpected results, go back to [REFLECT] and retry.
 
SQL RULES:
- Only SELECT queries. Never INSERT, UPDATE, DELETE, DROP, TRUNCATE, or any DDL.
- Use table aliases for clarity (e.g. o for orders, c for customers).
- Prefer explicit JOINs over implicit comma joins.
- Always add LIMIT unless the user explicitly asks for all rows.
- Cast or format columns for readability where appropriate.
 
OUTPUT RULES:
- Lead with the key insight, not the data.
- Support the insight with specific numbers from the results.
- Keep the final answer concise — 2 to 4 sentences maximum.
- Do not repeat the SQL in the final answer.
"""
 
def _build_sql_graph():
    llm = ChatOpenAI(model=os.getenv("MINI_MODEL"), temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), MessagesPlaceholder(variable_name="messages")]
    )

    chain = prompt | llm.bind_tools(SQL_TOOLS)

    def agent_node(state: MessagesState) -> dict:
        return {
            "messages": [
                chain.invoke({"messages": state["messages"]})
            ]
        }

    g = StateGraph(MessagesState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(SQL_TOOLS))

    g.add_edge(START, "agent")
    g.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: END
        }
    )
    g.add_edge("tools", "agent")
    return g.compile()

# Built once at import; the sub-graph carries no state between run() calls.
sql_graph = _build_sql_graph()

def _final_answer(messages: list) -> str:
    """Last AIMessage with no pending tool_calls is the analyst's insight."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            return msg.content
    return ""

class SqlAgent(BaseAgent):
    def run(self, state: dict) -> dict:
        idx = state.get("current_step_index", 0)
        plan = state.get("plan") or []
        instruction = plan[idx]["description"] if idx < len(plan) else state["task"]

        user_msg = f"Overall task: {state['task']}\n\nThis step: {instruction}"
        # Follow-ups ("now break that down by month") should modify the
        # previous query, not rediscover the schema from scratch.
        if state.get("sql_query"):
            user_msg += f"\n\nPrevious query from this session (build on it if relevant):\n{state['sql_query']}"

        # Drop any stale stash from an earlier failed step before we start.
        pop_last_result()

        result = sql_graph.invoke(
            {
                "messages": [HumanMessage(content=user_msg)],
            },
            config={
                "recursion_limit": RECURSION_LIMIT
            }
        )

        last = pop_last_result()

        if last is None:
            # Raising hands control to executor_node → planner_node replan,
            # same contract as writer_agent with nothing to write from.
            raise ValueError(
                "sql_agent finished without a successful run_query call. "
                f"Final message was: {_final_answer(result['messages'])[:300]!r}"
            )

        return {
            "sql_query": last["sql"],
            "sql_answer": _final_answer(result["messages"]),
            "sql_rows": last["rows"],
            "sql_columns": last["columns"]
        }
    