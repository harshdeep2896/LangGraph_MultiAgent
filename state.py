from typing import Annotated, Literal, TypedDict, Any

from langgraph.graph.message import add_messages


class PlanStep(TypedDict):
    step_id: int
    description: str
    agent_name: str
    status: Literal["pending", "done", "failed"]
    result: str | None
    error: str | None

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    task: str
    candidate_agents: list[str]
    plan: list[PlanStep]
    current_step_index: int
    research_output: str | None
    draft: str | None
    approved: bool | None
    generated_code: str | None 
    execution_result: str | None 
    proposed_approach: str | None 
    step_retry_counts: dict[int, int]
    failure_reason: str | None
    sql_query: str | None
    sql_answer: str | None        # the 2-4 sentence insight
    sql_rows: list[dict[str, Any]] | None   # structured, ≤100 rows
    sql_columns: list[str] | None
    chart_json: str | None        # plotly fig.to_json()
    chart_spec: dict | None       # {chart_type, x, y, title, reason}
    direct_answer: bool
    conversation_history: list[dict[str, str]]

