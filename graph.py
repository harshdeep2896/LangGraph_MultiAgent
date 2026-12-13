import logging

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from nodes import (
    approval_node,
    executor_node,
    human_review_node,
    orchestrator_node,
    planner_node
)
from state import AgentState

graph_builder = StateGraph(AgentState)
graph_builder.add_node("orchestrator_node", orchestrator_node)
graph_builder.add_node("planner_node", planner_node)
graph_builder.add_node("executor_node", executor_node)
graph_builder.add_node("approval_node", approval_node)
graph_builder.add_node("human_review_node", human_review_node)

graph_builder.add_edge(START, "orchestrator_node")


# The orchestrator may refuse a task outright (e.g. a read-only system asked
# to delete data). In that case it returns no candidate_agents and a
# failure_reason — there is nothing to plan, so we route straight to END
# instead of handing an empty plan to the planner.
def route_after_orchestrator(state: AgentState) -> Literal["planner_node", "__end__"]:
    if state.get("failure_reason") and not state.get("candidate_agents"):
        return END          # refusal path — skip planner entirely
    return "planner_node"   # normal path


graph_builder.add_conditional_edges(
    "orchestrator_node",
    route_after_orchestrator,
    {"planner_node": "planner_node", END: END},
)
# planner_node routes to executor_node (or END) itself via Command,
# so no static edge here — a static edge would fight its goto.

checkpointer = MemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    import sys
    import uuid

    task = " ".join(sys.argv[1:]) or input("Task: ").strip()

    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }
    result = graph.invoke(
        {
            "task": task,
            "messages": []
        },
        config=config,
    )
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print("HIL pause:", payload)

        approval = input("Enter True or False to approve or disapprove: ").strip().lower() == "true"
        if approval:
            human_decision = {"approved": True}
        else:
            feedback = input("Feedback (why, and what to fix): ").strip()
            human_decision = {"approved": False, "feedback": feedback or "Rejected by human reviewer."}

        result = graph.invoke(Command(resume=human_decision), config=config)

    print(result)