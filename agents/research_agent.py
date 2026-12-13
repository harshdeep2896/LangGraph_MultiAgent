# from langchain_openai import ChatOpenAI

# from agents.base import BaseAgent

# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# class ResearchAgent(BaseAgent):
#     def run(self, state: dict) -> dict:
#         response = llm.invoke(
#             [
#                 ("system", "Summarize what you know about the topic in 3-4 concise bullet points."),
#                 ("user", state["task"]),
#             ]
#         )
#         return {"research_output": response.content}
import os

from langchain_openai import ChatOpenAI
from tavily import TavilyClient

from .base import BaseAgent

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

# Tavily queries have to stay short and keyword-like. Anything longer than
# this is a step description that has swallowed too much context to search
# usefully, so fall back to the raw task instead.
MAX_QUERY_CHARS = 380


class ResearchAgent(BaseAgent):
    def run(self, state: dict) -> dict:
        idx = state.get("current_step_index", 0)
        plan = state.get("plan") or []
        query = plan[idx]["description"] if idx < len(plan) else state["task"]

        if len(query) > MAX_QUERY_CHARS:
            query = state["task"][:MAX_QUERY_CHARS]

        # Artifacts from earlier steps in this session. A follow-up question
        # like "what packages does this need?" is unanswerable from web search
        # alone — the answer is in the code, not on the internet. The search
        # results supplement it; they don't replace it.
        artifacts = ""
        if state.get("generated_code"):
            artifacts += f"\n\nCode produced earlier in this session:\n{state['generated_code']}"
        if state.get("proposed_approach"):
            artifacts += f"\n\nApproach agreed earlier in this session:\n{state['proposed_approach']}"
        if state.get("execution_result"):
            artifacts += f"\n\nExecution output from that code:\n{state['execution_result']}"

        try:
            search = tavily_client.search(query=query, max_results=5)
            context = "\n\n".join(
                f"{r['title']}: {r['content']}" for r in search.get("results", [])
            )
        except Exception as e:  # noqa: BLE001 — search is supplementary, not required
            context = f"(web search unavailable: {e})"

        response = llm.invoke(
            [
                (
                    "system",
                    "Answer the topic below in 3-4 concise bullet points. "
                    "If session artifacts (code, approach, execution output) are "
                    "provided, they are the primary source — read them and answer "
                    "from what they actually contain, e.g. list the exact third-party "
                    "imports if asked what needs installing. Use the web search "
                    "results only to supplement or verify (current versions, install "
                    "commands, known issues). If the search results are irrelevant to "
                    "the topic, ignore them rather than padding the answer with them.",
                ),
                (
                    "user",
                    f"Overall task: {state['task']}\n\n"
                    f"Topic for this step: {query}"
                    f"{artifacts}\n\n"
                    f"Web search results:\n{context}",
                ),
            ]
        )
        return {"research_output": response.content}