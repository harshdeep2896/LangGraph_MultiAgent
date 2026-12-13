from langchain_openai import ChatOpenAI

from .base import BaseAgent

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


class WriterAgent(BaseAgent):
    def run(self, state: dict) -> dict:
        research = state.get("research_output")

        # Artifacts from earlier steps, so a follow-up question about existing
        # code can be answered from the code itself rather than only from
        # whatever research_agent happened to find.
        artifacts = ""
        if state.get("generated_code"):
            artifacts += f"\n\nCode produced earlier in this session:\n{state['generated_code']}"
        if state.get("execution_result"):
            artifacts += f"\n\nExecution output from that code:\n{state['execution_result']}"

        if not research and not artifacts:
            raise ValueError(
                "writer_agent has nothing to write from — no research_output and no "
                "session artifacts"
            )

        response = llm.invoke(
            [
                (
                    "system",
                    "Write a short, clear answer to the user's task using the material "
                    "below. Answer the question directly — do not restate the research "
                    "bullets verbatim. If session artifacts are provided, ground the "
                    "answer in what they actually contain. Say plainly if the material "
                    "doesn't cover part of the question rather than guessing.",
                ),
                (
                    "user",
                    f"Task: {state['task']}\n\n"
                    f"Research findings:\n{research or 'None provided'}"
                    f"{artifacts}",
                ),
            ]
        )
        return {"draft": response.content}