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

        has_source_material = bool(research or artifacts)

        conversation = ""
        for message in state.get("conversation_history") or []:
            role = message.get("role", "")
            content = message.get("content", "")
            if role == "user":
                conversation += f"\nUser: {content}"
            elif role == "assistant":
                conversation += f"\nAssistant: {content}"

        response = llm.invoke(
            [
                (
                    "system",
                    ("Write a short, clear answer to the user's task. Use the conversation "
                     "history for questions about the user's identity or earlier messages. "
                     "If source material is provided, answer from it and do not restate it verbatim. For "
                     "simple greetings or introductions, reply directly and naturally. "
                     "If session artifacts are provided, ground the answer in what they "
                     "actually contain. Say plainly if the material doesn't cover part "
                     "of the question rather than guessing."),
                ),
                (
                    "user",
                    f"Conversation history:{conversation or ' No prior messages'}\n\n"
                    f"Current task: {state['task']}\n\n"
                    f"Source material available: {'yes' if has_source_material else 'no'}\n"
                    f"Research findings:\n{research or 'None provided'}"
                    f"{artifacts}",
                ),
            ]
        )
        return {"draft": response.content}