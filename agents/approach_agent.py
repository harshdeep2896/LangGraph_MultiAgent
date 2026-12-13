from langchain_openai import ChatOpenAI

from output_schema import ApproachProposal

from .base import BaseAgent

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


class ApproachAgent(BaseAgent):
    def run(self, state: dict) -> dict:
        idx = state.get("current_step_index", 0)
        plan = state.get("plan") or []
        instruction = plan[idx]["description"] if idx < len(plan) else state["task"]
        best_practices = state.get("research_output")

        proposal: ApproachProposal = llm.with_structured_output(ApproachProposal).invoke(
            [
                (
                    "system",
                    "Propose an approach to solve the given coding task before any code is "
                    "written. Reference the best-practices/research notes below if provided. "
                    "Constraint: the code will run in a sandbox that executes like a Jupyter "
                    "notebook cell — no display server, no stdin, no command-line arguments. "
                    "So never propose a desktop GUI (tkinter, PyQt, PySide, wx, pygame windows) "
                    "and never propose an interactive input()-driven CLI, since neither can "
                    "run there. For anything the task frames as an 'app' or 'interface', "
                    "propose implementing the core logic as functions/classes, verified by "
                    "calling them directly with example inputs — or a small web app (e.g. "
                    "Flask) tested via test calls rather than a live terminal session.",
                ),
                (
                    "user",
                    f"Task: {state['task']}\n\nStep instruction: {instruction}\n\n"
                    f"Research notes:\n{best_practices or 'None provided'}",
                ),
            ]
        )

        formatted = (
            f"Requirements:\n{proposal.requirements}\n\n"
            f"Proposed approach:\n{proposal.approach}\n\n"
            f"Libraries/versions:\n{proposal.libraries}\n\n"
            f"Rationale:\n{proposal.rationale}"
        )
        return {"proposed_approach": formatted}