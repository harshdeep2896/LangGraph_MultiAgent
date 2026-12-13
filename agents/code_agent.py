from langchain_openai import ChatOpenAI

from output_schema import GeneratedCode

from .base import BaseAgent

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


class CodeAgent(BaseAgent):
    def run(self, state: dict) -> dict:
        idx = state.get("current_step_index", 0)
        plan = state.get("plan") or []
        instruction = plan[idx]["description"] if idx < len(plan) else state["task"]
        approach = state.get("proposed_approach")

        user_msg = f"Task: {state['task']}\n\nStep instruction: {instruction}"
        if approach:
            user_msg += f"\n\nApproved approach (follow this — libraries, versions, design):\n{approach}"

        # On a rewind (evaluator/sandbox failure sent us back here), the model
        # must see what it wrote last time and what happened when it ran.
        # Without this it regenerates near-identical code at temperature=0 and
        # the plan loops until the retry cap.
        prev_code = state.get("generated_code")
        prev_output = state.get("execution_result")
        retrying = bool(state.get("step_retry_counts"))

        if prev_code and retrying:
            user_msg += (
                "\n\nYour PREVIOUS attempt failed review. Do NOT re-emit it with cosmetic "
                "changes — change the actual endpoint/logic that caused the failure."
                f"\n\nPrevious code:\n{prev_code}"
                f"\n\nIts execution output:\n{prev_output}"
            )
        elif prev_code:
            user_msg += (
                f"\n\nExisting code from an earlier related task (build on it):\n{prev_code}"
            )

        result: GeneratedCode = llm.with_structured_output(GeneratedCode).invoke(
            [
                (
                    "system",
                    "Write complete, runnable Python code for the given task. "
                    "Print any results needed to verify it works (use print(), not "
                    "just return values, since output is captured from stdout). "
                    "The execution environment runs code like a Jupyter notebook cell "
                    "(no display server, no stdin, no command-line arguments) — so: "
                    "never use GUI frameworks that need a display (tkinter, PyQt, PySide, "
                    "wx, pygame windows) and no pyvirtualdisplay/Xvfb workaround either; "
                    "never call input()/raw_input() or anything that reads stdin; never "
                    "rely on argparse or sys.argv for required arguments, since none are "
                    "passed and the script will just exit. For anything the task frames as "
                    "an 'app' or 'interface', implement the core logic as functions, then "
                    "demonstrate correctness by calling those functions directly with a few "
                    "hardcoded example inputs and printing the results — that IS the test, "
                    "not a placeholder for one. If a live interactive interface is genuinely "
                    "needed later, that's a separate concern from what gets tested here. "
                    "If an approved approach is provided, implement exactly that — "
                    "same libraries, same versions, same design — except override its "
                    "choice if it specifies a GUI framework or interactive input, per the "
                    "constraints above.",
                ),
                ("user", user_msg),
            ]
        )
        return {"generated_code": result.code}