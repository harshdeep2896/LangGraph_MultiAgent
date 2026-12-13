from langchain_openai import ChatOpenAI

from output_schema import Evaluation

from .base import BaseAgent

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


class EvaluatorAgent(BaseAgent):
    def run(self, state: dict) -> dict:
        best_practices = state.get("research_output")
        approved_approach = state.get("proposed_approach")

        result: Evaluation = llm.with_structured_output(Evaluation).invoke(
            [
                (
                    "system",
                    "Judge whether the code and its execution output satisfy the task. "
                    "Also check the code against the best-practices/syntax reference notes "
                    "provided, if any (e.g. deprecated syntax, non-idiomatic patterns for "
                    "the language/library version). If an approved approach is provided, "
                    "also verify the code actually followed it — same libraries, same "
                    "versions, same design — and fail it if it diverged without good reason. "
                    "Important: the execution environment cannot accept live interactive "
                    "input (no stdin) and has no display. Do NOT fail code for lacking a "
                    "live input() loop or a GUI window — that's an environment constraint, "
                    "not a defect. Correct behavior is demonstrated via example function "
                    "calls with printed results; judge correctness from those, not from "
                    "whether the interaction style is 'interactive enough'. "
                    "Judge only what the code controls. Network errors, 404s from "
                    "third-party endpoints, missing API keys, rate limits and paywalled "
                    "data are environment limits, not code defects — if the code handles "
                    "them gracefully, do not fail it for them. Do not fail code merely "
                    "because you suspect a service or URL is outdated; fail only on "
                    "concrete evidence in the execution output. If your objection is one "
                    "the code already addressed, pass it. "
                    "Be strict but fair — if requirements are met, pass it.",
                ),
                (
                    "user",
                    f"Task: {state['task']}\n\n"
                    f"Code:\n{state.get('generated_code')}\n\n"
                    f"Execution output:\n{state.get('execution_result')}\n\n"
                    f"Best-practices/syntax reference notes:\n{best_practices or 'None provided'}\n\n"
                    f"Approved approach:\n{approved_approach or 'None provided'}",
                ),
            ]
        )

        if not result.passed:
            # Raising here funnels into executor_node's except -> planner_node
            # replan path, same as any other step failure.
            raise ValueError(result.feedback)

        return {}
