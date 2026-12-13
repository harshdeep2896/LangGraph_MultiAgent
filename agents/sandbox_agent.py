import os
import re

from e2b_code_interpreter import Sandbox

from .base import BaseAgent

MODULE_NOT_FOUND_RE = re.compile(r"No module named ['\"]([\w\.]+)['\"]")


class SandboxAgent(BaseAgent):
    def run(self, state: dict) -> dict:
        code = state.get("generated_code")
        if not code:
            raise ValueError("sandbox_agent requires generated_code to already be set")

        with Sandbox.create(api_key=os.environ["E2B_API_KEY"]) as sandbox:
            execution = sandbox.run_code(code)

            # If it's just a missing package, install it into this disposable
            # sandbox and retry once, rather than failing straight to replan.
            # Safe here in a way it wouldn't be on the host: this environment
            # is torn down when the `with` block exits.
            if execution.error and "ModuleNotFoundError" in execution.error.name:
                match = MODULE_NOT_FOUND_RE.search(execution.error.value or "")
                if match:
                    package = match.group(1).split(".")[0]
                    sandbox.commands.run(f"pip install {package}")
                    execution = sandbox.run_code(code)

            if execution.error:
                raise RuntimeError(
                    f"{execution.error.name}: {execution.error.value}\n{execution.error.traceback}"
                )

            stdout = "\n".join(execution.logs.stdout) if execution.logs else (execution.text or "")
            return {"execution_result": stdout}
