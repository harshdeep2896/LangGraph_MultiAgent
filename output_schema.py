from typing import Literal

from pydantic import BaseModel, Field


class AgentSelection(BaseModel):
    selected_agents: list[str] = Field(
        description="Names of agents (from the provided list only) relevant to completing this task."
    )


class TaskClassification(BaseModel):
    route: Literal["direct", "planned"] = Field(
        description="Use direct for greetings or simple general-knowledge/conversation questions that one writer can answer without tools. Use planned for tasks needing research, database queries, code, charts, artifacts, approval, or multiple agents."
    )
    reason: str = Field(description="Brief reason for the routing decision.")


class PlannedStep(BaseModel):
    description: str = Field(description="What this step should accomplish.")
    agent_name: str = Field(description="Must be one of the candidate agent names provided.")


class Plan(BaseModel):
    steps: list[PlannedStep]


class CorrectedStep(BaseModel):
    description: str = Field(description="Revised instruction for this step, addressing the error.")
    agent_name: str = Field(
        description="Agent to run this step. May differ from the original if a different agent is better suited."
    )


class GeneratedCode(BaseModel):
    code: str = Field(description="Complete, runnable Python source code. No markdown fences, no commentary.")


class Evaluation(BaseModel):
    passed: bool = Field(description="Whether the execution output satisfies the task requirements.")
    feedback: str = Field(description="If not passed, specific, actionable feedback on what to fix.")


class ApproachProposal(BaseModel):
    requirements: str = Field(description="Restated understanding of the task's requirements and goals.")
    approach: str = Field(description="The proposed approach/algorithm/design to solve it.")
    libraries: str = Field(
        description="Libraries, frameworks, or dependencies to use, with specific versions where relevant."
    )
    rationale: str = Field(description="Why this is a good approach, referencing best-practices notes if provided.")


class TaskContinuity(BaseModel):
    is_continuation: bool = Field(
        description="True if the new task is a follow-up/continuation of the prior conversation in this "
        "session (refers to 'that code', 'the previous result', asks to modify/extend/add to it). "
        "False if it is a new, unrelated task."
    )

class ChartSpec(BaseModel):
    chart_type: Literal["bar", "line", "pie", "scatter"] = Field(
        description="Chart type. Use 'line' for trends over time, 'bar' for comparing categories "
        "or rankings, 'pie' only when parts sum to a whole and there are 6 or fewer slices, "
        "'scatter' for relationships between two numeric columns."
    )
    x_column: str = Field(
        description="Column for the x-axis. Must be one of the provided column names. "
        "Usually the categorical or time/date column."
    )
    y_column: str = Field(
        description="Column for the y-axis. Must be one of the provided column names. "
        "Usually the numeric/measure column being visualised."
    )
    title: str = Field(description="Short, descriptive chart title derived from the task.")
    reason: str = Field(
        description="One sentence: why this chart type and these columns best answer the task."
    )
