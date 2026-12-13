"""
artist_agent — turns sql_agent's structured rows into a chart.
 
Runs only after sql_agent (the orchestrator force-in rule guarantees this).
It does NOT touch the database. It reads state["sql_rows"], asks the LLM to
choose a ChartSpec (type + columns + reason), validates that choice against the
actual columns, builds a Plotly figure, and returns it as JSON so state stays
serialisable for the checkpointer and human_review_node.
 
Returns partial AgentState:
  chart_json  — plotly fig.to_json() string
  chart_spec  — the chosen ChartSpec as a dict (for the review panel)
"""
import os

import pandas as pd
import plotly.express as px
from dotenv import load_dotenv
 
load_dotenv()
 
from langchain_openai import ChatOpenAI
 
from output_schema import ChartSpec
 
from .base import BaseAgent

# How many sample rows the LLM sees when choosing a chart. Enough to judge
# shape and value ranges without blowing up the prompt on a 100-row result.
SAMPLE_ROWS_FOR_LLM = 5

SELECTION_PROMPT = """You are a data visualisation expert. Given the result of a database query, \
choose the single most meaningful chart to represent it.
 
Task the data answers:
{task}
 
Columns and their types:
{columns}
 
First {n} rows:
{sample}
 
Choose the chart type and the two columns that best communicate the answer to the task.
Follow the field guidance exactly. x_column and y_column MUST be chosen from the columns \
listed above — do not invent names."""

def _dtype_summary(df: pd.DataFrame) -> str:
    return "\n".join(f"- {col}: {dtype}" for col, dtype in df.dtypes.items())

def _build_figure(df: pd.DataFrame, spec: ChartSpec):
    x, y, title = spec.x_column, spec.y_column, spec.title
    if spec.chart_type == "line":
        return px.line(df, x=x, y=y, title=title, markers=True)
    if spec.chart_type == "bar":
        return px.bar(df, x=x, y=y, title=title)
    if spec.chart_type == "scatter":
        return px.scatter(df, x=x, y=y, title=title)
    if spec.chart_type == "pie":
        # pie maps category→names, measure→values (not x/y)
        return px.pie(df, names=x, values=y, title=title)
    raise ValueError(f"Unsupported chart_type: {spec.chart_type}")

class ArtistAgent(BaseAgent):
    def run(self, state: dict) ->dict:
        rows = state.get("sql_rows")
        columns = state.get("sql_columns") or []

        # Hard dependency on sql_agent. Empty result set is not chartable either.
        if not rows:
            raise ValueError(
                "artist_agent has no sql_rows to plot. It must run after a "
                "successful sql_agent step that returned data."
            )

        df = pd.DataFrame(rows)

        llm = ChatOpenAI(model=os.getenv("MINI_MODEL", "gpt-4o-mini"), temperature=0)

        selector = llm.with_structured_output(ChartSpec)

        spec: ChartSpec = selector.invoke(
            SELECTION_PROMPT.format(
                task=state["task"],
                columns=_dtype_summary(df),
                n=min(SAMPLE_ROWS_FOR_LLM, len(df)),
                sample=df.head(SAMPLE_ROWS_FOR_LLM).to_string(index=False),
            )
        )

        # Guardrail: the LLM can still name a column that isn't there.
        # Fail into replan rather than crash on a KeyError inside plotly.
        for axis, col in (("x_column", spec.x_column), ("y_column", spec.y_column)):
            if col not in df.columns:
                raise ValueError(
                    f"artist_agent chose {axis}={col!r}, which is not in the "
                    f"result columns {list(df.columns)}."
                )

        fig = _build_figure(df, spec)

        return {
            "chart_json": fig.to_json(),
            "chart_spec": spec.model_dump(),
        }
