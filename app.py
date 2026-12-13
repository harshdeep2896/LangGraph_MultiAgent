import html
import logging
import uuid

import plotly.io as pio

import streamlit as st
from langgraph.types import Command

from graph import graph

st.set_page_config(page_title="Multi-Agent Orchestrator", page_icon="◆", layout="wide")

# ---------------- session state ----------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "result" not in st.session_state:
    st.session_state.result = None
if "logs" not in st.session_state:
    st.session_state.logs = []
if "history" not in st.session_state:
    st.session_state.history = []   # [{"task": str, "result": dict}]
if "log_handler_attached" not in st.session_state:

    class ListHandler(logging.Handler):
        def emit(self, record):
            st.session_state.logs.append(self.format(record))

    handler = ListHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S"))
    node_logger = logging.getLogger("node")
    node_logger.addHandler(handler)
    node_logger.setLevel(logging.INFO)
    st.session_state.log_handler_attached = True

# ---------------- design tokens + global css ----------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #0a0b0d;
  --surface: #131418;
  --surface-2: #1a1c22;
  --border: #24262e;
  --text: #e8e9ec;
  --muted: #8b8f9a;
  --accent: #7c6cff;
  --accent-2: #9d8cff;
  --success: #34d399;
  --error: #f87171;
  --radius: 14px;
}

html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
code, pre { font-family: 'JetBrains Mono', monospace !important; }

.stApp { background: var(--bg); }
section[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }

h1, h2, h3 { color: var(--text); font-weight: 600; letter-spacing: -0.01em; }
.stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span, .stMarkdown strong,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p {
  color: var(--text) !important;
}

.hero { padding: 4px 0 20px 0; border-bottom: 1px solid var(--border); margin-bottom: 24px; }
.hero-title { font-size: 26px; font-weight: 700; color: var(--text); margin: 0; }
.hero-sub { color: var(--muted); font-size: 14px; margin-top: 4px; }

.step-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 3px solid var(--muted);
  border-radius: var(--radius);
  padding: 14px 18px;
  margin-bottom: 10px;
}
.step-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; }
.badge {
  font-size: 11px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
  text-transform: uppercase; letter-spacing: 0.04em;
}
.step-status { font-size: 12px; color: var(--muted); font-weight: 500; }
.step-desc { font-size: 14px; color: var(--text); line-height: 1.5; }

.approval-card {
  background: linear-gradient(180deg, var(--surface-2), var(--surface));
  border: 1px solid var(--accent);
  border-radius: var(--radius);
  padding: 20px 22px;
  margin-bottom: 16px;
}
.approval-label {
  font-size: 12px; font-weight: 700; color: var(--accent-2);
  text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 10px;
}

.log-line { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: var(--muted); padding: 2px 0; }
</style>
""",
    unsafe_allow_html=True,
)

# key-scoped styling for native widgets (the modern approach: .st-key-<key>)
st.markdown(
    """
<style>
.st-key-run-btn button {
  background: var(--accent) !important; color: white !important; border: none !important;
  border-radius: 10px !important; font-weight: 600 !important; padding: 10px 0 !important;
}
.st-key-approve-btn button {
  background: var(--success) !important; color: #06251a !important; border: none !important;
  border-radius: 10px !important; font-weight: 600 !important;
}
.st-key-approve-btn button:disabled {
  background: var(--surface-2) !important; color: var(--muted) !important;
  opacity: 1 !important; cursor: not-allowed !important;
}
.st-key-reject-btn button {
  background: transparent !important; color: var(--error) !important;
  border: 1px solid var(--error) !important; border-radius: 10px !important; font-weight: 600 !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------- helpers ----------------
STATUS_COLOR = {"done": "var(--success)", "failed": "var(--error)", "pending": "var(--muted)"}
STATUS_ICON = {"done": "✓", "failed": "✕", "pending": "○"}


def render_step(step: dict) -> None:
    color = STATUS_COLOR.get(step["status"], "var(--muted)")
    icon = STATUS_ICON.get(step["status"], "○")
    st.markdown(
        f"""
    <div class="step-card" style="border-left-color: {color};">
      <div class="step-head">
        <span class="badge" style="background: {color}22; color: {color};">{html.escape(step['agent_name'])}</span>
        <span class="step-status">{icon} {step['status']}</span>
      </div>
      <div class="step-desc">{html.escape(step['description'])}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def run_graph(task: str) -> None:
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    prior_messages = []
    for entry in st.session_state.history:
        prior_messages.append(("user", entry["task"]))
        result = entry.get("result") or {}
        final_answer = result.get("draft") or result.get("sql_answer") or result.get("execution_result")
        if final_answer:
            prior_messages.append(("assistant", str(final_answer)))

    with st.spinner("Running..."):
        result = graph.invoke(
            {
                "task": task,
                "messages": [],
                "conversation_history": [
                    {"role": role, "content": content}
                    for role, content in prior_messages
                ],
            },
            config=config,
        )
    st.session_state.history.append({"task": task, "result": result})


def resume_graph(decision: dict) -> None:
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.spinner("Resuming..."):
        result = graph.invoke(Command(resume=decision), config=config)
    if st.session_state.history:
        st.session_state.history[-1]["result"] = result
    else:
        st.session_state.history.append({"task": "(resumed)", "result": result})


def render_result(result: dict, is_active: bool) -> None:
    """Render one task's result. Approval UI only shows for the active (newest) task."""
    plan = result.get("plan") or []
    if plan:
        st.caption("Plan")
        for step in plan:
            render_step(step)

    # Pending approval — only the active task can be mid-interrupt.
    if is_active and "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        st.markdown('<div class="approval-card">', unsafe_allow_html=True)
        st.markdown('<div class="approval-label">Approval needed</div>', unsafe_allow_html=True)
        st.write(payload.get("question", "Approve?"))
        if payload.get("research_output"):
            st.markdown(payload["research_output"])
        if payload.get("draft"):
            st.markdown(payload["draft"])
        if payload.get("proposed_approach"):
            st.markdown(payload["proposed_approach"])
        if payload.get("generated_code"):
            st.code(payload["generated_code"], language="python")
        if payload.get("execution_result"):
            st.caption("Execution output")
            st.code(payload["execution_result"])
        if payload.get("sql_answer"):
            st.markdown(payload["sql_answer"])
        if payload.get("sql_query"):
            st.caption("SQL")
            st.code(payload["sql_query"], language="sql")
        if payload.get("sql_rows"):
            st.dataframe(payload["sql_rows"], use_container_width=True)
        if payload.get("chart_json"):
            st.plotly_chart(pio.from_json(payload["chart_json"]), use_container_width=True, key="chart_review")
        if payload.get("output"):
            st.code(str(payload["output"]))

        feedback = st.text_input("Feedback (only applies on Reject)", key="feedback-input")
        has_feedback = bool(feedback.strip())
        if has_feedback:
            st.warning("Feedback won't be used unless you click Reject. Clear it first if you meant to Approve as-is.")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Approve", key="approve-btn", use_container_width=True, disabled=has_feedback):
                resume_graph({"approved": True})
                st.rerun()
        with c2:
            if st.button("Reject", key="reject-btn", use_container_width=True):
                resume_graph({"approved": False, "feedback": feedback or "Rejected by human reviewer."})
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    # Completed result.
    if result.get("failure_reason"):
        st.error(result["failure_reason"])

    plan_agents = {step["agent_name"] for step in plan}
    if "research_agent" in plan_agents and result.get("research_output"):
        st.subheader("Research")
        st.markdown(result["research_output"])
    if "writer_agent" in plan_agents and result.get("draft"):
        st.subheader("Final draft")
        st.markdown(result["draft"])
    if "approach_agent" in plan_agents and result.get("proposed_approach"):
        st.subheader("Approach")
        st.markdown(result["proposed_approach"])
    if "code_agent" in plan_agents and result.get("generated_code"):
        st.subheader("Generated code")
        st.code(result["generated_code"], language="python")
    if "sandbox_agent" in plan_agents and result.get("execution_result"):
        st.subheader("Execution output")
        st.code(result["execution_result"])
    if "sql_agent" in plan_agents and result.get("sql_answer"):
        st.subheader("Answer")
        st.markdown(result["sql_answer"])
        if result.get("sql_query"):
            st.caption("SQL")
            st.code(result["sql_query"], language="sql")
        if result.get("sql_rows"):
            st.dataframe(result["sql_rows"], use_container_width=True)
    if "artist_agent" in plan_agents and result.get("chart_json"):
        st.subheader("Chart")
        st.plotly_chart(pio.from_json(result["chart_json"]), use_container_width=True,
                        key=f"chart_final_{id(result)}")


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:18px;">◆ Orchestrator</div>', unsafe_allow_html=True)
    st.caption("LangGraph · registry-driven multi-agent")
    st.divider()

    task = st.text_area(
        "Task",
        placeholder="e.g. Write a Python function that reverses a linked list, test it",
        height=100,
    )
    run_clicked = st.button("Run", key="run-btn", use_container_width=True)

    st.divider()
    if st.button("New session", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.session_state.logs = []
        st.rerun()

    st.caption(f"Thread: `{st.session_state.thread_id[:8]}`")

# ---------------- main ----------------
st.markdown(
    """
<div class="hero">
  <div class="hero-title">Multi-Agent Orchestrator</div>
  <div class="hero-sub">Orchestrator → Planner → Executor, with human-in-the-loop approval and replan on failure</div>
</div>
""",
    unsafe_allow_html=True,
)

if run_clicked and task.strip():
    st.session_state.logs = []
    run_graph(task.strip())

history = st.session_state.history

if not history:
    st.info("Enter a task in the sidebar and hit Run to start.")
else:
    col_chat, col_results = st.columns([1, 2])

    # ---- Chat window: every task this session, oldest first ----
    with col_chat:
        st.subheader("Conversation")
        with st.container(height=620):
            for i, entry in enumerate(history):
                with st.chat_message("user"):
                    st.markdown(entry["task"])
                res = entry["result"]
                # one-line assistant summary per turn
                if "__interrupt__" in res and i == len(history) - 1:
                    summary = "⏳ Awaiting your approval…"
                elif res.get("failure_reason"):
                    summary = f"⚠️ {res['failure_reason']}"
                else:
                    summary = (
                        res.get("sql_answer")
                        or res.get("draft")
                        or res.get("research_output")
                        or ("✓ Code generated." if res.get("generated_code") else None)
                        or "Done."
                    )
                with st.chat_message("assistant"):
                    st.markdown(summary)

    # ---- Results window: one tab per task, newest first so the latest is open ----
    with col_results:
        st.subheader("Results")
        last = len(history) - 1
        order = list(range(last, -1, -1))          # newest → oldest
        labels = [f"Task {i + 1}" for i in order]
        tabs = st.tabs(labels)
        for tab, i in zip(tabs, order):
            with tab:
                st.caption(history[i]["task"])
                with st.container(height=560):
                    render_result(history[i]["result"], is_active=(i == last))

    with st.expander("Execution trace (latest run)", expanded=False):
        for line in st.session_state.logs:
            st.markdown(f'<div class="log-line">{html.escape(line)}</div>', unsafe_allow_html=True)
            