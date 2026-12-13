"""
Custom SQL Tools — built on top of SQLDatabase from langchain_community.
 
SQLDatabase handles all schema introspection using SQLAlchemy under the hood,
so no SQL is hardcoded here. All queries are dialect-aware automatically.
 
Each tool follows a 3-stage production-grade pattern:
  1. Primary attempt   — normal execution path
  2. _no_throw fallback— built-in SQLDatabase fallback that returns error as string
  3. Final error state — structured error message returned to the LLM so it can recover
 
The LLM reads each tool's docstring to decide when and how to call it.
Typical order: list_tables → get_table_schema → get_sample_rows → check_query → run_query
"""

import logging
from langchain_core.tools import tool
from db.connection import get_db, reset_db
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import text

logger = logging.getLogger(__name__)

MAX_ROWS = 100

# Last successful run_query result, kept structured for downstream agents
# (artist_agent needs list[dict], not the formatted string the LLM sees).
_last_result: dict | None = None

# ──────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────
def pop_last_result() -> dict | None:
    """Return and clear the last run_query result. Called by sql_agent.run()."""
    global _last_result
    result, _last_result = _last_result, None
    return result

def _clean(value):
    """Make a DB value JSON/checkpointer-safe."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value

def _format_rows(columns: list[str], rows: list[dict]) -> str:
    header = " | ".join(columns)
    body = "\n".join(" | ".join(str(r[c]) for c in columns) for r in rows)
    return f"{header}\n{body}"

# ──────────────────────────────────────────────────────────────
# Tool 1 — List Tables
# ──────────────────────────────────────────────────────────────
@tool
def list_tables() -> str:
    """
    List all available tables in the database.
    Always call this first before writing any SQL or inspecting schemas.
    No input required. Returns a comma-separated list of table names.
    """
    try:
        db = get_db()
        tables = db.get_usable_table_names()
        if not tables:
            return "No tables found in the database."
        return f"Available tables: {', '.join(tables)}"
    except RuntimeError as e:
        # Stage 2: Connection failure — try reconnecting once
        logger.warning(f"[list_tables] Connection error, attempting reconnect: {e}")
        try:
            reset_db()
            db = get_db()
            tables = db.get_usable_table_names()
            return f"Available tables: {', '.join(tables)}"
        # Stage 3: Final error — return structured message so LLM knows what failed
        except Exception as retry_err:
            logger.error(f"[list_tables] Reconnect failed: {retry_err}")
            return (
                f"Error: Could not list tables after reconnect attempt.\n"
                f"Reason: {retry_err}\n"
                f"Action: Check database connection settings and try again."
            )
    except Exception as e:
        logger.error(f"[list_tables] Unexpected error: {e}")
        return f"Error: Unexpected failure while listing tables.\nReason: {e}"
                
# ──────────────────────────────────────────────────────────────
# Tool 2 — Get Table Schema
# ──────────────────────────────────────────────────────────────
@tool
def get_table_schema(table_names: str) -> str:
    """
    Get the schema (column names, data types, constraints, relationships)
    and sample rows for one or more tables.
    Call this before writing SQL to understand the structure of relevant tables.
 
    Input: comma-separated table names.
    Examples: "orders, customers"  or  "products"
    """
    # Clean and split the input into individual table names
    requested = [t.strip() for t in table_names.split(",") if t.strip()]
    db = get_db()
        
    # Step 1: Validate requested tables against actual table list
    try:
        available_tables = db.get_usable_table_names()
        invalid = [t for t in requested if t not in available_tables]
        if invalid:
            return (
                f"Error: Table(s) not found: {', '.join(invalid)}.\n"
                f"Available tables: {', '.join(available_tables)}.\n"
                f"Tip: Call list_tables() first to confirm table names."
            )
    except Exception as e:
        logger.warning(f"[get_table_schema] Could not validate table names: {e}")
        # Continue anyway — get_table_info will fail with a clear message if invalid
    
    # Stage 2: Primary — get_table_info raises on failure
    try:
        schema_info = db.get_table_info(table_names=requested)
        return schema_info
    except Exception as primary_err:
        logger.warning(
            f"[get_table_schema] get_table_info failed for {requested}: {primary_err}. "
            f"Falling back to get_table_info_no_throw."
        )
        # Stage 3: Fallback — _no_throw returns error string instead of raising
        try:
            fallback_info = db.get_table_info_no_throw(table_names=requested)
            if fallback_info:
                return(
                    f"[Partial schema — some details may be missing due to an earlier error]\n"
                    f"{fallback_info}"
                )
        except Exception:
            pass
        
        # Stage 4: Final error state
        return (
            f"Error: Could not retrieve schema for table(s): {', '.join(requested)}.\n"
            f"Reason: {primary_err}\n"
            f"Action: Verify the table names with list_tables() and retry."
        )

# ─────────────────────────────────────────────────────────────────────
# Tool 3 — Get Sample Rows
# ─────────────────────────────────────────────────────────────────────
@tool
def get_sample_rows(table_names: str) -> str:
    """
    Fetch sample rows from a specific table to understand actual data formats,
    enum values, date patterns, or numeric ranges.
    Use this when the schema alone is not enough to write a correct query.
 
    Input: a single table name.
    Example: "orders"
    """  
    table_name = table_names.strip()
    db = get_db()
    
    # Stage 1: Validate the table exists
    try:
        available_tables = db.get_usable_table_names()
        if table_name not in available_tables:
            return (
                f"Error: Table '{table_name}' not found.\n"
                f"Available tables: {', '.join(available_tables)}.\n"
                f"Tip: Check spelling and call list_tables() to confirm."
            )
    except Exception as e:
        logger.warning(f"[get_sample_rows] Validation step failed: {e}")
 
    # Stage 2: Primary — get_table_info for a single table includes sample rows
    # SQLDatabase automatically includes sample_rows_in_table_info=3 rows (set at init)
    
    try:
        info = db.get_table_info(table_names=[table_name])
        return f"Schema and sample rows for '{table_name}'\n{info}"
    
    except Exception as primary_err:
        logger.warning(
            f"[get_sample_rows] get_table_info failed for '{table_name}: {primary_err}."
            f"Falling back to run_no_throw SELECT."
        )
        # Stage 3: Fallback — run a plain SELECT LIMIT via run_no_throw
        try:
            fallback = db.run_no_throw(
                f'SELECT * FROM "{table_name}" LIMIT 5'
            )
            if fallback and "Error" not in fallback:
                return f"Sample rows from '{table_name}' (fallback):\n{fallback}"
            
        except Exception as e:
            pass
        
        # Stage 4: Final error state
        return (
            f"Error: Could not fetch sample rows from '{table_name}'.\n"
            f"Reason: {primary_err}\n"
            f"Action: Proceed with schema info only, or try a different table."
        )
        
# ─────────────────────────────────────────────────────────────────────
# Tool 4 — Check Query
# ─────────────────────────────────────────────────────────────────────
@tool
def check_query(query: str) -> str:
    """
    Validate a SQL SELECT query before executing it.
    Always call this before run_query to catch syntax errors or wrong column/table names.
    Uses the database's native query planner — no data is read or modified.
 
    Input: a SQL SELECT query string.
    """
    query = query.strip().rstrip(";")
    first = query.lower().split()[0] if query.split() else ""
    if first not in {"select", "with"}:
        return (
             "Error: Only SELECT queries are permitted.\n"
            "Action: Rewrite the query as a SELECT statement."
        )

    db = get_db()
        
    # Stage 1: Primary — run EXPLAIN via db.run (raises on syntax errors)
    try:
        # EXPLAIN is dialect-aware — SQLDatabase uses correct syntax per db.dialect
        db.run(f"EXPLAIN {query}")
        return f"Query is valid ({db.dialect}). Safe to call run_query."
    
    except Exception as primary_err:
        logger.warning(f"[check_query] EXPLAIN failed: {primary_err}")
        
        # Stage 2: Fallback — run_no_throw to get a safe error string
        try:
            error_detail = db.run_no_throw(f"EXPLAIN {query}")
            if error_detail:
                return (
                    f"Query has errors:\n{error_detail}\n"
                    f"Action: Fix the above issues before calling run_query."
                )
        
        except Exception:
            pass
        
        # Stage 3: Final error state
        return (
            f"Query validation failed.\n"
            f"Reason: {primary_err}\n"
            f"Action: Review column names with get_table_schema and rewrite the query."
        )
            
# ─────────────────────────────────────────────────────────────────────
# Tool 5 — Run Query
# ─────────────────────────────────────────────────────────────────────
@tool
def run_query(query: str) -> str:
    """
    Execute a validated SQL SELECT query and return the results.
    Only call this after check_query confirms the query is valid.
    Results are returned as a formatted string.
 
    Input: a valid SQL SELECT query string.
    """
    query = query.strip().rstrip(";")
    
    # Safety: block destructive keywords regardless of what the LLM generates
    blocked = {"insert", "update", "delete", "drop", "truncate",
               "alter", "create", "grant", "revoke"}
    first_word = query.lower().split()[0] if query.split() else ""
    if first_word in blocked:
        return (
            f"Error: '{first_word.upper()}' queries are not permitted.\n"
            f"Only SELECT queries are allowed.\n"
            f"Action: Rewrite as a SELECT query."
        )

    db = get_db()
    global _last_result
    
    # Stage 1: Primary — execute once, keep structured row for downstream agents
    try:
        with db._engine.connect() as conn:
            res = conn.execute(text(query))
            columns = list(res.keys())
            rows = [
                {k: _clean(v) for k, v in r._mapping.items()}
                for r in res.fetchmany(MAX_ROWS)
            ]
        _last_result = {"sql": query, "columns": columns, "rows": rows}
        if not rows:
            return "Query executed successfully but returned 0 rows."
        note = f" (showing first {MAX_ROWS})" if len(rows) == MAX_ROWS else ""
        return f"Query results ({db.dialect}, {len(rows)} rows{note}):\n{_format_rows(columns, rows)}"
    
    except Exception as primary_err:
        logger.warning(
            f"[run_query] db.run failed: {primary_err}. "
            f"Falling back to run_no_throw."
        )
        # Stage 2: Fallback — run_no_throw returns error as string, never raises
        try:
            fallback_result = db.run_no_throw(query, include_columns=True)
            
            if fallback_result and "Error" not in str(fallback_result):
                return (
                    f"[Fallback result — primary execution failed]\n"
                    f"{fallback_result}"
                )
            else:
                return (
                    f"Query execution failed.\n"
                    f"Primary error: {primary_err}\n"
                    f"Fallback error: {fallback_result}\n"
                    f"Action: Call check_query to validate, or rewrite with get_table_schema."
                )
        
        except Exception as fallback_err:
            logger.error(f"[run_query] Both primary and fallback failed: {fallback_err}")
 
        # Stage 3: Final error state — LLM gets structured info to self-correct
        return (
            f"Query execution failed at all stages.\n"
            f"Reason: {primary_err}\n"
            f"Action: Use check_query to diagnose, then rewrite the query.\n"
            f"If the issue persists, call get_table_schema to re-examine column names."
        )
        
# ─────────────────────────────────────────────────────────────────────
# Exported — passed to StateGraph ToolNode in graph.py
# ─────────────────────────────────────────────────────────────────────
SQL_TOOLS = [
    list_tables,
    get_table_schema,
    get_sample_rows,
    check_query,
    run_query
] 
