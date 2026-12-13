"""
Database connection module.
 
Uses SQLDatabase from langchain_community as the single wrapper around the database.
SQLDatabase internally uses SQLAlchemy, so:
  - No hardcoded SQL for schema introspection
  - Fully dialect-aware (PostgreSQL, MySQL, SQLite, etc.)
  - All schema/table queries are generated automatically based on db.dialect
 
Key SQLDatabase methods used across tools:
  db.dialect                          → e.g. "postgresql"
  db.get_usable_table_names()         → list of table names
  db.get_table_info([tables])         → schema + sample rows (raises on failure)
  db.get_table_info_no_throw([tables])→ same, returns error string instead of raising
  db.run(sql)                         → execute SQL, returns string (raises on failure)
  db.run_no_throw(sql)                → same, returns error string instead of raising
"""
import os
import logging
from langchain_community.utilities import SQLDatabase
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_db_instance: SQLDatabase | None = None

def get_db() -> SQLDatabase:
    """
    Returns a singleton SQLDatabase instance.
    Builds the URI from environment variables and connects via SQLAlchemy.
    Raises RuntimeError with a clear message if connection fails.
    """
    global _db_instance
    
    if _db_instance is not None:
        return _db_instance
    
    uri = os.getenv("DB_URL")
    
    try:
        _db_instance = SQLDatabase.from_uri(
            uri,
            sample_rows_in_table_info=3, # appended to schema for LLM context
            indexes_in_table_info=True,  # include index info for query planning
        )
        
        logger.info(
            f"Connected to {_db_instance.dialect} database. "
            f"Tables: {_db_instance.get_usable_table_names()}"
        )
        return _db_instance
    except Exception as e:
        raise RuntimeError(f"Failed to connect to database: {e}")
    
def reset_db():
    """Force reconnect on next get_db() call. Useful after connection failures."""
    global _db_instance
    _db_instance = None
