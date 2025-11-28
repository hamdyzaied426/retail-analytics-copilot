# `agent/tools` – SQLite utilities

This folder contains the low-level utilities that talk to the SQLite database used by the Retail Analytics Copilot.

At the moment there is a single core module:

- `sqlite_tool.py` – a small wrapper around `sqlite3` that:
  - validates the database path,
  - opens and closes connections safely,
  - executes SQL queries and returns structured results,
  - exposes a compact textual description of the schema (tables and columns).

---

## File: `sqlite_tool.py`

### High-level purpose

`sqlite_tool.py` centralizes all direct interaction with the SQLite database.  
Instead of letting the rest of the code call `sqlite3` directly, everything goes through a small, well-typed interface so that:

- error handling is consistent,
- the agent can log and inspect which tables are used,
- the schema can be summarized for the LLM.

### Imports

```python
import sqlite3
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass
```

- `sqlite3`: the standard Python driver for SQLite.
- `Path`: convenient filesystem handling for the database file.
- `Any`, `Optional`: type hints for more readable code.
- `dataclass`: used to define a light-weight result container.

---

### Dataclass: `QueryResult`

```python
@dataclass
class QueryResult:
    """Result of a SQL query execution."""
    columns: list[str]
    rows: list[tuple]
    error: Optional[str] = None
    tables_used: list[str] = None

    def __post_init__(self):
        ...
```

**Role:**

- Encapsulates everything we might want to know about a query:
  - `columns`: column names returned by the query (may be empty for queries like `INSERT`).
  - `rows`: list of result records as tuples.
  - `error`: a human‑readable error message if execution failed, otherwise `None`.
  - `tables_used`: optional list of table names the tool detected from the SQL string.

**`__post_init__`:**

The `__post_init__` method is called automatically after the dataclass is constructed.  
Typical responsibilities (based on how it is used in the project):

- ensure `rows` is always a list (even if `None` is passed),
- normalize `tables_used` to a list (e.g., `[]` instead of `None`),
- keep the object safe to log/serialize.

---

### Class: `SQLiteTool`

This is the main utility class that the agent code uses.

A simplified outline:

```python
class SQLiteTool:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

    def _get_connection(self) -> sqlite3.Connection:
        """Open a new SQLite connection for the configured database."""
        return sqlite3.connect(self.db_path)

    def run_query(self, sql: str) -> QueryResult:
        """Execute a SQL query and return a QueryResult."""
        ...

    def get_compact_schema(self) -> str:
        """Return a compact description of all tables and columns."""
        ...
```

#### `__init__(self, db_path: str)`

- Converts the incoming `db_path` to a `Path`.
- Checks `db_path.exists()` and raises `FileNotFoundError` if the database file is missing.
- This is what caused errors when the notebook pointed at the wrong location – it is deliberate safety.

#### `_get_connection(self)`

- Opens a new SQLite connection using `sqlite3.connect(self.db_path)`.
- By centralizing connection creation here, all higher‑level methods can call it and not worry about the low-level details.

Typical pattern inside the methods:

```python
conn = self._get_connection()
try:
    cursor = conn.cursor()
    # execute SQL here
finally:
    conn.close()
```

So that connections are always closed, even if an exception happens.

---

#### `run_query(self, sql: str) -> QueryResult`

The core execution method. The logic flows roughly like this:

1. Open a connection using `_get_connection`.
2. Create a cursor and execute the provided SQL string.
3. Collect column names:

   ```python
   columns = [desc[0] for desc in cursor.description] if cursor.description else []
   ```

4. Fetch rows and normalize them as tuples:

   ```python
   rows = cursor.fetchall()
   rows = [tuple(row) for row in rows]
   ```

5. Optionally, try to infer which tables are used from the SQL text (e.g., by searching for `FROM` / `JOIN`) and store them in `tables_used`.
6. Wrap everything into a `QueryResult` instance.
7. If an exception is raised by `cursor.execute`, catch it and instead return a `QueryResult` where:
   - `columns` and `rows` are empty,
   - `error` holds the exception message.

This is the method that higher-level code uses inside the agent when it wants to actually run a query.

---

#### `get_compact_schema(self) -> str`

Near the bottom of the file there is logic similar to:

```python
cursor = conn.cursor()
cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
tables = [row[0] for row in cursor.fetchall()]

schema_parts = []
for table in tables:
    cursor.execute(f"PRAGMA table_info(\"{table}\")")
    columns = cursor.fetchall()
    col_names = [f"{col[1]}({col[2] or 'TEXT'})" for col in columns]
    schema_parts.append(f"{table}({', '.join(col_names)})")

return "\n".join(schema_parts)
```

This builds a **one‑line summary per table**, with each line of the form:

```text
TableName(col1(TYPE), col2(TYPE), ...)
```

The agent later passes this compact schema to the LLM so it can see:

- which tables exist,
- what columns each table has,
- the types (when available).

This keeps prompts small and readable instead of dumping the raw `CREATE TABLE` statements.

---

## How `SQLiteTool` fits into the project

- The hybrid agent uses `SQLiteTool` as a dependency when it wants to execute SQL generated by the NL2SQL component.
- Schema text from `get_compact_schema()` is injected into the DSPy signatures so the model can produce valid SQL over the available tables.
- All database‑related errors are funneled through `QueryResult.error`, which is later used by the repair loop and by the synthesizer to decide whether it should trust or ignore SQL results.

In short:

> `sqlite_tool.py` is the **single source of truth** for talking to SQLite in this project:  
> it validates the DB path, executes queries, exposes the schema, and reports errors in a consistent shape.
