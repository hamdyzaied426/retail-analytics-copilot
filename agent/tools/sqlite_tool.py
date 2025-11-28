import sqlite3
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass


@dataclass
class QueryResult:
    """Wrap query rows, columns and error state."""
    columns: list[str]
    rows: list[tuple]
    error: Optional[str] = None
    tables_used: list[str] = None

    def __post_init__(self) -> None:
        if self.tables_used is None:
            self.tables_used = []

    @property
    def success(self) -> bool:
        return self.error is None

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def to_dict_list(self) -> list[dict]:
        """Convert rows to list of dicts."""
        return [dict(zip(self.columns, row)) for row in self.rows]


class SQLiteTool:
    """Simple wrapper for SQLite database operations."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

    def _get_connection(self) -> sqlite3.Connection:
        """Create a new connection."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def get_schema(self) -> str:
        """Return full CREATE TABLE statements for all tables."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            tables = [row[0] for row in cursor.fetchall()]

            schema_parts: list[str] = []
            for table in tables:
                cursor.execute(f'PRAGMA table_info("{table}")')
                columns = cursor.fetchall()

                col_defs = []
                for col in columns:
                    col_name = col[1]
                    col_type = col[2] or "TEXT"
                    is_pk = col[5]
                    nullable = "NOT NULL" if col[3] else ""
                    pk = "PRIMARY KEY" if is_pk else ""
                    col_def = f"  {col_name} {col_type} {nullable} {pk}".strip()
                    col_defs.append(col_def)

                create_stmt = f'CREATE TABLE "{table}" (\n' + ",\n".join(col_defs) + "\n);"
                schema_parts.append(create_stmt)

            return "\n\n".join(schema_parts)
        finally:
            conn.close()

    def get_table_names(self) -> list[str]:
        """Return a list of table names."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            return [row[0] for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_table_columns(self, table: str) -> list[dict]:
        """Return column info for a given table."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(f'PRAGMA table_info("{table}")')
            columns = cursor.fetchall()
            return [
                {
                    "name": col[1],
                    "type": col[2] or "TEXT",
                    "not_null": bool(col[3]),
                    "default": col[4],
                    "primary_key": bool(col[5]),
                }
                for col in columns
            ]
        finally:
            conn.close()

    def execute_query(self, sql: str) -> QueryResult:
        """Run a SQL query and capture its result or error."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(sql)

            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = [tuple(row) for row in cursor.fetchall()]

            tables_used = self._extract_tables_from_sql(sql)

            return QueryResult(
                columns=columns,
                rows=rows,
                tables_used=tables_used,
            )
        except Exception as e:
            return QueryResult(
                columns=[],
                rows=[],
                error=str(e),
                tables_used=[],
            )
        finally:
            conn.close()

    def _extract_tables_from_sql(self, sql: str) -> list[str]:
        """Very simple way to detect which tables are mentioned in a query."""
        sql_upper = sql.upper()
        all_tables = self.get_table_names()

        tables_used: list[str] = []
        for table in all_tables:
            if table.upper() in sql_upper or f'"{table}"' in sql or f"'{table}'" in sql:
                tables_used.append(table)

        return tables_used

    def get_sample_data(self, table: str, limit: int = 3) -> QueryResult:
        """Read a few rows from a table."""
        return self.execute_query(f'SELECT * FROM "{table}" LIMIT {limit}')

    def get_compact_schema(self) -> str:
        """Return a short schema representation for prompts."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            tables = [row[0] for row in cursor.fetchall()]

            schema_parts: list[str] = []
            for table in tables:
                cursor.execute(f'PRAGMA table_info("{table}")')
                columns = cursor.fetchall()
                col_names = [f"{col[1]}({col[2] or 'TEXT'})" for col in columns]
                schema_parts.append(f"{table}({', '.join(col_names)})")

            return "\n".join(schema_parts)
        finally:
            conn.close()
