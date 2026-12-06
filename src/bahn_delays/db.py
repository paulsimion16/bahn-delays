"""Shared database helpers."""
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[2]


def get_engine():
    load_dotenv(ROOT / ".env")
    e = os.environ
    host = e.get("POSTGRES_HOST", "localhost")
    port = e.get("POSTGRES_PORT", "5432")
    return create_engine(
        f"postgresql+psycopg://{e['POSTGRES_USER']}:{e['POSTGRES_PASSWORD']}@{host}:{port}/{e['POSTGRES_DB']}"
    )


def read_sql_fast(engine, query: str):
    """Read a query into pandas via COPY ... TO STDOUT (much faster than pd.read_sql for millions of rows)."""
    import io

    import pandas as pd

    buf = io.BytesIO()
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            with cur.copy(f"COPY ({query}) TO STDOUT WITH (FORMAT csv, HEADER true)") as copy:
                for block in copy:
                    buf.write(block)
    finally:
        raw.close()
    buf.seek(0)
    return pd.read_csv(buf, true_values=["t"], false_values=["f"])


def split_statements(sql: str) -> list[str]:
    """Split a .sql file into statements on ';' at line end, dropping comment-only chunks."""
    out = []
    for chunk in sql.split(";\n"):
        body = "\n".join(l for l in chunk.splitlines() if not l.strip().startswith("--")).strip()
        if body:
            out.append(body.rstrip(";"))
    return out


def run_sql_file(engine, path: Path) -> None:
    with engine.begin() as c:
        for stmt in split_statements(Path(path).read_text()):
            c.execute(text(stmt))
