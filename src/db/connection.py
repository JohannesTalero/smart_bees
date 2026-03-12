"""
Módulo de conexión a Azure SQL Database.
Autenticación SQL (usuario/contraseña).
"""
import os
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

# Cargar .env desde la raíz del proyecto
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _get_config() -> dict:
    """Obtiene la configuración desde .env o Streamlit secrets."""
    try:
        import streamlit as st

        if hasattr(st, "secrets") and "azure_sql" in st.secrets:
            s = st.secrets["azure_sql"]
            return {
                "server": s.get("server", ""),
                "database": s.get("database", ""),
                "user": s.get("user", ""),
                "password": s.get("password", ""),
                "driver": s.get("driver", "ODBC Driver 18 for SQL Server"),
            }
    except ImportError:
        pass

    return {
        "server": os.getenv("AZURE_SQL_SERVER", ""),
        "database": os.getenv("AZURE_SQL_DATABASE", ""),
        "user": os.getenv("AZURE_SQL_USER", ""),
        "password": os.getenv("AZURE_SQL_PASSWORD", ""),
        "driver": os.getenv("AZURE_SQL_DRIVER", "ODBC Driver 18 for SQL Server"),
    }


def get_connection_string() -> str:
    """
    Construye el connection string para Azure SQL.
    Usa variables de .env o st.secrets si está en Streamlit.
    """
    cfg = _get_config()
    return (
        f"DRIVER={{{cfg['driver']}}};"
        f"SERVER=tcp:{cfg['server']},1433;"
        f"DATABASE={cfg['database']};"
        f"UID={cfg['user']};"
        f"PWD={cfg['password']};"
        "Encrypt=yes;"
        "TrustServerCertificate=no;"
        "Connection Timeout=30;"
    )


def get_engine(pool_size: int = 5, max_overflow: int = 10):
    """
    Devuelve un engine de SQLAlchemy con pool de conexiones.
    Útil para pandas.read_sql() y consultas parametrizadas.
    """
    from sqlalchemy import create_engine

    conn_str = get_connection_string()
    # SQLAlchemy requiere formato: mssql+pyodbc://... con parámetros en query string
    # Para pyodbc con connection string, usamos URL encoding
    from urllib.parse import quote_plus

    quoted = quote_plus(conn_str)
    url = f"mssql+pyodbc:///?odbc_connect={quoted}"

    return create_engine(
        url,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_pre_ping=True,
    )


@contextmanager
def get_connection():
    """
    Context manager para conexión directa con pyodbc.
    Cierra automáticamente cursor y conexión al salir.
    """
    import pyodbc

    conn = pyodbc.connect(get_connection_string())
    try:
        cursor = conn.cursor()
        try:
            yield cursor
        finally:
            cursor.close()
    finally:
        conn.close()
