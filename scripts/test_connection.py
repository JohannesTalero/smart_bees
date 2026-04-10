#!/usr/bin/env python
"""
Script para probar la conexión a Azure SQL Database.
Ejecutar desde la raíz del proyecto: python scripts/test_connection.py
"""
import sys
from pathlib import Path

# Añadir raíz del proyecto al path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_pyodbc():
    """Prueba conexión con pyodbc."""
    from src.db import get_connection

    print("Probando conexión con pyodbc...")
    with get_connection() as cursor:
        cursor.execute("SELECT 1 AS test")
        row = cursor.fetchone()
        assert row[0] == 1, "Query devolvió valor inesperado"
    print("  ✓ pyodbc: OK")


def test_sqlalchemy():
    """Prueba conexión con SQLAlchemy."""
    import pandas as pd

    from src.db import get_engine

    print("Probando conexión con SQLAlchemy...")
    engine = get_engine()
    df = pd.read_sql("SELECT 1 AS test", engine)
    assert len(df) == 1 and df.iloc[0]["test"] == 1, "Query devolvió valor inesperado"
    print("  ✓ SQLAlchemy: OK")


def main():
    print("=" * 50)
    print("Test de conexión a Azure SQL Database")
    print("=" * 50)

    try:
        test_pyodbc()
        test_sqlalchemy()
        print()
        print("Conexión exitosa. Azure SQL está configurado correctamente.")
        return 0
    except Exception as e:
        print()
        print(f"Error: {e}")
        print()
        print("Revisa:")
        print("  1. Credenciales en .env (server, database, user, password)")
        print("  2. ODBC Driver 18 instalado: odbcinst -q -d -n 'ODBC Driver 18 for SQL Server'")
        print("  3. Firewall de Azure: tu IP debe estar permitida en el servidor SQL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
