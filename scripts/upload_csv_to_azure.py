#!/usr/bin/env python
"""
Sube todos los CSV de un directorio a Azure SQL Database.
Crea tablas automáticamente según el nombre del archivo (sin .csv).

Uso:
  python scripts/upload_csv_to_azure.py
  python scripts/upload_csv_to_azure.py --path /ruta/a/dataset
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

# Añadir raíz del proyecto al path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_PATH = Path("/home/compu/Desktop/proyecto1_recomendador_producto/dataset")
CHUNK_SIZE = 10_000  # Filas por lote para archivos grandes
CONNECTION_TIMEOUT = 60  # Segundos para conexión inicial


def csv_to_table_name(csv_path: Path) -> str:
    """Convierte nombre de archivo a nombre de tabla SQL."""
    name = csv_path.stem
    # Reemplazar guiones por underscores si los hay
    return name.replace("-", "_")


def upload_csv(csv_path: Path, engine, if_exists: str = "replace") -> int:
    """Sube un CSV a Azure SQL. Devuelve número de filas insertadas."""
    table_name = csv_to_table_name(csv_path)
    file_size_mb = csv_path.stat().st_size / (1024 * 1024)

    print(f"  Leyendo {csv_path.name} ({file_size_mb:.1f} MB)...")
    df = pd.read_csv(csv_path)

    # Archivos grandes: insertar por chunks
    if len(df) > CHUNK_SIZE:
        total = 0
        for i in range(0, len(df), CHUNK_SIZE):
            chunk = df.iloc[i : i + CHUNK_SIZE]
            chunk.to_sql(
                table_name,
                engine,
                if_exists="replace" if i == 0 else "append",
                index=False,
                method="multi",
                chunksize=1000,
            )
            total += len(chunk)
            print(f"    Insertadas {total}/{len(df)} filas...")
        return total
    else:
        df.to_sql(
            table_name,
            engine,
            if_exists=if_exists,
            index=False,
            method="multi",
        )
        return len(df)


def main():
    parser = argparse.ArgumentParser(description="Subir CSVs a Azure SQL Database")
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_PATH,
        help=f"Directorio con los CSV (default: {DEFAULT_PATH})",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Añadir datos a tablas existentes en lugar de reemplazar",
    )
    args = parser.parse_args()

    csv_dir = args.path.resolve()
    if not csv_dir.exists():
        print(f"Error: El directorio no existe: {csv_dir}")
        sys.exit(1)

    csv_files = sorted(csv_dir.glob("*.csv"))
    if not csv_files:
        print(f"No se encontraron archivos CSV en {csv_dir}")
        sys.exit(1)

    print("=" * 60)
    print("Subida de CSV a Azure SQL Database")
    print("=" * 60)
    print(f"Directorio: {csv_dir}")
    print(f"Archivos: {len(csv_files)}")
    print()

    from src.db import get_engine

    engine = get_engine()
    # Aumentar timeout para subidas grandes (el módulo usa 30s por defecto)
    # Si falla: verifica firewall de Azure y que tu IP esté permitida

    total_rows = 0
    for csv_path in csv_files:
        try:
            if_exists = "append" if args.append else "replace"
            rows = upload_csv(csv_path, engine, if_exists=if_exists)
            total_rows += rows
            print(f"  ✓ {csv_path.name} -> {csv_to_table_name(csv_path)} ({rows:,} filas)")
        except Exception as e:
            print(f"  ✗ Error en {csv_path.name}: {e}")
            raise

    print()
    print(f"Completado. Total: {total_rows:,} filas en {len(csv_files)} tablas.")


if __name__ == "__main__":
    main()
