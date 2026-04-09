"""
Script de entrenamiento con MLflow.
Seguimiento de experimentos durante las 6 semanas del proyecto.
"""
import argparse
import tempfile
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from src.data.loader import load_olist_dataset, load_product_catalog
from src.data.preprocessing import (
    build_category_transactions,
    build_transactions,
    build_user_item_pivot,
)
from src.models.association_rules import fit_apriori
from src.models.collaborative_filtering import (
    build_user_item_sparse,
    fit_knn,
    recommend_for_user,
)


def main():
    parser = argparse.ArgumentParser(description="Entrenar modelos de recomendación Smart Bees")
    parser.add_argument("--experiment", default="smart-bees-recommendations", help="Nombre del experimento MLflow")
    parser.add_argument("--data-dir", type=str, default=None, help="Ruta al directorio del dataset Olist")
    parser.add_argument("--min-support", type=float, default=0.002)
    parser.add_argument("--min-confidence", type=float, default=0.2)
    parser.add_argument("--cat-min-support", type=float, default=0.01)
    parser.add_argument("--cat-min-confidence", type=float, default=0.2)
    parser.add_argument("--n-neighbors", type=int, default=20)
    args = parser.parse_args()

    # --- Carga de datos ---
    load_kwargs = {}
    if args.data_dir:
        load_kwargs["data_dir"] = args.data_dir

    print("Cargando dataset Olist…")
    orders, order_items = load_olist_dataset(**load_kwargs)
    catalog = load_product_catalog(**load_kwargs)
    print(f"  Pedidos (delivered): {len(orders):,}")
    print(f"  Items: {len(order_items):,}")
    print(f"  Catálogo: {len(catalog):,} productos, {catalog['category'].nunique()} categorías")

    # --- Preprocesamiento ---
    print("Construyendo transacciones para reglas de asociación…")
    transactions = build_transactions(orders, order_items)
    cat_transactions = build_category_transactions(orders, order_items, catalog)
    print(f"  Transacciones producto (>= 2 items): {len(transactions):,}")
    print(f"  Transacciones categoría (>= 2 cats): {len(cat_transactions):,}")

    print("Construyendo pivot usuario-item para filtrado colaborativo…")
    pivot = build_user_item_pivot(orders, order_items)
    n_users = pivot["customer_id"].nunique()
    n_products = pivot["product_id"].nunique()
    print(f"  Usuarios: {n_users:,}  |  Productos: {n_products:,}")

    # --- MLflow ---
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name="baseline"):
        mlflow.log_param("min_support", args.min_support)
        mlflow.log_param("min_confidence", args.min_confidence)
        mlflow.log_param("cat_min_support", args.cat_min_support)
        mlflow.log_param("cat_min_confidence", args.cat_min_confidence)
        mlflow.log_param("n_neighbors", args.n_neighbors)
        mlflow.log_metric("n_transactions_product", len(transactions))
        mlflow.log_metric("n_transactions_category", len(cat_transactions))
        mlflow.log_metric("n_users_cf", n_users)
        mlflow.log_metric("n_products_cf", n_products)

        # --- Reglas de asociación (producto) ---
        print("Entrenando Apriori (nivel producto)…")
        rules_prod = fit_apriori(
            transactions,
            min_support=args.min_support,
            min_confidence=args.min_confidence,
        )
        print(f"  Reglas producto: {len(rules_prod):,}")
        mlflow.log_metric("n_rules_product", len(rules_prod))

        # --- Reglas de asociación (categoría) ---
        print("Entrenando Apriori (nivel categoría)…")
        rules_cat = fit_apriori(
            cat_transactions,
            min_support=args.cat_min_support,
            min_confidence=args.cat_min_confidence,
        )
        print(f"  Reglas categoría: {len(rules_cat):,}")
        mlflow.log_metric("n_rules_category", len(rules_cat))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            rules_prod.to_csv(tmpdir / "rules_product.csv", index=False)
            rules_cat.to_csv(tmpdir / "rules_category.csv", index=False)
            mlflow.log_artifact(str(tmpdir / "rules_product.csv"))
            mlflow.log_artifact(str(tmpdir / "rules_category.csv"))

        # --- Filtrado colaborativo ---
        print("Entrenando KNN (filtrado colaborativo)…")
        matrix, idx2user, idx2product, user2idx = build_user_item_sparse(pivot)
        effective_n = min(args.n_neighbors, matrix.shape[0] - 1)
        knn = fit_knn(matrix, n_neighbors=effective_n)
        sparsity = 1.0 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])
        mlflow.log_metric("matrix_sparsity", sparsity)
        mlflow.log_metric("matrix_rows", matrix.shape[0])
        mlflow.log_metric("matrix_cols", matrix.shape[1])

        # Ejemplo con un usuario que tenga >= 2 productos
        for i in range(matrix.shape[0]):
            if len(matrix[i].nonzero()[1]) >= 2:
                sample_recs = recommend_for_user(i, matrix, knn, idx2product)
                print(f"  Ejemplo recs (usuario idx={i}): {sample_recs[:5]}")
                break

        mlflow.log_param("status", "trained")

    print("\nEntrenamiento completo. Ejecuta 'mlflow ui' para ver resultados.")


if __name__ == "__main__":
    main()
