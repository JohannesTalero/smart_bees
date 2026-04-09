#!/usr/bin/env python
"""
Script end-to-end: carga datos, entrena ambos modelos y muestra
recomendaciones de ejemplo por consola.

Uso:
    python scripts/run_recommendations.py
    python scripts/run_recommendations.py --data-dir /ruta/al/dataset
"""
import argparse
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from src.data.loader import load_olist_dataset, load_product_catalog
from src.data.preprocessing import (
    build_category_transactions,
    build_transactions,
    build_user_item_pivot,
)
from src.models.association_rules import fit_apriori, recommend_from_rules
from src.models.collaborative_filtering import (
    build_user_item_sparse,
    fit_knn,
    recommend_for_user,
)

SEPARATOR = "=" * 64


def _product_name(pid: str, catalog_map: dict[str, str]) -> str:
    """Devuelve 'category (pid_corto)' para lectura humana."""
    cat = catalog_map.get(pid, "?")
    return f"{cat} [{pid[:8]}…]"


def main():
    parser = argparse.ArgumentParser(description="Demo de recomendaciones Smart Bees")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--min-support", type=float, default=0.002)
    parser.add_argument("--min-confidence", type=float, default=0.2)
    parser.add_argument("--cat-min-support", type=float, default=0.01)
    parser.add_argument("--cat-min-confidence", type=float, default=0.2)
    parser.add_argument("--n-neighbors", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    load_kwargs = {"data_dir": args.data_dir} if args.data_dir else {}

    print(SEPARATOR)
    print("  SMART BEES — Demo de Recomendaciones")
    print(SEPARATOR)

    # ── 1. Carga ──────────────────────────────────────────────────────
    print("\n[1/5] Cargando dataset Olist…")
    orders, order_items = load_olist_dataset(**load_kwargs)
    catalog = load_product_catalog(**load_kwargs)
    catalog_map = dict(zip(catalog["product_id"], catalog["category"]))

    print(f"      Pedidos delivered: {len(orders):,}")
    print(f"      Items totales:     {len(order_items):,}")
    print(f"      Catálogo:          {len(catalog):,} productos, "
          f"{catalog['category'].nunique()} categorías")

    # ── 2. Preprocesamiento ───────────────────────────────────────────
    print("\n[2/5] Preprocesando…")
    transactions = build_transactions(orders, order_items)
    cat_transactions = build_category_transactions(orders, order_items, catalog)
    pivot = build_user_item_pivot(orders, order_items)

    n_users = pivot["customer_id"].nunique()
    n_products = pivot["product_id"].nunique()
    print(f"      Transacciones producto (>= 2 items): {len(transactions):,}")
    print(f"      Transacciones categoría (>= 2 cats): {len(cat_transactions):,}")
    print(f"      Usuarios CF: {n_users:,}  |  Productos CF: {n_products:,}")

    # ── 3. Reglas de Asociación — nivel PRODUCTO ──────────────────────
    print("\n[3/5] Reglas de asociación — nivel producto "
          f"(sup>={args.min_support}, conf>={args.min_confidence})…")
    rules_prod = fit_apriori(
        transactions,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
    )
    print(f"      Reglas generadas: {len(rules_prod):,}")

    if not rules_prod.empty:
        print("\n      Top 5 reglas por lift:")
        top = rules_prod.nlargest(5, "lift")[
            ["antecedents", "consequents", "support", "confidence", "lift"]
        ]
        for i, (_, row) in enumerate(top.iterrows(), 1):
            ant = ", ".join(_product_name(p, catalog_map) for p in sorted(row["antecedents"]))
            con = ", ".join(_product_name(p, catalog_map) for p in sorted(row["consequents"]))
            print(f"        {i}. {ant}  →  {con}")
            print(f"           sup={row['support']:.4f}  conf={row['confidence']:.2f}  lift={row['lift']:.2f}")

    # ── 4. Reglas de Asociación — nivel CATEGORÍA ─────────────────────
    print(f"\n[4/5] Reglas de asociación — nivel categoría "
          f"(sup>={args.cat_min_support}, conf>={args.cat_min_confidence})…")
    rules_cat = fit_apriori(
        cat_transactions,
        min_support=args.cat_min_support,
        min_confidence=args.cat_min_confidence,
    )
    print(f"      Reglas generadas: {len(rules_cat):,}")

    if not rules_cat.empty:
        print("\n      Top 10 reglas por lift:")
        top = rules_cat.nlargest(10, "lift")[
            ["antecedents", "consequents", "support", "confidence", "lift"]
        ]
        for i, (_, row) in enumerate(top.iterrows(), 1):
            ant = ", ".join(sorted(row["antecedents"]))
            con = ", ".join(sorted(row["consequents"]))
            print(f"        {i}. {ant}  →  {con}")
            print(f"           sup={row['support']:.4f}  conf={row['confidence']:.2f}  lift={row['lift']:.2f}")

        sample_tx = random.choice(cat_transactions)
        sample_basket = set(list(sample_tx)[:2])
        recs_ar = recommend_from_rules(rules_cat, sample_basket, top_n=args.top_n)
        print(f"\n      Ejemplo — carrito categorías: {sample_basket}")
        if recs_ar:
            for cat, score in recs_ar:
                print(f"        → {cat}  (conf={score:.2f})")
        else:
            print("        (sin recomendaciones para este carrito)")

    # ── 5. Filtrado Colaborativo ──────────────────────────────────────
    print("\n[5/5] Filtrado colaborativo (KNN)…")
    matrix, idx2user, idx2product, user2idx = build_user_item_sparse(pivot)
    effective_neighbors = min(args.n_neighbors, matrix.shape[0] - 1)
    knn = fit_knn(matrix, n_neighbors=effective_neighbors)
    sparsity = 1.0 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    print(f"      Matriz: {matrix.shape[0]:,} x {matrix.shape[1]:,}  "
          f"(sparsity={sparsity:.4%})")

    # Elegir un usuario con >= 2 productos para evitar edge cases
    users_with_items = [
        i for i in range(matrix.shape[0])
        if len(matrix[i].nonzero()[1]) >= 2
    ]
    if users_with_items:
        sample_idx = random.choice(users_with_items)
    else:
        sample_idx = random.randint(0, matrix.shape[0] - 1)

    sample_customer = idx2user[sample_idx]
    user_products = [idx2product[p] for p in matrix[sample_idx].nonzero()[1]]
    recs_cf = recommend_for_user(
        sample_idx, matrix, knn, idx2product, n_recommendations=args.top_n
    )

    print(f"\n      Ejemplo — usuario: {sample_customer}")
    print(f"      Ya compró: {[_product_name(p, catalog_map) for p in user_products]}")
    if recs_cf:
        print("      Recomendaciones:")
        for prod in recs_cf:
            print(f"        → {_product_name(prod, catalog_map)}")
    else:
        print("        (sin recomendaciones para este usuario)")

    print("\n" + SEPARATOR)
    print("  Listo. Usa experiments/train.py para registrar en MLflow.")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
