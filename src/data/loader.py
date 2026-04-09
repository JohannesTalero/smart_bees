"""
Carga de datos Olist.
Lee los CSV del dataset de e-commerce brasileño y retorna DataFrames listos
para preprocesamiento.
"""
import os
from pathlib import Path

import pandas as pd

DEFAULT_DATASET_DIR = Path(
    os.getenv(
        "DATASET_PATH",
        "/home/compu/Desktop/proyecto1_recomendador_producto/dataset",
    )
)


def load_olist_dataset(
    data_dir: Path | str = DEFAULT_DATASET_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cargar orders y order_items del dataset Olist.

    Solo se conservan pedidos con order_status == 'delivered' para
    garantizar calidad (transacciones completadas).

    Returns
    -------
    orders : pd.DataFrame
        Pedidos filtrados (delivered).
    order_items : pd.DataFrame
        Items de esos pedidos.
    """
    data_dir = Path(data_dir)

    orders = pd.read_csv(data_dir / "olist_orders_dataset.csv")
    order_items = pd.read_csv(data_dir / "olist_order_items_dataset.csv")

    orders = orders[orders["order_status"] == "delivered"].copy()

    # Quedarse solo con items de pedidos delivered
    valid_order_ids = set(orders["order_id"])
    order_items = order_items[order_items["order_id"].isin(valid_order_ids)].copy()

    return orders, order_items


def load_product_catalog(
    data_dir: Path | str = DEFAULT_DATASET_DIR,
) -> pd.DataFrame:
    """
    Cargar catálogo de productos con categoría traducida al inglés.

    Combina ``olist_products_dataset.csv`` con
    ``product_category_name_translation.csv`` para obtener nombres
    legibles.

    Returns
    -------
    pd.DataFrame
        Columnas relevantes: ``product_id``, ``category``
        (nombre en inglés; si falta traducción se conserva el original
        en portugués).
    """
    data_dir = Path(data_dir)

    products = pd.read_csv(data_dir / "olist_products_dataset.csv")
    translation = pd.read_csv(
        data_dir / "product_category_name_translation.csv"
    )

    products = products.merge(translation, on="product_category_name", how="left")
    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
    )

    return products[["product_id", "category"]].copy()
