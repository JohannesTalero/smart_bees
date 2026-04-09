"""
Carga de datos Olist.

Por defecto lee de Azure SQL Database (``source="sql"``).
Si se pasa ``data_dir``, lee de CSV locales como fallback.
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


def _get_sql_engine():
    """Importa y devuelve el engine de Azure SQL (lazy import)."""
    from src.db import get_engine
    return get_engine()


# ---------------------------------------------------------------------------
# Dataset principal: orders + order_items
# ---------------------------------------------------------------------------

def _load_dataset_sql() -> tuple[pd.DataFrame, pd.DataFrame]:
    engine = _get_sql_engine()

    orders = pd.read_sql(
        """
        SELECT order_id, customer_id, order_status,
               order_purchase_timestamp, order_approved_at,
               order_delivered_carrier_date, order_delivered_customer_date,
               order_estimated_delivery_date
        FROM olist_orders_dataset
        WHERE order_status = 'delivered'
        """,
        engine,
    )

    order_items = pd.read_sql(
        """
        SELECT oi.order_id, oi.order_item_id, oi.product_id,
               oi.seller_id, oi.price, oi.freight_value
        FROM olist_order_items_dataset oi
        INNER JOIN olist_orders_dataset o ON oi.order_id = o.order_id
        WHERE o.order_status = 'delivered'
        """,
        engine,
    )

    return orders, order_items


def _load_dataset_csv(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = pd.read_csv(data_dir / "olist_orders_dataset.csv")
    order_items = pd.read_csv(data_dir / "olist_order_items_dataset.csv")

    orders = orders[orders["order_status"] == "delivered"].copy()
    valid_order_ids = set(orders["order_id"])
    order_items = order_items[order_items["order_id"].isin(valid_order_ids)].copy()

    return orders, order_items


def load_olist_dataset(
    source: str = "sql",
    data_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cargar orders y order_items del dataset Olist.

    Solo se conservan pedidos con ``order_status == 'delivered'``.

    Parameters
    ----------
    source : str
        ``"sql"`` (default) para Azure SQL, ``"csv"`` para archivos locales.
    data_dir : Path | str | None
        Directorio de CSV.  Si se proporciona, fuerza ``source="csv"``.

    Returns
    -------
    orders : pd.DataFrame
    order_items : pd.DataFrame
    """
    if data_dir is not None:
        source = "csv"

    if source == "sql":
        return _load_dataset_sql()

    return _load_dataset_csv(Path(data_dir or DEFAULT_DATASET_DIR))


# ---------------------------------------------------------------------------
# Catálogo de productos con categoría traducida
# ---------------------------------------------------------------------------

def _load_catalog_sql() -> pd.DataFrame:
    engine = _get_sql_engine()

    catalog = pd.read_sql(
        """
        SELECT p.product_id,
               COALESCE(t.product_category_name_english,
                        p.product_category_name) AS category
        FROM olist_products_dataset p
        LEFT JOIN product_category_name_translation t
            ON p.product_category_name = t.product_category_name
        """,
        engine,
    )
    return catalog


def _load_catalog_csv(data_dir: Path) -> pd.DataFrame:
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


def load_product_catalog(
    source: str = "sql",
    data_dir: Path | str | None = None,
) -> pd.DataFrame:
    """
    Cargar catálogo de productos con categoría traducida al inglés.

    Parameters
    ----------
    source : str
        ``"sql"`` (default) para Azure SQL, ``"csv"`` para archivos locales.
    data_dir : Path | str | None
        Directorio de CSV.  Si se proporciona, fuerza ``source="csv"``.

    Returns
    -------
    pd.DataFrame
        Columnas: ``product_id``, ``category``.
    """
    if data_dir is not None:
        source = "csv"

    if source == "sql":
        return _load_catalog_sql()

    return _load_catalog_csv(Path(data_dir or DEFAULT_DATASET_DIR))
