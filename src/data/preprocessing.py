"""
Preprocesamiento de datos para modelos de recomendación.

Transforma los DataFrames crudos de Olist en las estructuras que
esperan los modelos de reglas de asociación y filtrado colaborativo.
"""
import pandas as pd


def build_transactions(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    min_basket_size: int = 2,
) -> list[set[str]]:
    """
    Construir lista de transacciones para reglas de asociación.

    Cada transacción es un conjunto de product_id comprados en un mismo
    pedido.  Se filtran pedidos con menos de *min_basket_size* productos
    porque las reglas requieren co-ocurrencias.

    Parameters
    ----------
    orders : pd.DataFrame
        Tabla de pedidos (necesita columna ``order_id``).
    order_items : pd.DataFrame
        Tabla de items (necesita columnas ``order_id``, ``product_id``).
    min_basket_size : int
        Tamaño mínimo de carrito para incluir la transacción.

    Returns
    -------
    list[set[str]]
        Lista de conjuntos de product_id por pedido.
    """
    merged = order_items.merge(orders[["order_id"]], on="order_id", how="inner")

    grouped = (
        merged.groupby("order_id")["product_id"]
        .apply(set)
        .reset_index(name="products")
    )

    grouped["basket_size"] = grouped["products"].apply(len)
    filtered = grouped[grouped["basket_size"] >= min_basket_size]

    return filtered["products"].tolist()


def build_category_transactions(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    product_catalog: pd.DataFrame,
    min_basket_size: int = 2,
) -> list[set[str]]:
    """
    Construir transacciones a nivel de **categoría** de producto.

    Con ~73 categorías (vs ~32K product_id) el soporte por par es mucho
    mayor y Apriori genera reglas más numerosas e interpretables.

    Parameters
    ----------
    product_catalog : pd.DataFrame
        Debe contener ``product_id`` y ``category`` (salida de
        ``load_product_catalog``).
    """
    enriched = order_items.merge(
        product_catalog[["product_id", "category"]], on="product_id", how="left"
    )
    enriched = enriched.dropna(subset=["category"])

    merged = enriched.merge(orders[["order_id"]], on="order_id", how="inner")

    grouped = (
        merged.groupby("order_id")["category"]
        .apply(set)
        .reset_index(name="categories")
    )

    grouped["basket_size"] = grouped["categories"].apply(len)
    filtered = grouped[grouped["basket_size"] >= min_basket_size]

    return filtered["categories"].tolist()


def build_user_item_pivot(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    min_user_interactions: int = 2,
    min_product_interactions: int = 2,
) -> pd.DataFrame:
    """
    Construir pivot usuario-item para filtrado colaborativo.

    El dataset Olist no tiene columna ``quantity``; cada fila de
    ``order_items`` representa 1 unidad, así que se cuenta el número de
    veces que un customer compró cada product.

    Parameters
    ----------
    orders : pd.DataFrame
        Tabla de pedidos (necesita ``order_id``, ``customer_id``).
    order_items : pd.DataFrame
        Tabla de items (necesita ``order_id``, ``product_id``).
    min_user_interactions : int
        Excluir usuarios con menos interacciones (cold-start).
    min_product_interactions : int
        Excluir productos con menos interacciones.

    Returns
    -------
    pd.DataFrame
        Columnas: ``customer_id``, ``product_id``, ``quantity``.
    """
    merged = order_items.merge(
        orders[["order_id", "customer_id"]], on="order_id", how="inner"
    )

    pivot = (
        merged.groupby(["customer_id", "product_id"])
        .size()
        .reset_index(name="quantity")
    )

    # Filtrar cold-start
    user_counts = pivot.groupby("customer_id")["quantity"].sum()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    pivot = pivot[pivot["customer_id"].isin(valid_users)]

    product_counts = pivot.groupby("product_id")["quantity"].sum()
    valid_products = product_counts[product_counts >= min_product_interactions].index
    pivot = pivot[pivot["product_id"].isin(valid_products)]

    return pivot.reset_index(drop=True)
