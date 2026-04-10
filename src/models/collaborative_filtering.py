"""
Filtrado colaborativo para recomendaciones.
Basado en similaridad entre usuarios o entre items.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def build_user_item_sparse(
    pivot: pd.DataFrame,
) -> tuple[csr_matrix, dict[int, str], dict[int, str], dict[str, int]]:
    """
    Construir matriz dispersa usuario-item.

    Returns
    -------
    matrix : csr_matrix
    idx2user : dict[int, str]   – índice de fila  -> customer_id
    idx2product : dict[int, str] – índice de columna -> product_id
    user2idx : dict[str, int]   – customer_id -> índice de fila
    """
    users = pivot["customer_id"].astype("category")
    products = pivot["product_id"].astype("category")

    idx2user = dict(enumerate(users.cat.categories))
    idx2product = dict(enumerate(products.cat.categories))
    user2idx = {v: k for k, v in idx2user.items()}

    rows = users.cat.codes.values
    cols = products.cat.codes.values
    values = pivot["quantity"].values

    matrix = csr_matrix(
        (values, (rows, cols)),
        shape=(len(idx2user), len(idx2product)),
    )
    return matrix, idx2user, idx2product, user2idx


def fit_knn(matrix: csr_matrix, n_neighbors: int = 20, metric: str = "cosine") -> NearestNeighbors:
    """Ajustar modelo KNN sobre la matriz usuario-item."""
    model = NearestNeighbors(n_neighbors=n_neighbors, metric=metric, algorithm="brute")
    model.fit(matrix)
    return model


def recommend_for_user(
    user_idx: int,
    matrix: csr_matrix,
    knn: NearestNeighbors,
    idx2product: dict,
    n_recommendations: int = 10
) -> list[str]:
    """
    Obtener recomendaciones para un usuario basado en vecinos similares.
    """
    _, neighbor_indices = knn.kneighbors(matrix[user_idx], n_neighbors=knn.n_neighbors + 1)
    neighbors = neighbor_indices[0][1:]  # excluir el propio usuario

    # Agregar productos comprados por vecinos que el usuario aún no tiene
    user_items = set(matrix[user_idx].nonzero()[1])
    candidate_scores = {}

    for n in neighbors:
        n_items = matrix[n].nonzero()[1]
        for pid in n_items:
            if pid not in user_items:
                candidate_scores[pid] = candidate_scores.get(pid, 0) + 1

    ranked = sorted(candidate_scores.items(), key=lambda x: -x[1])[:n_recommendations]
    return [idx2product[pid] for pid, _ in ranked]
