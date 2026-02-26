"""
Filtrado colaborativo para recomendaciones.
Basado en similaridad entre usuarios o entre items.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def build_user_item_sparse(pivot: pd.DataFrame) -> tuple[csr_matrix, dict, dict]:
    """
    Construir matriz dispersa usuario-item.
    Retorna: (matriz, user2idx, product2idx)
    """
    users = pivot["customer_id"].astype("category")
    products = pivot["product_id"].astype("category")
    user2idx = dict(enumerate(users.cat.categories))
    product2idx = dict(enumerate(products.cat.categories))
    idx2user = {v: k for k, v in user2idx.items()}
    idx2product = {v: k for k, v in product2idx.items()}

    rows = users.cat.codes.values
    cols = products.cat.codes.values
    values = pivot["quantity"].values

    matrix = csr_matrix(
        (values, (rows, cols)),
        shape=(len(user2idx), len(product2idx))
    )
    return matrix, idx2user, idx2product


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
