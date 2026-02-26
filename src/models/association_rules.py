"""
Reglas de asociación (Apriori / FP-Growth) para recomendaciones.
Patrones tipo: "quienes compran X también compran Y".
"""
from typing import Optional

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def fit_apriori(
    transactions: list[set],
    min_support: float = 0.01,
    min_confidence: float = 0.3,
) -> pd.DataFrame:
    """
    Aplicar Apriori y extraer reglas de asociación.
    transactions: lista de conjuntos de product_id por pedido.
    """
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_ary, columns=te.columns_)

    frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence
    )
    return rules


def recommend_from_rules(
    rules: pd.DataFrame,
    basket: set[str],
    product_col: str = "antecedents",
    consequent_col: str = "consequents",
    score_col: str = "confidence",
    top_n: int = 10
) -> list[tuple[str, float]]:
    """
    Dado un carrito actual (basket), recomendar productos usando reglas.
    Retorna lista de (product_id, score).
    """
    if not basket:
        return []

    recommendations = []
    seen = set()

    for _, row in rules.iterrows():
        antecedents = set(row[product_col])
        consequents = set(row[consequent_col])
        if antecedents.issubset(basket):
            for c in consequents:
                if c not in basket and c not in seen:
                    seen.add(c)
                    recommendations.append((c, row[score_col]))

    return sorted(recommendations, key=lambda x: -x[1])[:top_n]
