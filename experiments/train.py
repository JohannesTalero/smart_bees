"""
Script de entrenamiento con MLflow.
Seguimiento de experimentos durante las 6 semanas del proyecto.
"""
import argparse
from pathlib import Path

import mlflow

# Añadir src al path
ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="smart-bees-recommendations", help="Nombre del experimento MLflow")
    parser.add_argument("--min-support", type=float, default=0.01)
    parser.add_argument("--min-confidence", type=float, default=0.3)
    parser.add_argument("--n-neighbors", type=int, default=20)
    args = parser.parse_args()

    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name="baseline"):
        # TODO: Cargar datos, entrenar CF y AR, evaluar
        mlflow.log_param("min_support", args.min_support)
        mlflow.log_param("min_confidence", args.min_confidence)
        mlflow.log_param("n_neighbors", args.n_neighbors)
        # mlflow.log_metric("precision_at_k", ...)
        # mlflow.log_artifact(...)
        mlflow.log_param("status", "scaffolding")

    print("Run registrado en MLflow. Ejecuta 'mlflow ui' para ver resultados.")


if __name__ == "__main__":
    main()
