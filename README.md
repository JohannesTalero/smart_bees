# Smart Bees — Sugerencia de Pedido

> ¿Cómo ayuda la data a un tendero a no perder ventas?

Replicación de la lógica de la funcionalidad **Sugerencia de Pedido** de la aplicación BEES de AB InBev, que digitaliza la conexión entre la empresa y los tenderos mediante recomendaciones basadas en datos.

## Introducción

Este proyecto desarrolla un sistema de recomendación para tenderos que combina **filtrado colaborativo** y **reglas de asociación**. El objetivo es sugerir un carrito de compra personalizado que reduzca ventas perdidas por desabastecimiento o decisiones de pedido subóptimas.

## Guía de Instalación

### Requisitos previos

- Python 3.10 o superior
- pip

### Pasos

```bash
# Clonar el repositorio
git clone <url-del-repositorio>
cd smart-bees

# Crear entorno virtual (recomendado)
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar el dashboard
streamlit run src/dashboard/app.py
```

### Ejecutar seguimiento de experimentos (MLflow)

```bash
mlflow ui
# Abrir http://127.0.0.1:5000
```

---

## Fuentes de Datos

- **Dataset Olist** (e-commerce brasileño):  
  [Kaggle - Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

Se utilizará para entrenar y evaluar los modelos de recomendación, aprovechando su estructura de pedidos, productos y clientes.

---

## Metodología

1. **Filtrado colaborativo:**  
   Aprovecha el comportamiento histórico de tenderos/clientes similares para sugerir productos que podrían interesar.

2. **Reglas de asociación:**  
   Detecta patrones tipo “los que compran X suelen comprar Y” mediante algoritmos como Apriori o FP-Growth.

3. **Fusión de recomendaciones:**  
   Combinación de ambas técnicas para generar el Carrito Sugerido final.

4. **Evaluación:**  
   Métricas como cobertura, precisión, recall y negocio (p. ej. impacto en ventas) para validar las sugerencias.


## Estructura del Proyecto

```
smart-bees/
├── README.md
├── requirements.txt
├── data/
│   └── raw/          # Datasets Olist (descargar de Kaggle)
├── experiments/
│   └── train.py      # Entrenamiento con MLflow
├── mlruns/           # MLflow experiments (auto-generado)
├── notebooks/        # Análisis exploratorio
├── src/
│   ├── data/         # Carga y preprocesamiento
│   ├── models/       # Filtrado colaborativo + reglas
│   └── dashboard/    # Streamlit - Carrito Sugerido
└── docs/             # Documentación adicional
```
