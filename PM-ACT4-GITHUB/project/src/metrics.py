"""
metrics.py
----------
Funciones de cálculo de métricas (accuracy, precision, recall, F1-score)
y de medición de latencia de inferencia, reutilizadas por los tres modelos.
"""

import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def compute_metrics(y_true, y_pred, average="macro"):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0
    )
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def measure_latency(infer_fn, images, n_warmup=3, n_measure=20):
    """Mide la latencia promedio (ms) por imagen de una función de inferencia.

    infer_fn: función que recibe UNA imagen PIL y retorna una predicción.
    """
    sample_images = images[: max(n_warmup, 1)]
    for img in sample_images:
        _ = infer_fn(img)  # warmup

    n_measure = min(n_measure, len(images))
    times = []
    for img in images[:n_measure]:
        start = time.perf_counter()
        _ = infer_fn(img)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    return {
        "latency_ms_mean": float(np.mean(times)),
        "latency_ms_std": float(np.std(times)),
        "n_measure": n_measure,
    }
