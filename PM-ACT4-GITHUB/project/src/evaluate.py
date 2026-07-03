"""
evaluate.py
-----------
Script reproducible que ejecuta el flujo completo del proyecto:

  1. Genera el dataset sintético de inspección industrial.
  2. Carga y evalúa los 3 modelos preentrenados (CLIP, ViT-Base, ResNet-50).
  3. Calcula métricas (accuracy, precision, recall, F1) y latencia por modelo.
  4. Guarda la tabla comparativa en data/model_comparison_results.csv
  5. Guarda las figuras (ejemplos del dataset y comparación de modelos) en results/

Ejecución:
    python -m src.evaluate
"""

import os
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.dataset import build_synthetic_dataset, CLASS_NAMES, SEED
from src.models import get_device, load_clip, load_vit, load_resnet
from src.metrics import compute_metrics, measure_latency

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_dataset_examples(dataset_df, path):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, label_name in zip(axes, CLASS_NAMES):
        sample = dataset_df[(dataset_df.label_name == label_name) & (dataset_df.split == "train")].iloc[0]
        ax.imshow(sample["image"])
        ax.set_title(label_name)
        ax.axis("off")
    plt.suptitle("Ejemplos del dataset sintético de inspección industrial")
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_comparison_chart(comparison_df, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    axes[0].bar(comparison_df["modelo"], comparison_df["f1"], color=colors)
    axes[0].set_title("F1-score (macro) por modelo")
    axes[0].set_ylabel("F1-score")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(comparison_df["modelo"], comparison_df["latency_ms_mean"], color=colors)
    axes[1].set_title("Latencia promedio de inferencia (ms/imagen)")
    axes[1].set_ylabel("ms")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    set_seed()
    device = get_device()
    print(f"Dispositivo de cómputo: {device}")

    # 1) Dataset
    dataset_df = build_synthetic_dataset()
    train_df = dataset_df[dataset_df.split == "train"].reset_index(drop=True)
    test_df = dataset_df[dataset_df.split == "test"].reset_index(drop=True)
    train_images, train_labels = list(train_df["image"]), list(train_df["label"])
    test_images, test_labels = list(test_df["image"]), list(test_df["label"])
    print(f"Train: {len(train_images)} imágenes | Test: {len(test_images)} imágenes")

    save_dataset_examples(dataset_df, os.path.join(RESULTS_DIR, "dataset_examples.png"))

    # 2) Modelos
    results_summary = []
    model_metadata = []

    print("\n--- Modelo 1: CLIP ViT-B/32 (zero-shot) ---")
    clip = load_clip(device)
    clip_preds = [clip["infer"](img) for img in test_images]
    clip_metrics = compute_metrics(test_labels, clip_preds)
    clip_latency = measure_latency(clip["infer"], test_images)
    results_summary.append({"modelo": clip["name"], **clip_metrics, **clip_latency})
    model_metadata.append({
        "modelo": clip["name"], "tarea": clip["task"], "parametros_M": clip["n_params_m"],
        "licencia": clip["license"], "ajuste_realizado": clip["adjustment"],
    })
    print(clip_metrics, clip_latency)

    print("\n--- Modelo 2: ViT-Base + linear probe ---")
    vit = load_vit(device, train_images, train_labels)
    vit_preds = [vit["infer"](img) for img in test_images]
    vit_metrics = compute_metrics(test_labels, vit_preds)
    vit_latency = measure_latency(vit["infer"], test_images)
    results_summary.append({"modelo": vit["name"], **vit_metrics, **vit_latency})
    model_metadata.append({
        "modelo": vit["name"], "tarea": vit["task"], "parametros_M": vit["n_params_m"],
        "licencia": vit["license"], "ajuste_realizado": vit["adjustment"],
    })
    print(vit_metrics, vit_latency)

    print("\n--- Modelo 3: ResNet-50 + linear probe ---")
    resnet = load_resnet(device, train_images, train_labels)
    resnet_preds = [resnet["infer"](img) for img in test_images]
    resnet_metrics = compute_metrics(test_labels, resnet_preds)
    resnet_latency = measure_latency(resnet["infer"], test_images)
    results_summary.append({"modelo": resnet["name"], **resnet_metrics, **resnet_latency})
    model_metadata.append({
        "modelo": resnet["name"], "tarea": resnet["task"], "parametros_M": resnet["n_params_m"],
        "licencia": resnet["license"], "ajuste_realizado": resnet["adjustment"],
    })
    print(resnet_metrics, resnet_latency)

    # 3) Tabla comparativa
    results_df = pd.DataFrame(results_summary)
    metadata_df = pd.DataFrame(model_metadata)
    comparison_df = metadata_df.merge(results_df, on="modelo")
    comparison_df = comparison_df[[
        "modelo", "tarea", "parametros_M", "licencia", "ajuste_realizado",
        "accuracy", "precision", "recall", "f1", "latency_ms_mean", "latency_ms_std",
    ]].round(4)

    output_path = os.path.join(DATA_DIR, "model_comparison_results.csv")
    comparison_df.to_csv(output_path, index=False)
    print(f"\nResultados guardados en: {output_path}")

    save_comparison_chart(comparison_df, os.path.join(RESULTS_DIR, "comparison_chart.png"))
    print(f"Figuras guardadas en: {RESULTS_DIR}")

    print("\n=== Tabla comparativa final ===")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
