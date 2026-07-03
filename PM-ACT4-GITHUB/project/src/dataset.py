"""
dataset.py
----------
Generador sintético y reproducible del dataset de inspección visual
industrial utilizado en el proyecto (4 clases: ok, scratch, dent, corrosion).

Uso:
    from src.dataset import build_synthetic_dataset, CLASS_NAMES

    df = build_synthetic_dataset()  # 60 train / 20 test por clase (semilla 42)

Extensión a un dataset real de Hugging Face Hub:
    from datasets import load_dataset
    ds = load_dataset("<nombre_dataset>")
    # adaptar el mapeo de columnas a: image, label, label_name, split
"""

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

SEED = 42
CLASS_NAMES = ["ok", "scratch", "dent", "corrosion"]


def make_piece_background(size=224, base_gray=150, seed=None):
    """Crea el fondo metálico circular base de una pieza industrial."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 8, (size, size)).astype(np.int16)
    base = np.clip(base_gray + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(np.stack([base, base, base], axis=-1), mode="RGB")

    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    margin = int(size * 0.08)
    draw.ellipse([margin, margin, size - margin, size - margin], fill=255)

    background = Image.new("RGB", (size, size), (30, 30, 30))
    background.paste(img, (0, 0), mask)
    return background, mask


def add_scratch(img, rng, n_lines=None):
    draw = ImageDraw.Draw(img)
    n_lines = n_lines or rng.integers(1, 3)
    for _ in range(n_lines):
        x1, y1 = rng.integers(30, 190, size=2)
        x2, y2 = rng.integers(30, 190, size=2)
        gray = int(rng.integers(20, 70))
        draw.line([(x1, y1), (x2, y2)], fill=(gray, gray, gray), width=int(rng.integers(1, 3)))
    return img


def add_dent(img, rng, n_dents=None):
    draw = ImageDraw.Draw(img)
    n_dents = n_dents or rng.integers(1, 3)
    for _ in range(n_dents):
        cx, cy = rng.integers(60, 160, size=2)
        r = int(rng.integers(6, 16))
        gray = int(rng.integers(40, 90))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(gray, gray, gray))
    return img


def add_corrosion(img, rng, n_spots=None):
    draw = ImageDraw.Draw(img)
    n_spots = n_spots or rng.integers(15, 30)
    for _ in range(n_spots):
        cx, cy = rng.integers(30, 190, size=2)
        r = int(rng.integers(3, 9))
        r_col = int(rng.integers(110, 170))
        g_col = int(rng.integers(50, 90))
        b_col = int(rng.integers(20, 50))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(r_col, g_col, b_col))
    return img


def build_synthetic_dataset(n_per_class_train=60, n_per_class_test=20, seed=SEED):
    """Genera un dataset sintético reproducible de inspección industrial.

    Retorna un pandas.DataFrame con las columnas:
        image (PIL.Image), label (int), label_name (str), split (str)
    """
    rng_master = np.random.default_rng(seed)
    records = []
    for split, n_per_class in [("train", n_per_class_train), ("test", n_per_class_test)]:
        for label_idx, label_name in enumerate(CLASS_NAMES):
            for _ in range(n_per_class):
                sample_seed = int(rng_master.integers(0, 1_000_000))
                rng = np.random.default_rng(sample_seed)
                img, _ = make_piece_background(seed=sample_seed)
                if label_name == "scratch":
                    img = add_scratch(img, rng)
                elif label_name == "dent":
                    img = add_dent(img, rng)
                elif label_name == "corrosion":
                    img = add_corrosion(img, rng)
                img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
                records.append({
                    "image": img,
                    "label": label_idx,
                    "label_name": label_name,
                    "split": split,
                })
    return pd.DataFrame(records)


if __name__ == "__main__":
    df = build_synthetic_dataset()
    print(f"Total de muestras generadas: {len(df)}")
    print(df["split"].value_counts())
    print(df.groupby(["split", "label_name"]).size())
