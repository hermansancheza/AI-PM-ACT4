"""
models.py
---------
Carga de los tres modelos preentrenados de Hugging Face Hub y funciones
de inferencia utilizadas por cada uno:

  1) CLIP ViT-B/32 (zero-shot image classification)
  2) ViT-Base (backbone congelado) + linear probe
  3) ResNet-50 (backbone congelado) + linear probe

Uso típico (ver src/evaluate.py para el flujo completo):

    from src.models import load_clip, load_vit, load_resnet

    clip = load_clip(device)
    preds = [clip["infer"](img) for img in test_images]
"""

import torch
from transformers import pipeline, AutoImageProcessor, AutoModel
from sklearn.linear_model import LogisticRegression

from src.dataset import CLASS_NAMES, SEED


def get_device():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return device


# ---------------------------------------------------------------------
# Modelo 1: CLIP ViT-B/32 (zero-shot)
# ---------------------------------------------------------------------
CLIP_PROMPTS = {
    "ok": "a photo of a clean metal industrial part with no defects",
    "scratch": "a photo of a metal industrial part with a scratch defect",
    "dent": "a photo of a metal industrial part with a dent defect",
    "corrosion": "a photo of a metal industrial part with corrosion or rust",
}


def load_clip(device):
    clip_pipe = pipeline(
        task="zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device=0 if device == "cuda" else -1,
    )
    candidate_labels = list(CLIP_PROMPTS.values())
    label_by_prompt = {v: k for k, v in CLIP_PROMPTS.items()}
    n_params = sum(p.numel() for p in clip_pipe.model.parameters())

    def infer(img):
        out = clip_pipe(img, candidate_labels=candidate_labels)
        best_prompt = out[0]["label"]
        return CLASS_NAMES.index(label_by_prompt[best_prompt])

    return {
        "name": "CLIP ViT-B/32 (zero-shot)",
        "task": "Zero-shot image classification",
        "license": "MIT",
        "adjustment": "Ninguno (zero-shot puro)",
        "n_params_m": round(n_params / 1e6, 1),
        "infer": infer,
    }


# ---------------------------------------------------------------------
# Modelo 2: ViT-Base + linear probe
# ---------------------------------------------------------------------
def load_vit(device, train_images, train_labels):
    processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
    model = AutoModel.from_pretrained("google/vit-base-patch16-224-in21k").to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    @torch.no_grad()
    def embed(img):
        inputs = processor(images=img, return_tensors="pt").to(device)
        outputs = model(**inputs)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # token CLS
        return cls_embedding.cpu().numpy().squeeze()

    import numpy as np
    X_train = np.stack([embed(img) for img in train_images])
    head = LogisticRegression(max_iter=2000, random_state=SEED)
    head.fit(X_train, train_labels)

    def infer(img):
        emb = embed(img).reshape(1, -1)
        return int(head.predict(emb)[0])

    return {
        "name": "ViT-Base + linear probe",
        "task": "Image classification (linear probe)",
        "license": "Apache 2.0",
        "adjustment": "Cabeza lineal (Logistic Regression) sobre backbone congelado",
        "n_params_m": round(n_params / 1e6, 1),
        "infer": infer,
    }


# ---------------------------------------------------------------------
# Modelo 3: ResNet-50 + linear probe
# ---------------------------------------------------------------------
def load_resnet(device, train_images, train_labels):
    processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
    model = AutoModel.from_pretrained("microsoft/resnet-50").to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    @torch.no_grad()
    def embed(img):
        inputs = processor(images=img, return_tensors="pt").to(device)
        outputs = model(**inputs)
        pooled = outputs.pooler_output  # (batch, 2048, 1, 1)
        return pooled.flatten(1).cpu().numpy().squeeze()

    import numpy as np
    X_train = np.stack([embed(img) for img in train_images])
    head = LogisticRegression(max_iter=2000, random_state=SEED)
    head.fit(X_train, train_labels)

    def infer(img):
        emb = embed(img).reshape(1, -1)
        return int(head.predict(emb)[0])

    return {
        "name": "ResNet-50 + linear probe",
        "task": "Image classification (linear probe)",
        "license": "Apache 2.0",
        "adjustment": "Cabeza lineal (Logistic Regression) sobre backbone congelado",
        "n_params_m": round(n_params / 1e6, 1),
        "infer": infer,
    }
