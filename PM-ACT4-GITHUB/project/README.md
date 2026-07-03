# Inspección Visual Industrial con Modelos Preentrenados de Visión por Computadora

Proyecto de la materia **Gestión de Proyectos de Inteligencia Artificial** (Actividad 4).
Alumno: Herman Sánchez Aguilera — Matrícula AL07146662.

## 1. Descripción del proyecto

Este repositorio documenta la implementación y comparación de **tres modelos preentrenados
de Visión por Computadora** de Hugging Face Hub, aplicados a un caso de uso de **control de
calidad automatizado en una línea de producción industrial** (piezas metálicas fundidas o
mecanizadas). El sistema clasifica imágenes de piezas en 4 categorías:

| Clase | Descripción |
|---|---|
| `ok` | Superficie metálica limpia, sin defectos |
| `scratch` | Rayadura |
| `dent` | Abolladura |
| `corrosion` | Corrosión / óxido superficial |

Modelos evaluados:

1. **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`) — clasificación **zero-shot** mediante
   similitud imagen-texto, sin entrenamiento adicional.
2. **ViT-Base** (`google/vit-base-patch16-224-in21k`) — backbone **congelado** + cabeza lineal
   (Regresión Logística) entrenada sobre los embeddings (**linear probe**).
3. **ResNet-50** (`microsoft/resnet-50`) — backbone **congelado** + cabeza lineal entrenada
   sobre los embeddings (**linear probe**).

### Resultado principal

| Modelo | Accuracy | F1 (macro) | Latencia (ms/img) | Parámetros |
|---|---|---|---|---|
| CLIP ViT-B/32 (zero-shot) | 0.750 | 0.667 | 16.03 | 151.3 M |
| ViT-Base + linear probe | 1.000 | 1.000 | 20.82 | 86.4 M |
| **ResNet-50 + linear probe** | **1.000** | **1.000** | **15.14** | **23.5 M** |

**Modelo recomendado: ResNet-50 + linear probe.** Iguala la precisión perfecta de ViT-Base
con menos de un tercio de sus parámetros y la menor latencia de los tres modelos. Ver el
análisis completo de trade-offs, umbrales y riesgos en el reporte técnico comparativo
(entregable de la Actividad 4).

## 2. Entorno de ejecución

- **Python** 3.10 o superior.
- **GPU** opcional (recomendada): el cuaderno fue probado en Google Colab con GPU Tesla T4
  (15.64 GB). También funciona en CPU, solo que la inferencia es más lenta.
- Dependencias listadas en [`requirements.txt`](./requirements.txt):
  `transformers`, `accelerate`, `datasets`, `evaluate`, `huggingface_hub`, `scikit-learn`,
  `matplotlib`, `timm`, `Pillow`, `pandas`, `torch`, `numpy`.

## 3. Pasos de ejecución

### Opción A — Cuaderno de Colab (recomendado, más sencillo)

1. Abre [`notebooks/PM_ACT4.ipynb`](./notebooks/PM_ACT4.ipynb) en Google Colab.
2. En **Entorno de ejecución > Cambiar tipo de entorno**, selecciona GPU (T4).
3. Ejecuta todas las celdas en orden (**Entorno de ejecución > Ejecutar todas**).
4. El token de Hugging Face es opcional (los 3 modelos son públicos); puedes dejarlo vacío
   cuando se solicite.
5. Al finalizar, el cuaderno guarda automáticamente `model_comparison_results.csv` con la
   tabla comparativa.

### Opción B — Scripts locales / reproducibles

```bash
# 1. Clonar el repositorio
git clone <URL-DE-TU-REPOSITORIO>
cd inspeccion-visual-industrial-cv

# 2. Crear entorno virtual e instalar dependencias
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Ejecutar el flujo completo (dataset -> 3 modelos -> métricas -> tabla -> figuras)
python -m src.evaluate
```

Esto genera/actualiza:
- `data/model_comparison_results.csv` — tabla comparativa de los 3 modelos.
- `results/dataset_examples.png` — ejemplos visuales del dataset por clase.
- `results/comparison_chart.png` — gráficas de F1-score y latencia por modelo.

## 4. Estructura del repositorio

```
inspeccion-visual-industrial-cv/
├── README.md                  # Este archivo
├── requirements.txt           # Dependencias del proyecto
├── LICENSE                    # Licencia MIT
├── .gitignore
├── notebooks/
│   └── PM_ACT4.ipynb          # Cuaderno Colab funcional (entregable 1)
├── src/                       # Scripts reproducibles (entregable 3)
│   ├── dataset.py             # Generador sintético reproducible (SEED=42)
│   ├── models.py              # Carga e inferencia de CLIP, ViT y ResNet-50
│   ├── metrics.py             # Cálculo de métricas y latencia
│   └── evaluate.py            # Orquesta el flujo completo end-to-end
├── data/
│   └── model_comparison_results.csv   # Resultados exportados del cuaderno
└── results/
    ├── dataset_examples.png   # Ejemplos del dataset por clase
    └── comparison_chart.png   # F1-score y latencia por modelo
```

## 5. Dataset

Se utiliza un **dataset sintético generado programáticamente** (`src/dataset.py`), reproducible
mediante una semilla fija (`SEED = 42`), que simula 320 imágenes cenitales de piezas metálicas
circulares (240 de entrenamiento, 80 de prueba; balanceadas entre las 4 clases). Esto garantiza
que el proyecto sea 100% funcional sin depender de un dataset externo. El código incluye, como
extensión opcional comentada, el reemplazo por un dataset real de Hugging Face Hub mediante
`datasets.load_dataset(...)`.

Campos del dataset: `image` (PIL.Image RGB 224×224), `label` (int 0–3), `label_name` (str),
`split` (`train`/`test`).

## 6. Conclusiones

- **ResNet-50 + linear probe** es el modelo recomendado para una fase piloto de producción:
  mejor equilibrio precisión/latencia/tamaño de los tres modelos evaluados.
- **CLIP (zero-shot)** es útil únicamente como *baseline* rápido sin datos etiquetados, pero
  no alcanza el nivel de precisión necesario para producción (falló por completo en la clase
  `dent`).
- Los resultados perfectos (1.000) de ViT-Base y ResNet-50 se obtuvieron sobre un **dataset
  sintético**; antes de cualquier despliegue real se recomienda validar con imágenes reales de
  planta y establecer umbrales de aceptación (accuracy y F1 ≥ 0.95, latencia ≤ 50 ms) junto con
  monitoreo continuo ante degradación del desempeño (*drift*).

El análisis completo (criterios de selección, trade-offs, ajuste mínimo, justificación del
modelo recomendado, umbrales y riesgos) se documenta en el reporte técnico comparativo
entregado como parte de la Actividad 4.

## 7. Declaración de uso de IA

Este proyecto utilizó herramientas de IA (Gemini y Grok) para brainstorming de riesgos e
ideación de propuestas, según se documenta en el entregable Word de la Actividad 4.
