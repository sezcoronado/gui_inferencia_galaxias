# Inferencia de propiedades galácticas a partir de imágenes

**Proyecto Integrador · Equipo 61 · Maestría en Inteligencia Artificial Aplicada (Tec de Monterrey)**

Estimación de la **masa estelar de galaxias (`LogMass`)** directamente a partir de imágenes astronómicas, mediante modelos de visión por computadora (redes neuronales convolucionales) y técnicas de ensamble. El proyecto abarca todo el flujo: entrenamiento de los modelos, combinación en ensambles, evaluación y una interfaz gráfica para uso por investigadores.

La pregunta científica de fondo: *¿cuánta información física está codificada en la apariencia visual de una galaxia, y puede una red neuronal recuperarla sin recurrir a espectros ni a ajustes de poblaciones estelares?*

---

## Resultados principales

| Aspecto | Resultado |
|---------|-----------|
| Variable objetivo | `LogMass` (logaritmo de la masa estelar) |
| Entrada del modelo | Imagen de la galaxia (recorte Petrosian, 224×224 px) |
| Mejor modelo individual | **M2 · ResNet Custom** — R² = 0.7517 |
| **Modelo final (ensamble E2)** | **R² = 0.7817** · MAE = 0.354 dex · RMSE = 0.470 dex · bias ≈ 0 |
| Composición del ensamble E2 | Promedio ponderado: 0.30·M0 + 0.20·M1 + 0.50·M2 |

El ensamble explica **~78 % de la variabilidad** de la masa estelar usando únicamente la imagen, superando a cualquier modelo individual con un costo computacional adicional despreciable.

---

## Estructura del repositorio

```
.
├── README.md                              ← este archivo (índice general)
│
├── entrenamiento_modelos_petro.ipynb      ← 1. Entrena los modelos base M0–M3
├── ensamble_modelo.ipynb                  ← 2. Combina modelos y selecciona el final
├── gui_inferencia_galaxias.py             ← 3. Interfaz gráfica de inferencia
│
├── inferencia.csv                         ← Catálogo de galaxias (propiedades físicas)
├── requirements.txt                       ← Dependencias de Python
│
├── predictions_petro/                     ← Predicciones guardadas de M0–M3 (.npy)
│
├── README_entrenamiento_modelos_petro.md  ← Documentación del notebook de entrenamiento
├── README_ensamble_modelo.md              ← Documentación del notebook de ensambles
├── README_gui_inferencia_galaxias.md      ← Guía de uso de la interfaz gráfica
└── README_predictions_petro.md            ← Descripción de la carpeta de predicciones
```

### Descripción de cada elemento

| Archivo / carpeta | Qué es | Documentación detallada |
|-------------------|--------|-------------------------|
| **`entrenamiento_modelos_petro.ipynb`** | Notebook que construye y entrena desde cero los cuatro modelos base (M0–M3) sobre las imágenes Petrosian, y guarda modelos y predicciones. | [README_entrenamiento_modelos_petro.md](README_entrenamiento_modelos_petro.md) |
| **`ensamble_modelo.ipynb`** | Notebook que carga los modelos entrenados, construye distintos ensambles (promedio simple, ponderado y *stacking*), los compara y selecciona el modelo final. | [README_ensamble_modelo.md](README_ensamble_modelo.md) |
| **`gui_inferencia_galaxias.py`** | Aplicación de escritorio (Tkinter) donde un investigador introduce la imagen de una galaxia y obtiene la predicción de cada modelo y del ensamble final. | [README_gui_inferencia_galaxias.md](README_gui_inferencia_galaxias.md) |
| **`inferencia.csv`** | Catálogo tabular con las propiedades físicas y morfológicas de cada galaxia (masa, índices de Sérsic, C/A/S, coordenadas, etc.). Fuente de la variable objetivo y de la normalización. | — |
| **`predictions_petro/`** | Predicciones ya calculadas de M0–M3 sobre validación y prueba (arreglos `.npy`). Insumo del notebook de ensambles. | [README_predictions_petro.md](README_predictions_petro.md) |
| **`requirements.txt`** | Lista de librerías de Python necesarias. | — |

---

## Flujo de trabajo del proyecto

Los tres componentes se ejecutan en secuencia; cada uno produce los insumos del siguiente:

```
  inferencia.csv  +  imágenes Petrosian (.jpg)
                │
                ▼
  ┌─────────────────────────────────────────┐
  │ 1. entrenamiento_modelos_petro.ipynb     │
  │    Entrena M0, M1, M2, M3                 │
  └─────────────────────────────────────────┘
                │  genera
                ▼
     models_petro/*.keras   +   predictions_petro/*.npy
                │
                ▼
  ┌─────────────────────────────────────────┐
  │ 2. ensamble_modelo.ipynb                 │
  │    Combina modelos → selecciona E2       │
  └─────────────────────────────────────────┘
                │  el modelo final alimenta
                ▼
  ┌─────────────────────────────────────────┐
  │ 3. gui_inferencia_galaxias.py            │
  │    Inferencia interactiva sobre 1 imagen │
  └─────────────────────────────────────────┘
```

---

## Los modelos

| Clave | Arquitectura | En una frase | R² (test) |
|-------|--------------|--------------|:---------:|
| **M0** | CNN Baseline | Red convolucional sencilla desde cero; referencia mínima. | 0.7146 |
| **M1** | CNN Tuned | La misma familia que M0, con hiperparámetros optimizados. | 0.7100 |
| **M2** | ResNet Custom | Red residual desde cero; **mejor modelo individual**. | **0.7517** |
| **M3** | EfficientNetB0 | Red preentrenada (transfer learning); **no convergió**. | −0.0007 |
| **E2** | Weighted Average | Ensamble final (M0+M1+M2 ponderados); **modelo recomendado**. | **0.7817** |

> ⚠️ **M3 no debe usarse**: el aprendizaje por transferencia desde ImageNet no se adaptó a las imágenes Petrosian (R² ≈ 0). Se conserva por completitud, pero queda excluido del ensamble.

---

## Puesta en marcha

### 1. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 2. Ejecutar la interfaz gráfica

```bash
python gui_inferencia_galaxias.py
```

Selecciona la imagen de una galaxia y la aplicación mostrará la estimación de `LogMass` de cada modelo y del ensamble final. Guía completa en [README_gui_inferencia_galaxias.md](README_gui_inferencia_galaxias.md).

### 3. (Opcional) Reproducir el entrenamiento y los ensambles

Abre `entrenamiento_modelos_petro.ipynb` y luego `ensamble_modelo.ipynb` en Jupyter o Google Colab, y ejecútalos en orden. Ambos comparten la misma partición de datos (semilla fija) para garantizar comparabilidad.

---

## Notas sobre datos y modelos

- **Imágenes.** Las imágenes de galaxias (recortes Petrosian `.jpg`, del telescopio SUBARU) **no se incluyen** en el repositorio por su volumen. Los notebooks esperan una carpeta local de imágenes; ajusta la variable `image_dir` a tu entorno.
- **Modelos entrenados.** Los archivos `models_petro/*.keras` se generan al ejecutar el notebook de entrenamiento. **La interfaz gráfica los requiere**: si no están presentes, ejecuta primero el entrenamiento o coloca los `.keras` en la carpeta `models_petro/`. Al iniciar, la GUI pedirá seleccionar esa carpeta si no la encuentra.
- **Unidades físicas.** Las predicciones nativas están en escala normalizada; la conversión a `LogMass` físico usa la media y desviación de `inferencia.csv`.

---

## Requisitos

- Python 3
- `tensorflow`, `pillow`, `pandas`, `numpy` (ver `requirements.txt`)
- `tkinter` (incluido con Python; en Linux: `sudo apt-get install python3-tk`)

---

## Equipo 61

- Gustavo Adolfo Morales García
- Alejandro Jesús Mondragón Jiménez
- Sebastián Ezequiel Coronado Rivera

---

## Trabajo futuro

- Extender el enfoque a otras propiedades derivables de la imagen (magnitud `modelMag_r`, índices morfológicos C/A/S, indicadores de formación estelar).
- Transferir el modelo a observaciones de nueva generación (p. ej. Observatorio Vera C. Rubin) mediante calibración fotométrica y *fine-tuning*.
- Procesamiento por lotes de imágenes y un indicador de confianza basado en la dispersión entre modelos del ensamble.
