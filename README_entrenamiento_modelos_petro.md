# Entrenamiento de modelos base (escenario Petrosian)

**Notebook:** `Entrenamiento_modelos_petro.ipynb`
**Equipo 61** · Proyecto Integrador · Maestría en Inteligencia Artificial Aplicada (Tec de Monterrey)

---

## Sobre este documento

Este README describe qué hace el notebook de **entrenamiento** de los modelos base del proyecto y cómo lo hace. Está escrito para un lector con formación astronómica que **no necesariamente domina programación ni aprendizaje automático**: se da por sentado el vocabulario astrofísico (masa estelar, radio de Petrosian, catálogo MaNGA, escala en *dex*), pero se explican los conceptos algorítmicos traduciéndolos a ideas intuitivas.

Mientras que el notebook de la fase final (`Avance5`) **carga** modelos ya entrenados y los combina en ensambles, **este notebook es el que efectivamente construye y entrena esos modelos desde cero** sobre las imágenes recortadas con criterio Petrosian, y guarda tanto los modelos como sus predicciones. Es, por tanto, el eslabón que produce los insumos del ensamble.

---

## 1. Propósito

El objetivo es **inferir la masa estelar de una galaxia (`LogMass`) a partir de su imagen**, entrenando cuatro modelos de visión por computadora con distintas arquitecturas. La entrada de cada modelo es una imagen (recorte de 224×224 píxeles, 3 canales de color) y la salida es un único número real, la estimación de `LogMass`. No se usan variables tabulares como entrada: **el modelo solo ve la imagen**, de modo que toda su capacidad predictiva proviene de la apariencia visual de la galaxia.

Este notebook trabaja específicamente con el **escenario Petrosian**: las imágenes fueron recortadas escalando el campo al tamaño físico de cada galaxia (usando el radio de Petrosian) para que una mayor fracción de los píxeles corresponda al objeto de interés y no a vecinos de fondo no asociados.

Al terminar, el notebook produce:
- Los cuatro modelos entrenados, en la carpeta `models_petro/` (archivos `.keras`).
- Las predicciones de cada modelo sobre validación y prueba, en la carpeta `predictions_petro/` (archivos `.npy`). Estas predicciones son las que consume el notebook de ensambles.

---

## 2. Flujo del notebook, paso a paso

### a) Preparación de los datos

El notebook comienza leyendo el catálogo `inferencia.csv` y limpiándolo:

- **Sustituye los valores centinela** (`-999`, `-9999`, etc., convenciones habituales para "sin dato" en catálogos) por marcadores de dato faltante.
- **Transforma y normaliza** las columnas según su naturaleza estadística: a las variables muy asimétricas les aplica una transformación *Yeo-Johnson* (que "endereza" distribuciones sesgadas hacia una forma más simétrica, con la misma lógica por la que en astronomía se trabaja en magnitudes o logaritmos), rellena huecos con la mediana y estandariza todo a media 0 y dispersión 1.
- Registra la media y desviación estándar de `LogMass` y define `inverse_logmass_scaled`, una función que reconvierte las predicciones normalizadas a unidades físicas cuando se desea.

> *Nota:* este preprocesamiento es idéntico al de la fase final, por lo que las particiones y escalas son directamente comparables entre ambos notebooks.

### b) Construcción del conjunto supervisado

Cada galaxia se enlaza con su imagen (`.jpg`) mediante el identificador `name`; se descartan las que no tienen imagen. La muestra se divide en tres subconjuntos con una **semilla aleatoria fija** (`random_state=42`, la misma de fases previas para garantizar comparabilidad):

- **Entrenamiento (70 %)** — ejemplos con los que el modelo aprende.
- **Validación (15 %)** — ejemplos para vigilar el aprendizaje y decidir cuándo detenerlo (≈1 500 galaxias).
- **Prueba (15 %)** — ejemplos reservados, usados una sola vez para medir el desempeño real (≈1 501 galaxias).

Las imágenes se cargan con una función que las redimensiona a 224×224 y **normaliza sus intensidades al rango [0, 1]** (dividiendo entre 255). Se agrupan en lotes (*batches*) de 16 mediante `tf.data.Dataset`, una estructura de TensorFlow que alimenta las imágenes de forma eficiente y en flujo, sin cargar todo en memoria.

### c) Funciones de evaluación y entrenamiento

Antes de entrenar, el notebook define utilidades reutilizables:

- `evaluate_regression_complete` — resume el desempeño con R², MAE, RMSE, *scatter*, *bias* y el cociente RMSE/MAE, todo en *dex*, e incluso traduce el error a escala lineal de masa (p. ej. un MAE de 0.3 dex ≈ un factor 2× de error).
- `train_model` — entrena un modelo aplicando dos mecanismos de control automático (descritos abajo).
- Funciones para graficar las curvas de aprendizaje.

**Dos mecanismos clave presentes en todos los entrenamientos:**

- ***Early Stopping*** — detiene el entrenamiento cuando el error de validación deja de mejorar durante cierto número de épocas (la *paciencia*), y restaura los mejores pesos encontrados. Evita el sobreajuste (que el modelo memorice el conjunto de entrenamiento en lugar de generalizar).
- ***Reduce LR on Plateau*** — reduce automáticamente la tasa de aprendizaje cuando el progreso se estanca, permitiendo un ajuste más fino en las etapas finales.

Una *época* es una pasada completa por todos los ejemplos de entrenamiento; la *tasa de aprendizaje* controla el tamaño de los ajustes que el modelo hace en cada paso.

### d) Aumento de datos (*data augmentation*)

Todos los modelos aplican transformaciones aleatorias a las imágenes durante el entrenamiento: **volteos horizontales y verticales, rotaciones y zoom**. La idea es multiplicar artificialmente la variedad de ejemplos y forzar al modelo a aprender rasgos robustos, no dependientes de la orientación. Esto tiene una justificación astronómica sólida: **una galaxia no tiene orientación privilegiada en el cielo**, así que voltearla o rotarla produce una imagen igualmente válida de un objeto con la misma masa. El aumento de datos codifica esa invariancia física.

---

## 3. Los cuatro modelos entrenados

Cada modelo se compila con el mismo criterio de aprendizaje: **función de pérdida MSE** (error cuadrático medio, que el modelo minimiza), **métrica MAE** (error absoluto medio, más interpretable) y **optimizador Adam** (el algoritmo que ajusta los parámetros internos).

Una **red neuronal convolucional (CNN)** examina la imagen con filtros que detectan patrones locales —bordes, gradientes de brillo, texturas, concentración— y los combina en representaciones cada vez más abstractas hasta emitir un número. Conviene pensarla como un sistema que "mide" morfología automáticamente: donde un astrónomo definiría índices de concentración o asimetría a mano, la CNN construye sus propias características a partir de los datos.

### M0 — CNN Baseline
La red más sencilla, construida desde cero. Tres bloques convolucionales (32 → 64 → 128 filtros, cada uno seguido de un *max pooling* que reduce a la mitad la resolución y retiene lo más prominente), seguidos de una capa densa de 128 neuronas, una capa de *dropout* (que apaga aleatoriamente el 40 % de las conexiones durante el entrenamiento para prevenir sobreajuste) y una salida lineal única. Es el punto de referencia mínimo.

### M1 — CNN Tuned
La misma familia que M0, pero con hiperparámetros optimizados mediante búsqueda en rejilla en una fase previa (256 neuronas en la capa densa, *dropout* 0.4, tasa de aprendizaje 0.001). Sustituye el aplanamiento por un *global average pooling*, que resume cada mapa de características en un solo valor promedio —una compresión más robusta y con menos parámetros—. Entrena por más épocas y con mayor paciencia que M0.

### M2 — ResNet Custom
Una **red residual** construida desde cero. Su rasgo distintivo son las *conexiones de salto* (o residuales): en cada bloque, la entrada se suma directamente a la salida, permitiendo que la información "salte" capas. Esto facilita entrenar redes más profundas sin que el aprendizaje se degrade. Su estructura incluye un *stem* inicial (convolución 7×7 con reducción de resolución) y seis bloques residuales que van aumentando la profundidad de filtros (64 → 128 → 256) mientras reducen la resolución espacial, cada uno con normalización por lotes (*BatchNormalization*) para estabilizar el entrenamiento. Es la arquitectura más capaz de las cuatro y la que mejor desempeña individualmente.

### M3 — EfficientNetB0 (aprendizaje por transferencia)
En lugar de partir de cero, reutiliza una red **preentrenada sobre ImageNet** (un enorme catálogo de imágenes cotidianas). La idea del *transfer learning* es que los filtros de bajo nivel aprendidos en un dominio (detectar bordes, texturas) sirven como punto de partida en otro. Se entrena en **dos fases**: primero se "congela" la red base y solo se entrena la cabeza de regresión (*feature extraction*); luego se "descongela" parcialmente y se reajusta con una tasa de aprendizaje muy baja (*fine-tuning*). Aunque es una arquitectura potente y eficiente, **en el escenario Petrosian no logró converger** (ver resultados).

---

## 4. Resultados sobre el conjunto de prueba

Métricas calculadas sobre las ~1 501 galaxias de prueba (escala normalizada, *dex*):

| Modelo | Arquitectura | R² | MAE | RMSE | Bias |
|--------|--------------|-----|------|------|------|
| **M2** | ResNet Custom | **0.7517** | 0.3780 | 0.5015 | −0.0817 |
| M0 | CNN Baseline | 0.7146 | 0.4158 | 0.5376 | +0.1586 |
| M1 | CNN Tuned | 0.7100 | 0.3989 | 0.5419 | +0.0069 |
| M3 | EfficientNetB0 | −0.0007 | 0.8535 | 1.0067 | +0.0441 |

Lecturas principales:

- **M2 (ResNet Custom) es el mejor modelo individual**, explicando ~75 % de la variabilidad de la masa estelar, con el menor error y una ligera tendencia a sobreestimar.
- **M0 y M1 son sólidos** (R² ≈ 0.71). Nótese que M0 arrastra un sesgo positivo notable (+0.16 dex, subestima sistemáticamente), mientras que M1 está prácticamente sin sesgo.
- **M3 (EfficientNetB0) falló**: un R² ≈ 0 significa que no predice mejor que asignar siempre el valor promedio. El aprendizaje por transferencia desde ImageNet no se adaptó bien a las imágenes Petrosian en este caso. Por ello quedó fuera de la combinación final de la fase de ensambles.

Aun con M3 descartado, los tres modelos restantes son complementarios y sirven de base para los ensambles, donde su combinación supera a cualquiera de ellos por separado.

---

## 5. Estructura del notebook

| Sección | Contenido |
|---------|-----------|
| Importación y configuración | Librerías, semillas de reproducibilidad, creación de carpetas de salida. |
| Preprocesamiento del catálogo | Limpieza, transformación y normalización de `inferencia.csv`. |
| Dataset supervisado | Enlace imagen↔`LogMass`, partición 70/15/15, carga de imágenes. |
| Funciones utilitarias | Evaluación, entrenamiento con *callbacks*, gráficas. |
| Modelo 0 — Baseline | Definición, entrenamiento, evaluación y guardado. |
| Modelo 1 — CNN Tuned | Ídem, con hiperparámetros optimizados. |
| Modelo 2 — ResNet Custom | Ídem, arquitectura residual desde cero. |
| Modelo 3 — EfficientNetB0 | Ídem, aprendizaje por transferencia en dos fases. |
| Visualizar resultados | Muestra imágenes de prueba con su masa real vs. predicha. |

---

## 6. Cómo reproducirlo

**Requisitos.** Python 3 con `tensorflow`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn` y `scipy`. Opcionalmente `keras-tuner`.

**Insumos esperados en el directorio de trabajo:**
- `inferencia.csv` (catálogo).
- Carpeta de imágenes Petrosian `.jpg` (una por galaxia). **La ruta `image_dir` está fijada a un directorio local y debe actualizarse antes de ejecutar en otro entorno.**

**Salidas que genera:**
- `models_petro/` — los cuatro modelos entrenados (`.keras`).
- `predictions_petro/` — predicciones de validación y prueba (`.npy`), insumo del notebook de ensambles.

**Nota sobre tiempos.** Entrenar las redes requiere del orden de minutos a decenas de minutos cada una (idealmente con GPU). Como el notebook guarda tanto modelos como predicciones, las fases posteriores pueden reutilizarlas sin reentrenar.
