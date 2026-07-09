# Actividad 5 — Modelo final: Inferencia de masa estelar galáctica a partir de imágenes

**Equipo 61** · Proyecto Integrador · Maestría en Inteligencia Artificial Aplicada (Tec de Monterrey)

Gustavo Adolfo Morales García · Alejandro Jesús Mondragón Jiménez · Sebastián Ezequiel Coronado Rivera

---

## Sobre este documento

Este README describe el contenido y el funcionamiento del notebook `Avance5_61.ipynb`. Está escrito pensando en un lector con formación astronómica que **no necesariamente domina programación ni aprendizaje automático**. Por eso se da por sentado el vocabulario astrofísico (masa estelar, radio de Petrosian, perfil de Sérsic, catálogo MaNGA, escala en *dex*, etc.), pero se explican con detalle los conceptos algorítmicos y las decisiones de código, traduciéndolos a ideas intuitivas siempre que es posible.

El objetivo del proyecto es **inferir una propiedad física de una galaxia —su masa estelar— usando únicamente su imagen**, sin medir espectros ni ajustar modelos de poblaciones estelares. La pregunta científica de fondo es: *¿cuánta información física está codificada en la apariencia visual de una galaxia, y puede una red neuronal extraerla?*

Esta actividad es la **fase final** de un proyecto de varias etapas. En fases anteriores se entrenaron modelos de visión por computadora individuales; aquí se combinan esos modelos mediante técnicas de **ensamble** para mejorar la precisión, y se selecciona el modelo definitivo.

---

## 1. Idea general en tres párrafos

En términos astronómicos, el problema es un ejercicio de **regresión sobre imágenes**: la entrada es una imagen de una galaxia (un recorte de 224×224 píxeles en tres canales de color) y la salida es un número real, `LogMass`, el logaritmo de la masa estelar. No hay clasificación en categorías; el modelo produce una estimación continua, análoga a como una relación fotométrica empírica estima masa a partir de color y magnitud, pero aquí la "relación" la aprende automáticamente la red a partir de miles de ejemplos.

El instrumento que aprende esa relación es una **red neuronal convolucional (CNN)**. Conceptualmente, una CNN examina la imagen aplicando filtros que detectan patrones locales —bordes, gradientes de brillo, texturas, concentración central— y combina esos patrones en representaciones cada vez más abstractas hasta emitir un número. Es útil pensar en ella como un sistema que "mide" morfología de forma automática: donde un astrónomo cuantificaría concentración, asimetría o suavidad con índices predefinidos, la CNN construye sus propias características a partir de los datos.

En esta fase no se entrena una sola red, sino que se **combinan varias** que fueron entrenadas por separado en la fase anterior. La motivación es la misma que en astronomía observacional cuando se promedian mediciones independientes: cada modelo comete errores distintos, y al combinarlos esos errores tienden a cancelarse, reduciendo la dispersión y el sesgo del resultado final. Esa combinación de modelos es lo que se llama un **ensamble**, y es el tema central del notebook.

---

## 2. Datos de entrada

El notebook trabaja con dos fuentes complementarias:

- **Un catálogo tabular** (`inferencia.csv`) con propiedades físicas y morfológicas de cada galaxia: coordenadas (`objra`, `objdec`), índices de Concentración/Asimetría/Suavidad (`C`, `A`, `S`), parámetros de Sérsic (`nsa_sersic_mass`, `nsa_sersic_ba`, `nsa_sersic_n`), radio Petrosian (`PETRO_TH90`), magnitud `modelMag_r`, indicadores de población estelar y actividad (`log_age_mean_LW`, `log_ZH_mean_LW`, `log_SFR_ssp`, `log_SFR_Ha`, `vel_sigma_Re`) y la variable objetivo `LogMass`.

- **Un conjunto de imágenes** (`.jpg`, una por galaxia), obtenidas del telescopio SUBARU. Cada imagen se asocia a su fila del catálogo mediante el identificador `name`.

En esta actividad, la única variable que el modelo **predice** es `LogMass`. Las demás columnas del catálogo se usan durante el preprocesamiento (para limpieza y normalización estadística) pero no como entradas de la red: **la red solo ve la imagen**. Esto es importante conceptualmente, porque significa que cualquier información predictiva proviene exclusivamente de la apariencia visual de la galaxia.

### El detalle del recorte "Petrosian"

Un aspecto astronómicamente relevante es que en esta fase se incorporan modelos entrenados sobre imágenes recortadas según un criterio basado en el **radio de Petrosian** (carpetas y modelos con el sufijo `_petro`). La motivación: un recorte de tamaño fijo alrededor de una galaxia suele incluir objetos vecinos no asociados (estrellas de campo, galaxias de fondo) que introducen ruido. Escalar el recorte al tamaño físico de cada galaxia hace que una mayor fracción de los píxeles corresponda realmente al objeto de interés, mejorando la señal disponible para el aprendizaje. El notebook también menciona un tercer escenario de recorte (galaxias con `sersic_ba > 0.65`, es decir, más cercanas a vistas de frente), aunque el análisis final se centra en el escenario Petrosian.

---

## 3. Preprocesamiento del catálogo

Antes de usar los datos hay que limpiarlos y ponerlos en una escala común. Aquí es donde aparece el primer bloque de código no trivial. Lo que hace, paso a paso:

**a) Sustitución de valores centinela.** El catálogo usa códigos como `-999` o `-9999` para señalar "sin dato" (una convención habitual en catálogos astronómicos). El código los reemplaza por `NaN` ("*not a number*", el marcador estándar de dato faltante en Python) para que no se traten como mediciones reales. Si no se hiciera esto, un `-9999` contaminaría cualquier promedio o ajuste.

**b) Tratamiento diferenciado por tipo de variable.** No todas las columnas se comportan igual estadísticamente, así que se agrupan en tres familias y se procesan por separado:

- *Variables con distribución muy asimétrica* (masa de Sérsic, radio Petrosian, magnitud, índices C/A/S). A estas se les aplica una **transformación Yeo-Johnson**, que es una generalización de la transformación de Box-Cox capaz de manejar valores negativos. En lenguaje llano: "endereza" distribuciones sesgadas hacia una forma más simétrica y campaniforme, de modo que ningún valor extremo domine el ajuste. Es análogo a por qué en astronomía se trabaja con magnitudes o con logaritmos de flujo en lugar de flujos lineales.

- *Variables ya estabilizadas* (las que ya están en escala logarítmica, como `LogMass` o los `log_SFR`).

- *Coordenadas* (`objra`, `objdec`).

**c) Imputación y estandarización.** En las tres familias, los datos faltantes se rellenan con la **mediana** de cada columna (más robusta que la media frente a valores atípicos) y luego se **estandarizan**: a cada valor se le resta la media y se divide entre la desviación estándar, dejando cada variable con media 0 y dispersión 1. Esto pone todas las variables en una escala comparable, evitando que una con números grandes pese artificialmente más que otra con números pequeños.

**d) Orquestación con `Pipeline` y `ColumnTransformer`.** Estas son herramientas de la librería *scikit-learn* que encadenan los pasos anteriores de forma ordenada y reproducible: un `ColumnTransformer` aplica cada secuencia de transformaciones (el `Pipeline` correspondiente) a su grupo de columnas y luego vuelve a ensamblar la tabla. La ventaja práctica es que todo el preprocesamiento queda definido en un solo objeto, garantizando que se aplique exactamente igual a los datos de entrenamiento y de prueba.

Finalmente, `LogMass` se guarda también en su forma **normalizada** (con su media y desviación estándar originales registradas), y se define la función `inverse_logmass_scaled` para poder reconvertir las predicciones a unidades físicas cuando se desee. Todas las gráficas y métricas del notebook se reportan en la escala normalizada, salvo cuando explícitamente se traducen a escala lineal.

---

## 4. Construcción del conjunto supervisado y carga de imágenes

Con el catálogo limpio, el código enlaza cada galaxia con su imagen (vía `name`), descarta las que no tienen imagen disponible y divide la muestra en tres subconjuntos:

- **Entrenamiento (70 %)** — los ejemplos con los que los modelos aprendieron.
- **Validación (15 %)** — ejemplos que no se usan para aprender, sino para ajustar decisiones (por ejemplo, elegir los pesos del ensamble). Sirve como un "campo de pruebas intermedio".
- **Prueba (15 %)** — ejemplos completamente reservados, usados **una sola vez** al final para medir el desempeño real. Es el equivalente a una muestra ciega: garantiza que las métricas reflejen capacidad de generalización y no memorización.

La división usa una **semilla aleatoria fija** (`random_state=42`), la misma que en la fase anterior. Esto asegura que la partición sea idéntica entre etapas, de modo que las comparaciones sean justas: todos los modelos se evalúan exactamente sobre las mismas galaxias.

Cada imagen se procesa con una pequeña función (`load_image_regression`) que la lee del disco, la decodifica, la redimensiona a 224×224 píxeles y **normaliza sus valores de intensidad al rango [0, 1]** (dividiendo entre 255, ya que los píxeles vienen en 0–255). Redimensionar a 224×224 es un requisito técnico: es el tamaño de entrada esperado por las arquitecturas usadas. Las imágenes se agrupan en **lotes (*batches*)** de 16 mediante `tf.data.Dataset`, una estructura de la librería TensorFlow que alimenta las imágenes al modelo de forma eficiente, en flujo, sin cargar todo en memoria a la vez.

---

## 5. Los modelos base (heredados de la fase anterior)

El notebook **no reentrena** las redes desde cero; las carga ya entrenadas desde archivos `.keras`. Son cuatro arquitecturas:

| Clave | Nombre | Descripción conceptual |
|-------|--------|------------------------|
| **M0** | CNN Baseline | Una red convolucional sencilla, construida desde cero. Es el punto de referencia mínimo. |
| **M1** | CNN Tuned | La misma familia que M0, pero con hiperparámetros optimizados (más capas/filtros, regularización ajustada). |
| **M2** | ResNet Custom | Una red residual: incorpora "conexiones de salto" que facilitan entrenar redes más profundas sin degradación. Suele capturar patrones más complejos. |
| **M3** | EfficientNetB0 | Una arquitectura moderna preentrenada, muy eficiente en cómputo. |

Cada arquitectura existe en tres versiones según el recorte de imagen usado (original, `_petro`, `_sersic_ba`). Esta actividad usa principalmente las versiones **Petrosian**.

Un *hiperparámetro*, por si el término es nuevo, es una decisión de diseño del modelo que se fija antes de entrenar (número de capas, tasa de aprendizaje, intensidad de regularización), en contraste con los *parámetros* internos que la red aprende sola a partir de los datos.

### Función de evaluación

El código define `evaluate_regression_complete`, que resume el desempeño de cualquier predicción con métricas estándar de regresión, todas expresadas en *dex* (la escala natural del problema, al ser `LogMass` un logaritmo):

- **R² (coeficiente de determinación)** — fracción de la varianza de la masa estelar que el modelo explica. R² = 1 sería perfecto; R² = 0 equivale a predecir siempre el promedio. Es la métrica principal del proyecto.
- **MAE** (error absoluto medio) y **RMSE** (raíz del error cuadrático medio) — el error típico de predicción; el RMSE penaliza más los errores grandes.
- **Scatter** — desviación estándar de los residuos (dispersión).
- **Bias** — error medio con signo; indica si el modelo sistemáticamente sobre- o subestima.
- **Cociente RMSE/MAE** — un diagnóstico de *outliers*: si es mucho mayor que ~1.25, señala la presencia de errores atípicos grandes.

La función además traduce el MAE a **escala lineal de masa** (por ejemplo, un MAE de 0.3 dex ≈ un factor 2× de error en masa), lo cual conecta la métrica algorítmica con su significado físico directo.

---

## 6. Las estrategias de ensamble (el corazón de la actividad)

Un **ensamble** combina las predicciones de varios modelos en una sola. La distinción clave que usa el notebook es:

- **Homogéneo**: combina modelos de la misma familia (p. ej. M0 + M1, ambos CNN).
- **Heterogéneo**: combina arquitecturas distintas (p. ej. CNN + ResNet), que "ven" la imagen de formas diferentes y por tanto cometen errores más independientes entre sí. La diversidad es lo que hace útil al ensamble.

Se prueban cuatro estrategias, de menor a mayor sofisticación:

### E1 — Promedio simple
La predicción final es el promedio aritmético de dos modelos. Se prueba en versión homogénea (M0 + M1) y heterogénea (M0 + M2). Es el ensamble más básico: da el mismo peso a cada modelo. Análogo a promediar dos mediciones independientes de la misma cantidad.

### E2 — Promedio ponderado *(modelo final seleccionado)*
Igual que el promedio simple, pero cada modelo contribuye con un **peso** distinto según su calidad. Combina M0, M1 y M2 con pesos 0.30, 0.20 y 0.50 respectivamente (los pesos suman 1). El notebook determina estos pesos con una **búsqueda en rejilla** sobre el conjunto de validación: prueba muchas combinaciones de pesos y elige la que maximiza R². Conceptualmente es un promedio pesado inverso al error, dando más voz al modelo más confiable (M2, la ResNet).

### E3 — *Stacking* con regresión lineal
Aquí las predicciones de los modelos base se usan como **entradas de un segundo modelo** (un "meta-modelo"). En lugar de fijar los pesos a mano, una regresión lineal **aprende de los datos** la mejor combinación de M0, M1 y M2. Es decir, el propio algoritmo descubre cuánto peso dar a cada red. El término *stacking* ("apilar") refleja que se apila un modelo sobre las salidas de otros.

### E4 — *Stacking* con regresión Ridge
Idéntico a E3, pero el meta-modelo es una regresión **Ridge**, que añade **regularización L2**: penaliza los coeficientes demasiado grandes. ¿Por qué importa? Porque M0 y M1 son de la misma familia y producen predicciones muy parecidas (están correlacionadas), lo que puede desestabilizar una regresión lineal ordinaria. La regularización mantiene la combinación estable y reduce el riesgo de sobreajuste al conjunto de validación. El código prueba varios niveles de regularización (el parámetro `alpha`) y elige el mejor.

Un matiz importante sobre el **costo computacional**: entrenar las redes base tomó entre ~5 y ~25 minutos cada una; en cambio, construir cualquiera de estos ensambles toma **fracciones de segundo**, porque solo combina predicciones ya calculadas. Esto convierte a los ensambles en una vía muy barata para exprimir precisión adicional sin entrenar arquitecturas más costosas.

---

## 7. Resultados y selección del modelo final

Comparados sobre el conjunto de prueba (métricas en *dex*, escala normalizada):

| Modelo | Tipo | R² |
|--------|------|-----|
| M3 EfficientNetB0 | Individual | ≈ 0.00 *(no convergió en el escenario Petrosian)* |
| M1 CNN Tuned | Individual | 0.7100 |
| M0 CNN Baseline | Individual | 0.7146 |
| E1 Promedio simple (homogéneo) | Ensamble | 0.7511 |
| M2 ResNet Custom | Individual | 0.7517 |
| E1 Promedio simple (heterogéneo) | Ensamble | 0.7782 |
| E3 Stacking Linear | Ensamble | 0.7815 |
| E4 Stacking Ridge | Ensamble | 0.7815 |
| **E2 Promedio ponderado (heterogéneo)** | **Ensamble** | **0.7817** |

Lecturas principales:

- **Todos los ensambles superan al mejor modelo individual** (M2, R² = 0.7517), confirmando que combinar arquitecturas complementarias aporta una mejora real, de alrededor de +3 puntos porcentuales de varianza explicada.
- **M3 EfficientNetB0 falló** en el escenario Petrosian (R² ≈ 0, equivalente a no predecir nada útil), por lo que quedó fuera de la combinación final.
- Los tres mejores ensambles (E2, E3, E4) empatan prácticamente en desempeño.

**Modelo final elegido: E2 (Promedio ponderado heterogéneo).** Alcanza el mayor R² (0.7817) y el menor RMSE (0.4702 dex), con MAE ≈ 0.354 dex y bias ≈ +0.008 dex (sesgo global esencialmente nulo). Se prefiere sobre los métodos de *stacking* porque, con un desempeño equivalente, es **más simple e interpretable**: no requiere entrenar un meta-modelo adicional, sino solo aplicar tres pesos fijos, lo que facilita reproducirlo y auditarlo. En resumen, explica **~78 % de la variabilidad de la masa estelar** a partir únicamente de imágenes.

---

## 8. Análisis diagnóstico (los siete gráficos)

La última sección examina el comportamiento del modelo final con una batería de gráficos. Cada uno responde a una pregunta astronómicamente pertinente:

1. **Predicho vs. real.** La nube de puntos sigue la diagonal, pero la pendiente de regresión observada es 0.763 (< 1). Esto revela una **compresión de rango**: el modelo tiende a subestimar las galaxias más masivas y sobreestimar las menos masivas, "encogiendo" sus predicciones hacia el valor medio. Es un comportamiento esperado en regresión sobre imágenes.

2. **Distribución de residuos.** Los residuos son aproximadamente normales y centrados en cero (confirmando bias despreciable), con una cola izquierda algo más pesada de lo normal: hay algunos casos de sobreestimación grande.

3. **Residuos vs. valores predichos.** Muestra un patrón sistemático (heterocedasticidad): el error no es uniforme, sino que crece hacia los extremos del rango de masa, coherente con la compresión detectada en el gráfico 1.

4. **Densidades real vs. predicha (KDE).** Las medias coinciden (Δμ ≈ 0), pero la distribución predicha es más estrecha (σ_pred = 0.868 frente a σ_real = 1.006, ~14 % menos dispersión). Los extremos del rango están subrepresentados en las predicciones — de nuevo, la regresión "hacia la media".

5. **Error absoluto por quintil de masa.** Confirma cuantitativamente que el error es mayor en los quintiles extremos y menor en el rango de masas más poblado del catálogo MaNGA, donde el modelo dispone de más ejemplos para aprender.

6. **Distribución acumulada del error (CDF).** Reporta qué fracción de predicciones cae bajo umbrales de precisión. El umbral de **0.3 dex** es la referencia habitual de precisión aceptable para estimaciones fotométricas de masa estelar; el gráfico muestra qué porcentaje de galaxias se predice dentro de ese margen.

7. **Comparación de R² entre todos los modelos.** Un resumen visual de la tabla anterior, con el modelo final destacado.

---

## 9. Conclusiones del proyecto

- Las imágenes astronómicas **sí codifican información física recuperable**: es posible inferir la masa estelar de una galaxia con precisión aceptable para análisis exploratorio, usando solo su apariencia visual.
- Las estrategias de **ensamble superan consistentemente** a los modelos individuales, aprovechando fortalezas complementarias entre arquitecturas.
- El modelo es **más robusto en el rango de masas frecuente** y menos preciso en los extremos de la distribución, una limitación bien caracterizada por los diagnósticos.
- El enfoque es **extensible a otras variables objetivo**: la estructura del problema (imagen → propiedad física) permanece idéntica, por lo que la misma metodología podría inferir magnitud fotométrica (`modelMag_r`), índices morfológicos (C, A, S) o indicadores de formación estelar (`log_SFR`).
- Aunque se entrenó con imágenes de **SUBARU**, el enfoque podría transferirse a datos de telescopios de nueva generación como el **Observatorio Vera C. Rubin** mediante calibración fotométrica y ajuste fino (*fine-tuning*), aprovechando su mayor resolución y profundidad para escalar a catálogos de millones de galaxias.

---

## 10. Estructura del notebook

| Sección | Contenido |
|---------|-----------|
| Importación y configuración | Librerías, semillas de reproducibilidad, creación de carpetas de salida. |
| Preprocesamiento del catálogo | Limpieza, transformación y normalización de `inferencia.csv`. |
| Dataset supervisado | Enlace imagen↔`LogMass`, partición train/val/test, carga de imágenes. |
| Funciones utilitarias | Evaluación de regresión, predicción, entrenamiento y gráficas. |
| Recuperación de modelos | Carga de M0–M3 en sus tres variantes de recorte. |
| Ensambles E1–E4 | Promedio simple, ponderado y *stacking* (lineal y Ridge). |
| Comparación y selección | Tabla comparativa y elección del modelo final (E2). |
| Análisis de rendimiento | Los siete gráficos diagnósticos. |
| Conclusiones | Síntesis y líneas de trabajo futuro. |

---

## 11. Cómo reproducirlo

**Requisitos.** Python 3, con `tensorflow`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn` y `scipy`. Opcionalmente `keras-tuner`.

**Insumos esperados en el directorio de trabajo:**
- `inferencia.csv` (catálogo).
- Carpeta de imágenes `.jpg` (una por galaxia; ajustar la ruta `image_dir` al entorno local).
- Carpetas `models/`, `models_petro/` y `models_sersic_ba/` con los modelos `.keras` de la fase anterior.

**Nota práctica.** El notebook contiene rutas absolutas locales (por ejemplo, la carpeta de imágenes). Antes de ejecutarlo en otro entorno hay que actualizar esas rutas. Las predicciones intermedias se guardan en `predictions_avance5_petro/`, lo que permite regenerar los gráficos sin recalcular las redes.

**Glosario rápido de términos algorítmicos**

| Término | Significado en una línea |
|---------|--------------------------|
| CNN | Red neuronal convolucional; extrae patrones visuales de la imagen. |
| Regresión | Predecir un número continuo (aquí, `LogMass`). |
| Ensamble | Combinar varios modelos en una predicción conjunta. |
| *Stacking* | Entrenar un modelo sobre las salidas de otros modelos. |
| Ridge / regularización L2 | Regresión que penaliza coeficientes grandes para ganar estabilidad. |
| Hiperparámetro | Decisión de diseño fijada antes de entrenar. |
| Estandarizar | Reescalar a media 0 y desviación 1. |
| Yeo-Johnson | Transformación que simetriza distribuciones sesgadas. |
| Train / val / test | Subconjuntos para aprender / ajustar / evaluar a ciegas. |
| Semilla (*seed*) | Valor fijo que hace reproducible cualquier proceso aleatorio. |
| R² | Fracción de varianza explicada (0 = trivial, 1 = perfecto). |
| *Fine-tuning* | Reajustar un modelo entrenado a un dominio de datos nuevo. |
