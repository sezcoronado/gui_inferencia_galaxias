# Carpeta `predictions_petro/` — Modelos y predicciones

Esta carpeta contiene las **predicciones de masa estelar (`LogMass`)** generadas por los cuatro modelos base del proyecto, entrenados sobre imágenes recortadas con criterio Petrosian. Estos archivos son el insumo directo de la fase de ensambles.

Todas las predicciones están en la **escala normalizada** de `LogMass` (media 0, desviación 1) y expresadas en *dex*.

---

## Los cuatro modelos

| Clave | Nombre | En una frase | R² (test) |
|-------|--------|--------------|:---------:|
| **M0** | CNN Baseline | Red convolucional sencilla construida desde cero; punto de referencia mínimo. | 0.7146 |
| **M1** | CNN Tuned | La misma familia que M0, con hiperparámetros optimizados por búsqueda en rejilla. | 0.7100 |
| **M2** | ResNet Custom | Red residual (con "conexiones de salto") construida desde cero; **mejor modelo individual**. | **0.7517** |
| **M3** | EfficientNetB0 | Red preentrenada en ImageNet con aprendizaje por transferencia; **no convergió** en este escenario. | −0.0007 |

Notas rápidas:

- **M2 (ResNet Custom)** es el más preciso: explica ~75 % de la variabilidad de la masa estelar y tiene el menor error (RMSE ≈ 0.50 dex).
- **M0 y M1** son sólidos y muy parecidos en R² (~0.71); M0 arrastra un sesgo positivo apreciable (+0.16 dex, subestima), mientras que M1 está casi sin sesgo.
- **M3** rinde como predecir siempre el promedio (R² ≈ 0): el aprendizaje por transferencia desde ImageNet no se adaptó a las imágenes Petrosian. Por eso queda **excluido de los ensambles**.
- M0, M1 y M2 son suficientemente complementarios como para que su combinación en ensamble supere a cualquiera de ellos por separado.

---

## Organización de los archivos

Cada modelo aporta cuatro archivos `.npy` (arreglos de NumPy), siguiendo el patrón `M{n}_{contenido}.npy`:

| Sufijo del archivo | Qué contiene |
|--------------------|--------------|
| `MX_y_val.npy` | Valores **reales** de `LogMass` en el conjunto de **validación**. |
| `MX_y_pred_val.npy` | Valores **predichos** por el modelo X en validación. |
| `MX_y_test.npy` | Valores **reales** de `LogMass` en el conjunto de **prueba**. |
| `MX_y_pred_test.npy` | Valores **predichos** por el modelo X en prueba. |

donde `X` es `0`, `1`, `2` o `3`.

Detalles útiles:

- **Validación:** ~1 500 galaxias · **Prueba:** ~1 501 galaxias.
- Los valores *reales* (`y_val`, `y_test`) son **idénticos entre los cuatro modelos**, porque todos se evaluaron sobre exactamente la misma partición (semilla fija). Esto permite comparar predicciones directamente y combinarlas en un ensamble sin desalinear ejemplos.
- Los archivos de **validación** sirven para *ajustar* el ensamble (por ejemplo, elegir pesos o entrenar un meta-modelo); los de **prueba** se reservan para la evaluación final a ciegas.

---

## Cómo leer una predicción

```python
import numpy as np
from sklearn.metrics import r2_score

y_real  = np.load("predictions_petro/M2_y_test.npy")       # valores reales
y_pred  = np.load("predictions_petro/M2_y_pred_test.npy")  # predicciones de M2

print("R² de M2:", r2_score(y_real, y_pred))
```

Para volver a **unidades físicas** de `LogMass`, hay que deshacer la normalización con la media y desviación estándar originales del catálogo (`y_real * std + mean`), disponibles en el notebook de entrenamiento mediante la función `inverse_logmass_scaled`.
