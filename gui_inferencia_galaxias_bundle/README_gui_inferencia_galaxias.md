# Guía de uso — Interfaz de inferencia de LogMass

**Aplicación:** `gui_inferencia_galaxias.py`
**Proyecto Integrador · Equipo 61 · Tec de Monterrey**

Esta guía explica, paso a paso, cómo instalar y usar la interfaz gráfica para estimar la masa estelar (`LogMass`) de una galaxia a partir de su imagen. Está pensada para investigadores; no se requiere experiencia en programación para utilizarla.

---

## 1. ¿Qué hace esta aplicación?

Abre una ventana de escritorio en la que puedes **seleccionar la imagen de una galaxia** y obtener, de forma automática, la estimación de su `LogMass` según:

- Los **cuatro modelos base** entrenados (M0, M1, M2 y M3), cada uno por separado.
- El **ensamble final E2** (el modelo recomendado del proyecto), que combina M0, M1 y M2 con pesos 0.30, 0.20 y 0.50.

El resultado se muestra tanto en **escala normalizada** como en **unidades físicas** de `LogMass`.

---

## 2. Requisitos previos

Necesitas **Python 3** instalado, junto con algunas librerías. Todo se instala en un solo paso (ver la sección siguiente):

- `tensorflow` — ejecuta los modelos.
- `pillow` — muestra la vista previa de la imagen.
- `pandas` y `numpy` — manejo de datos.
- `tkinter` — la ventana gráfica (viene incluido con Python en Windows y macOS; en Linux, si falta, se instala con `sudo apt-get install python3-tk`).

---

## 3. Instalación

1. Coloca en una misma carpeta los siguientes elementos:
   - `gui_inferencia_galaxias.py` (la aplicación).
   - `requirements.txt` (lista de dependencias).
   - La carpeta `models_petro/` con los modelos (ver sección 4).
   - `inferencia.csv` (opcional, ver sección 4).

2. Abre una terminal en esa carpeta e instala las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

   *(La primera vez puede tardar varios minutos, ya que TensorFlow es una librería grande.)*

---

## 4. Archivos que necesita la aplicación

### Carpeta de modelos (obligatoria)

La aplicación busca una carpeta llamada `models_petro/` que contenga los cuatro modelos entrenados, con estos nombres exactos:

| Archivo | Modelo |
|---------|--------|
| `M0_CNN_Baseline_petro.keras` | M0 — CNN Baseline |
| `M1_CNN_Tuned_petro.keras` | M1 — CNN Tuned |
| `M2_ResNet_Custom.keras` | M2 — ResNet Custom |
| `M3_EfficientNetB0.keras` | M3 — EfficientNetB0 |

Si la carpeta no está en la ubicación esperada, **al iniciar la aplicación te pedirá seleccionarla** con un explorador de archivos. La app funciona aunque falte algún modelo (simplemente lo omite y lo indica en la barra de estado), pero para calcular el ensamble E2 necesita M0, M1 y M2.

### Catálogo `inferencia.csv` (opcional)

Si colocas `inferencia.csv` en la misma carpeta, la aplicación podrá convertir las predicciones a **unidades físicas** de `LogMass`. Si no está presente, todo funciona igual, pero los resultados se muestran solo en **escala normalizada** (la barra de estado te lo advertirá).

---

## 5. Cómo ejecutar la aplicación

En la terminal, dentro de la carpeta del proyecto:

```bash
python gui_inferencia_galaxias.py
```

Se abrirá la ventana. En la parte inferior verás una **barra de estado** que informa el progreso: primero "cargando modelos", y luego "✓ Modelos cargados". El botón para seleccionar imagen permanece deshabilitado hasta que la carga termina (unos segundos).

---

## 6. Uso paso a paso

1. **Espera a que los modelos carguen.** Cuando la barra de estado muestre `✓ Modelos cargados`, el botón azul se activará.

2. **Pulsa "📂 Seleccionar imagen"** y elige el archivo de la galaxia. Se aceptan formatos `.jpg`, `.jpeg`, `.png` y `.bmp`.

   > Para resultados coherentes con el entrenamiento, usa imágenes con el **mismo tipo de recorte Petrosian** con el que se entrenaron los modelos.

3. **La predicción se ejecuta automáticamente.** Verás la vista previa de la imagen a la izquierda y, tras un momento de procesamiento, los resultados a la derecha.

4. **Para analizar otra galaxia**, simplemente vuelve a pulsar "Seleccionar imagen".

---

## 7. Cómo leer los resultados

La ventana muestra dos zonas de resultados:

### Estimación final destacada (arriba)

En grande y en verde aparece el valor del **ensamble E2**, que es la estimación recomendada del proyecto. Debajo se indica su valor normalizado. Este es el número que deberías reportar como resultado principal.

### Tabla por modelo (abajo)

Una fila por cada modelo, con las columnas:

| Columna | Significado |
|---------|-------------|
| **Modelo** | Clave del modelo (M0–M3, o E2 para el ensamble). |
| **Arquitectura** | Tipo de red. |
| **LogMass (norm.)** | Predicción en escala normalizada (media 0, desviación 1). |
| **LogMass (físico)** | Predicción convertida a unidades físicas (solo si `inferencia.csv` está disponible). |
| **Nota** | Observaciones. |

Elementos a tener en cuenta:

- La fila **E2** aparece resaltada en verde y marcada con "★ Modelo final": es la combinación de M0, M1 y M2, y es la más confiable.
- La fila **M3** aparece en ámbar con la nota **"No confiable (no convergió)"**. El modelo EfficientNetB0 no aprendió correctamente en el escenario Petrosian, por lo que su predicción **no debe usarse**. Se muestra solo por completitud.
- Si no cargaste `inferencia.csv`, la columna "LogMass (físico)" mostrará "—" y el valor destacado estará en escala normalizada.

---

## 8. Ajustes opcionales

Si necesitas cambiar rutas o parámetros, edita el diccionario `CONFIG` al inicio del archivo `gui_inferencia_galaxias.py`:

```python
CONFIG = {
    "models_dir": "models_petro",       # carpeta de los modelos .keras
    "inferencia_csv": "inferencia.csv", # catálogo para unidades físicas
    "img_size": (224, 224),             # tamaño de entrada (no modificar)
    "ensemble_weights": {"M0": 0.30, "M1": 0.20, "M2": 0.50},
}
```

**No modifiques `img_size`**: 224×224 es el tamaño con el que se entrenaron los modelos; cambiarlo invalidaría las predicciones. Los pesos del ensamble deben sumar 1.0.

---

## 9. Solución de problemas

| Situación | Causa probable / solución |
|-----------|---------------------------|
| "No se cargó ningún modelo" | La carpeta seleccionada no contiene los `.keras`, o los nombres no coinciden con los de la sección 4. |
| La columna "LogMass (físico)" muestra "—" | Falta `inferencia.csv`. Colócalo en la carpeta para habilitar la conversión a unidades físicas. |
| La primera predicción tarda unos segundos | Es normal: TensorFlow prepara el modelo la primera vez. Las siguientes son más rápidas. |
| `ModuleNotFoundError: No module named 'tkinter'` | En Linux: `sudo apt-get install python3-tk`. En Windows/macOS suele venir incluido con Python. |
| No se puede previsualizar la imagen | El formato no es compatible o el archivo está dañado. Prueba con un `.jpg`. |
| La ventana no responde durante la predicción | La app usa procesamiento en segundo plano; espera a que la barra de estado muestre "✓ Predicción completada". |

---

## 10. (Opcional) Convertir la aplicación en un ejecutable

Si quieres distribuir un ejecutable que no requiera instalar Python, usa **PyInstaller** en la máquina destino:

```bash
pip install pyinstaller
pyinstaller --onefile --windowed gui_inferencia_galaxias.py
```

El ejecutable quedará en la carpeta `dist/`. Consideraciones:

- PyInstaller debe ejecutarse **en cada sistema operativo por separado** (no genera ejecutables para otro sistema).
- El archivo resultante será **grande** (cientos de MB), porque incluye TensorFlow.
- Coloca la carpeta `models_petro/` y `inferencia.csv` junto al ejecutable, o inclúyelos con la opción `--add-data`.

---

## Resumen rápido

```
1. pip install -r requirements.txt
2. Asegúrate de tener models_petro/ (y opcionalmente inferencia.csv)
3. python gui_inferencia_galaxias.py
4. Espera "✓ Modelos cargados" → Seleccionar imagen → leer el valor E2
```
