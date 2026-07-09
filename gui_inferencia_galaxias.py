#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
========================================================================
  Inferencia de masa estelar galáctica (LogMass) a partir de imágenes
  Proyecto Integrador · Equipo 61 · Tec de Monterrey
========================================================================

Interfaz gráfica de escritorio para investigadores. Carga los modelos
base entrenados en el escenario Petrosian (M0–M3), permite seleccionar
una imagen de galaxia y muestra la predicción de LogMass de cada modelo
y del ensamble final recomendado (E2 · Weighted Average Heterogéneo).

USO
---
    python gui_inferencia_galaxias.py

REQUISITOS
----------
    pip install tensorflow pillow pandas numpy

INSUMOS ESPERADOS (ver sección CONFIG más abajo)
------------------------------------------------
    - Carpeta 'models_petro/' con los archivos .keras de M0–M3.
    - 'inferencia.csv' (opcional) para convertir a unidades físicas.
      Si no está presente, la app muestra el valor normalizado.

Las rutas pueden ajustarse en el diccionario CONFIG o, si no se
encuentran al iniciar, la aplicación pedirá seleccionarlas.
"""

import os
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox


# ======================================================================
#  CONFIGURACIÓN
# ======================================================================

CONFIG = {
    # Carpeta con los modelos .keras entrenados
    "models_dir": "models_petro",
    # Catálogo para obtener media/desv. de LogMass (conversión a físico).
    # Si no existe, se muestran valores normalizados.
    "inferencia_csv": "inferencia.csv",
    # Tamaño de entrada de los modelos (idéntico al entrenamiento)
    "img_size": (224, 224),
    # Pesos del ensamble final E2 (deben sumar 1.0)
    "ensemble_weights": {"M0": 0.30, "M1": 0.20, "M2": 0.50},
}

# Definición de los modelos: clave -> (nombre de archivo, arquitectura)
MODEL_FILES = {
    "M0": ("M0_CNN_Baseline_petro.keras", "CNN Baseline"),
    "M1": ("M1_CNN_Tuned_petro.keras",    "CNN Tuned"),
    "M2": ("M2_ResNet_Custom.keras",      "ResNet Custom"),
    "M3": ("M3_EfficientNetB0.keras",     "EfficientNetB0"),
}

# Modelos marcados como NO confiables (no convergieron en Petrosian)
UNRELIABLE = {"M3"}

# Paleta
C_BG      = "#0f172a"   # fondo
C_PANEL   = "#1e293b"   # paneles
C_TEXT    = "#e2e8f0"   # texto
C_MUTED   = "#94a3b8"   # texto secundario
C_ACCENT  = "#38bdf8"   # acento
C_OK      = "#22c55e"   # ensamble / correcto
C_WARN    = "#f59e0b"   # advertencia


# ======================================================================
#  LÓGICA DE INFERENCIA (sin dependencia de la GUI)
# ======================================================================

class InferenceEngine:
    """Carga los modelos y ejecuta predicciones. TensorFlow se importa
    de forma diferida para que la ventana aparezca de inmediato."""

    def __init__(self, config):
        self.config = config
        self.models = {}          # clave -> modelo keras
        self.logmass_mean = None  # media de LogMass (para inverso)
        self.logmass_std = None   # desv. estándar de LogMass
        self.ready = False

    # --- Estadísticas para convertir a unidades físicas ---------------
    def load_logmass_stats(self):
        """Lee inferencia.csv y calcula media/desv. de LogMass.
        Usa la misma convención (pandas) que inverse_logmass_scaled
        en los notebooks del proyecto."""
        csv_path = Path(self.config["inferencia_csv"])
        if not csv_path.exists():
            return False
        try:
            import pandas as pd
            df = pd.read_csv(csv_path)
            self.logmass_mean = float(df["LogMass"].mean())
            self.logmass_std = float(df["LogMass"].std())
            return True
        except Exception:
            traceback.print_exc()
            return False

    def inverse_logmass_scaled(self, y_scaled):
        """Convierte una predicción normalizada a LogMass físico."""
        if self.logmass_mean is None or self.logmass_std is None:
            return None
        return y_scaled * self.logmass_std + self.logmass_mean

    # --- Carga de modelos --------------------------------------------
    def load_models(self, progress_cb=None):
        """Carga los modelos .keras disponibles. progress_cb(msg) es
        un callback opcional para reportar avance a la GUI."""
        import tensorflow as tf  # import diferido

        # Silenciar logs verbosos de TensorFlow
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

        models_dir = Path(self.config["models_dir"])
        loaded = []
        for key, (fname, arch) in MODEL_FILES.items():
            path = models_dir / fname
            if not path.exists():
                if progress_cb:
                    progress_cb(f"⚠ No se encontró {fname} — se omite {key}.")
                continue
            if progress_cb:
                progress_cb(f"Cargando {key} ({arch})…")
            try:
                # Las capas de aumento de datos quedan inactivas en
                # inferencia; no se requieren custom_objects.
                self.models[key] = tf.keras.models.load_model(path, compile=False)
                loaded.append(key)
            except Exception as e:
                if progress_cb:
                    progress_cb(f"✗ Error al cargar {key}: {e}")
                traceback.print_exc()

        self.ready = len(loaded) > 0
        return loaded

    # --- Preprocesamiento (idéntico al entrenamiento) -----------------
    def preprocess(self, image_path):
        """Decodifica, redimensiona a 224x224 y normaliza a [0,1].
        Replica exactamente el pipeline del notebook de entrenamiento."""
        import tensorflow as tf
        raw = tf.io.read_file(str(image_path))
        # decode_image acepta jpg/png/bmp; equivalente a decode_jpeg en JPEG
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, self.config["img_size"])
        img = img / 255.0
        return tf.expand_dims(img, axis=0)  # dimensión de lote

    # --- Predicción ---------------------------------------------------
    def predict(self, image_path):
        """Devuelve un dict con la predicción de cada modelo y del
        ensamble E2, en escala normalizada y (si es posible) física."""
        x = self.preprocess(image_path)

        results = {}
        for key, model in self.models.items():
            y_norm = float(model.predict(x, verbose=0).flatten()[0])
            results[key] = {
                "arch": MODEL_FILES[key][1],
                "norm": y_norm,
                "phys": self.inverse_logmass_scaled(y_norm),
                "reliable": key not in UNRELIABLE,
            }

        # Ensamble final E2 (solo si están los tres modelos que lo forman)
        w = self.config["ensemble_weights"]
        if all(k in results for k in w):
            y_ens = sum(w[k] * results[k]["norm"] for k in w)
            results["E2"] = {
                "arch": "Weighted Average (0.30·M0 + 0.20·M1 + 0.50·M2)",
                "norm": y_ens,
                "phys": self.inverse_logmass_scaled(y_ens),
                "reliable": True,
                "is_ensemble": True,
            }
        return results


# ======================================================================
#  INTERFAZ GRÁFICA
# ======================================================================

class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Inferencia de LogMass — Equipo 61")
        self.geometry("880x600")
        self.minsize(820, 560)
        self.configure(bg=C_BG)

        self.engine = InferenceEngine(CONFIG)
        self.current_image = None
        self._photo = None  # referencia para evitar recolección de basura

        self._verify_paths()
        self._build_style()
        self._build_ui()

        # Cargar modelos en segundo plano
        self._set_status("Iniciando… cargando modelos.", C_MUTED)
        threading.Thread(target=self._load_models_worker, daemon=True).start()

    # --- Verificación de rutas al iniciar ----------------------------
    def _verify_paths(self):
        if not Path(CONFIG["models_dir"]).exists():
            messagebox.showinfo(
                "Seleccionar carpeta de modelos",
                "No se encontró la carpeta de modelos por defecto "
                f"('{CONFIG['models_dir']}').\n\n"
                "Selecciona la carpeta que contiene los archivos .keras.",
            )
            chosen = filedialog.askdirectory(title="Carpeta con los modelos .keras")
            if chosen:
                CONFIG["models_dir"] = chosen

    # --- Estilos ------------------------------------------------------
    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview",
                        background=C_PANEL, fieldbackground=C_PANEL,
                        foreground=C_TEXT, rowheight=30, borderwidth=0)
        style.configure("Treeview.Heading",
                        background=C_BG, foreground=C_ACCENT,
                        font=("Helvetica", 10, "bold"))
        style.map("Treeview", background=[("selected", "#334155")])

    # --- Construcción de la interfaz ---------------------------------
    def _build_ui(self):
        # Encabezado
        header = tk.Frame(self, bg=C_BG)
        header.pack(fill="x", padx=20, pady=(16, 8))
        tk.Label(header, text="Inferencia de masa estelar (LogMass)",
                 bg=C_BG, fg=C_TEXT,
                 font=("Helvetica", 16, "bold")).pack(anchor="w")
        tk.Label(header,
                 text="Selecciona la imagen de una galaxia para estimar su LogMass "
                      "con los modelos M0–M3 y el ensamble final.",
                 bg=C_BG, fg=C_MUTED, font=("Helvetica", 10)).pack(anchor="w")

        # Cuerpo: panel izquierdo (imagen) + derecho (resultados)
        body = tk.Frame(self, bg=C_BG)
        body.pack(fill="both", expand=True, padx=20, pady=8)

        # ---- Panel izquierdo: imagen ----
        left = tk.Frame(body, bg=C_PANEL, width=300)
        left.pack(side="left", fill="y", padx=(0, 12))
        left.pack_propagate(False)

        self.preview = tk.Label(left, text="Sin imagen",
                                bg="#0b1220", fg=C_MUTED,
                                width=34, height=15)
        self.preview.pack(padx=14, pady=14)

        self.btn_load = tk.Button(left, text="📂  Seleccionar imagen",
                                  command=self.on_select_image,
                                  bg=C_ACCENT, fg="#082f49",
                                  font=("Helvetica", 11, "bold"),
                                  relief="flat", activebackground="#7dd3fc",
                                  cursor="hand2", state="disabled")
        self.btn_load.pack(fill="x", padx=14, pady=(0, 6))

        self.lbl_file = tk.Label(left, text="", bg=C_PANEL, fg=C_MUTED,
                                 wraplength=270, font=("Helvetica", 9))
        self.lbl_file.pack(padx=14, pady=(0, 12))

        # ---- Panel derecho: resultado destacado + tabla ----
        right = tk.Frame(body, bg=C_BG)
        right.pack(side="left", fill="both", expand=True)

        # Resultado destacado (ensamble)
        hero = tk.Frame(right, bg=C_PANEL)
        hero.pack(fill="x", pady=(0, 10))
        tk.Label(hero, text="ESTIMACIÓN FINAL (Ensamble E2)",
                 bg=C_PANEL, fg=C_MUTED,
                 font=("Helvetica", 9, "bold")).pack(anchor="w", padx=14, pady=(12, 0))
        self.lbl_hero = tk.Label(hero, text="—", bg=C_PANEL, fg=C_OK,
                                 font=("Helvetica", 26, "bold"))
        self.lbl_hero.pack(anchor="w", padx=14, pady=(0, 4))
        self.lbl_hero_sub = tk.Label(hero, text="", bg=C_PANEL, fg=C_MUTED,
                                     font=("Helvetica", 9))
        self.lbl_hero_sub.pack(anchor="w", padx=14, pady=(0, 12))

        # Tabla por modelo
        cols = ("modelo", "arq", "norm", "fisico", "nota")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=7)
        for c, txt, w, anchor in [
            ("modelo", "Modelo", 70, "w"),
            ("arq",    "Arquitectura", 150, "w"),
            ("norm",   "LogMass (norm.)", 110, "center"),
            ("fisico", "LogMass (físico)", 110, "center"),
            ("nota",   "Nota", 130, "w"),
        ]:
            self.tree.heading(c, text=txt)
            self.tree.column(c, width=w, anchor=anchor)
        self.tree.pack(fill="both", expand=True)
        self.tree.tag_configure("ensemble", foreground=C_OK,
                                font=("Helvetica", 10, "bold"))
        self.tree.tag_configure("warn", foreground=C_WARN)

        # Barra de estado
        self.status = tk.Label(self, text="", bg=C_BG, fg=C_MUTED,
                               anchor="w", font=("Helvetica", 9))
        self.status.pack(fill="x", padx=20, pady=(0, 10))

    # --- Utilidades de UI (siempre en el hilo principal vía after) ----
    def _set_status(self, msg, color=C_MUTED):
        self.after(0, lambda: self.status.config(text=msg, fg=color))

    # --- Carga de modelos (hilo de fondo) ----------------------------
    def _load_models_worker(self):
        has_csv = self.engine.load_logmass_stats()
        loaded = self.engine.load_models(
            progress_cb=lambda m: self._set_status(m, C_MUTED)
        )
        if not loaded:
            self._set_status("✗ No se cargó ningún modelo. Revisa la carpeta.",
                             C_WARN)
            return
        note = "" if has_csv else "  (sin inferencia.csv: se mostrará escala normalizada)"
        self._set_status(
            f"✓ Modelos cargados: {', '.join(loaded)}.{note}", C_OK)
        # Habilitar el botón de imagen
        self.after(0, lambda: self.btn_load.config(state="normal"))

    # --- Selección de imagen -----------------------------------------
    def on_select_image(self):
        path = filedialog.askopenfilename(
            title="Selecciona una imagen de galaxia",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp"),
                       ("Todos", "*.*")],
        )
        if not path:
            return
        self.current_image = path
        self.lbl_file.config(text=Path(path).name)
        self._show_preview(path)
        # Predecir automáticamente
        self._set_status("Procesando imagen…", C_MUTED)
        threading.Thread(target=self._predict_worker,
                         args=(path,), daemon=True).start()

    def _show_preview(self, path):
        try:
            from PIL import Image, ImageTk
            img = Image.open(path).convert("RGB")
            img.thumbnail((250, 250))
            self._photo = ImageTk.PhotoImage(img)
            self.preview.config(image=self._photo, text="")
        except Exception:
            self.preview.config(image="", text="(no se pudo previsualizar)")

    # --- Predicción (hilo de fondo) ----------------------------------
    def _predict_worker(self, path):
        try:
            results = self.engine.predict(path)
            self.after(0, lambda: self._show_results(results))
            self._set_status("✓ Predicción completada.", C_OK)
        except Exception as e:
            traceback.print_exc()
            self._set_status(f"✗ Error durante la predicción: {e}", C_WARN)
            self.after(0, lambda: messagebox.showerror(
                "Error", f"No se pudo procesar la imagen:\n{e}"))

    def _show_results(self, results):
        # Limpiar tabla
        for row in self.tree.get_children():
            self.tree.delete(row)

        def fmt(v):
            return f"{v:+.3f}" if v is not None else "—"

        # Filas de modelos individuales (orden fijo)
        for key in ("M0", "M1", "M2", "M3"):
            if key not in results:
                continue
            r = results[key]
            nota = "No confiable (no convergió)" if not r["reliable"] else ""
            tags = ("warn",) if not r["reliable"] else ()
            self.tree.insert("", "end", tags=tags, values=(
                key, r["arch"], fmt(r["norm"]), fmt(r["phys"]), nota))

        # Fila del ensamble
        if "E2" in results:
            r = results["E2"]
            self.tree.insert("", "end", tags=("ensemble",), values=(
                "E2", "Weighted Average", fmt(r["norm"]),
                fmt(r["phys"]), "★ Modelo final"))
            # Resultado destacado
            if r["phys"] is not None:
                self.lbl_hero.config(text=f"LogMass = {r['phys']:.3f}")
                self.lbl_hero_sub.config(
                    text=f"Valor normalizado: {r['norm']:+.3f}  ·  "
                         f"Ensamble de M0, M1 y M2")
            else:
                self.lbl_hero.config(text=f"{r['norm']:+.3f}")
                self.lbl_hero_sub.config(
                    text="Escala normalizada (agrega inferencia.csv "
                         "para unidades físicas)")


# ======================================================================
if __name__ == "__main__":
    app = App()
    app.mainloop()
