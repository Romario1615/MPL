#!/usr/bin/env python3
"""
Tarea Práctica 1 U2 — Red Neuronal MLP para z = x² + y²
Interfaz gráfica oscura con PyQt5 + TensorFlow + Matplotlib

Requisitos:
    pip install pyqt5 tensorflow matplotlib numpy
"""

import sys
import numpy as np

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QPushButton, QLabel, QSpinBox,
    QTextEdit, QTabWidget, QProgressBar, QLineEdit,
    QTableWidget, QTableWidgetItem, QHeaderView, QSizePolicy,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QFont

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras import backend as K


# ══════════════════════════════════════════════════════════
#  PALETA DE COLORES
# ══════════════════════════════════════════════════════════
BG      = "#0d1117"
SURF    = "#161b22"
BORDER  = "#30363d"
MUTED   = "#21262d"
TEXT    = "#e6edf3"
BLUE    = "#58a6ff"
GREEN   = "#3fb950"
YELLOW  = "#d29922"
RED     = "#f85149"
ACCENT  = "#1f6feb"
PURPLE  = "#8957e5"


# ══════════════════════════════════════════════════════════
#  HOJA DE ESTILOS
# ══════════════════════════════════════════════════════════
QSS = f"""
QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
}}
QGroupBox {{
    background-color: {SURF};
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 14px;
    padding: 14px 10px 10px 10px;
    font-weight: bold;
    color: {BLUE};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}}
QPushButton {{
    background-color: {ACCENT};
    color: #fff;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: bold;
}}
QPushButton:hover   {{ background-color: #388bfd; }}
QPushButton:pressed {{ background-color: #1158c7; }}
QPushButton:disabled {{ background-color: {MUTED}; color: #484f58; }}
QPushButton#btn_train            {{ background-color: #238636; }}
QPushButton#btn_train:hover      {{ background-color: #2ea043; }}
QPushButton#btn_train:disabled   {{ background-color: {MUTED}; color: #484f58; }}
QPushButton#btn_predict          {{ background-color: {PURPLE}; }}
QPushButton#btn_predict:hover    {{ background-color: #9e6fe8; }}
QPushButton#btn_predict:disabled {{ background-color: {MUTED}; color: #484f58; }}
QSpinBox, QLineEdit {{
    background-color: {MUTED};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 5px 8px;
    color: {TEXT};
}}
QSpinBox:focus, QLineEdit:focus {{ border: 1px solid {BLUE}; }}
QTextEdit {{
    background-color: {SURF};
    border: 1px solid {BORDER};
    border-radius: 5px;
    color: {TEXT};
    padding: 8px;
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    background-color: {SURF};
    border-radius: 6px;
}}
QTabBar::tab {{
    background-color: {MUTED};
    color: #8b949e;
    padding: 9px 18px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    margin-right: 2px;
}}
QTabBar::tab:selected      {{ background-color: {SURF}; color: {BLUE}; font-weight: bold; }}
QTabBar::tab:hover:!selected {{ background-color: {BORDER}; color: {TEXT}; }}
QProgressBar {{
    background-color: {MUTED};
    border: 1px solid {BORDER};
    border-radius: 5px;
    text-align: center;
    color: {TEXT};
    font-weight: bold;
    min-height: 18px;
}}
QProgressBar::chunk {{ background-color: #238636; border-radius: 4px; }}
QTableWidget {{
    background-color: {SURF};
    border: 1px solid {BORDER};
    color: {TEXT};
    gridline-color: {BORDER};
    border-radius: 5px;
}}
QTableWidget::item:selected {{ background-color: {ACCENT}; }}
QHeaderView::section {{
    background-color: {MUTED};
    color: #8b949e;
    padding: 6px;
    border: 1px solid {BORDER};
    font-weight: bold;
}}
QScrollBar:vertical {{
    background-color: {SURF};
    width: 10px;
    border-radius: 5px;
}}
QScrollBar::handle:vertical {{
    background-color: {BORDER};
    border-radius: 5px;
    min-height: 20px;
}}
QScrollBar::handle:vertical:hover {{ background-color: #484f58; }}
QScrollBar:horizontal {{
    background-color: {SURF};
    height: 10px;
}}
QScrollBar::handle:horizontal {{
    background-color: {BORDER};
    border-radius: 5px;
}}
"""

# ══════════════════════════════════════════════════════════
#  RCPARAMS DE MATPLOTLIB (MODO OSCURO GLOBAL)
# ══════════════════════════════════════════════════════════
plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   SURF,
    "axes.edgecolor":   BORDER,
    "axes.labelcolor":  TEXT,
    "xtick.color":      TEXT,
    "ytick.color":      TEXT,
    "text.color":       TEXT,
    "grid.color":       MUTED,
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "legend.facecolor": BG,
    "legend.edgecolor": BORDER,
    "font.size":        10,
})


# ══════════════════════════════════════════════════════════
#  HILO DE ENTRENAMIENTO (no bloquea la UI)
# ══════════════════════════════════════════════════════════
class TrainingThread(QThread):
    epoch_done = pyqtSignal(int, float, float)   # época, train_loss, val_loss
    finished   = pyqtSignal(object)              # history
    errored    = pyqtSignal(str)

    def __init__(self, model, X_train, z_train, epochs, batch):
        super().__init__()
        self.model   = model
        self.X_train = X_train
        self.z_train = z_train
        self.epochs  = epochs
        self.batch   = batch

    def run(self):
        try:
            sig = self.epoch_done

            class CB(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    sig.emit(epoch + 1,
                             logs.get("loss", 0.0),
                             logs.get("val_loss", 0.0))

            history = self.model.fit(
                self.X_train, self.z_train,
                epochs=self.epochs,
                batch_size=self.batch,
                validation_split=0.2,
                callbacks=[CB()],
                verbose=0,
            )
            self.finished.emit(history)
        except Exception as exc:
            self.errored.emit(str(exc))


# ══════════════════════════════════════════════════════════
#  CANVAS MATPLOTLIB REUTILIZABLE
# ══════════════════════════════════════════════════════════
class Canvas(FigureCanvas):
    def __init__(self, projection=None):
        self._proj = projection
        self.fig = Figure(facecolor=BG)
        self.ax  = self._new_ax()
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def _new_ax(self):
        if self._proj == "3d":
            ax = self.fig.add_subplot(111, projection="3d")
            self._style_3d(ax)
        else:
            ax = self.fig.add_subplot(111)
        return ax

    @staticmethod
    def _style_3d(ax):
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor(SURF)
            pane.set_edgecolor(BORDER)
        ax.set_facecolor(SURF)

    def reset(self):
        """Recrea los ejes para eliminar colorbars y decoraciones antiguas."""
        self.fig.clear()
        self.ax = self._new_ax()

    def redraw(self):
        try:
            self.fig.tight_layout(pad=0.6)
        except Exception:
            pass
        self.draw()


# ══════════════════════════════════════════════════════════
#  VENTANA PRINCIPAL
# ══════════════════════════════════════════════════════════
class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Red Neuronal MLP  —  z = x² + y²  ·  Tarea Práctica U2")
        self.setMinimumSize(1320, 820)
        self.setStyleSheet(QSS)

        # Estado de la aplicación
        self.X = self.z = None
        self.X_train = self.z_train = None
        self.X_test  = self.z_test  = None
        self.model   = None
        self.thread  = None
        self.losses  = {"train": [], "val": []}

        self._build_ui()
        self._interp("bienvenida")

    # ──────────────────────────────────────────
    #  CONSTRUCCIÓN DE LA INTERFAZ
    # ──────────────────────────────────────────
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(10, 10, 10, 10)
        h.setSpacing(12)
        h.addWidget(self._left_panel(), 0)
        h.addWidget(self._right_panel(), 1)

    # ── Panel izquierdo ───────────────────────
    def _left_panel(self):
        w = QWidget()
        w.setFixedWidth(345)
        col = QVBoxLayout(w)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(10)

        # Título
        lbl = QLabel("🧠  Red Neuronal MLP")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet(f"color:{BLUE};font-size:17px;font-weight:bold;")
        col.addWidget(lbl)
        sub = QLabel("Aproximación de   z = x² + y²")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color:#8b949e;font-size:13px;font-style:italic;")
        col.addWidget(sub)

        # ── Configuración ──
        g = QGroupBox("⚙  Configuración")
        gl = QGridLayout(g)
        gl.setSpacing(8)

        gl.addWidget(QLabel("Malla n × n  (total de muestras):"), 0, 0)
        self.sp_grid = QSpinBox()
        self.sp_grid.setRange(10, 30)
        self.sp_grid.setValue(16)
        self.sp_grid.setToolTip("Con n=16 → 256 pares (x,y). El mínimo es 200.")
        gl.addWidget(self.sp_grid, 0, 1)

        gl.addWidget(QLabel("Neuronas por capa oculta:"), 1, 0)
        self.sp_neurons = QSpinBox()
        self.sp_neurons.setRange(4, 128)
        self.sp_neurons.setValue(16)
        gl.addWidget(self.sp_neurons, 1, 1)

        gl.addWidget(QLabel("Épocas de entrenamiento:"), 2, 0)
        self.sp_epochs = QSpinBox()
        self.sp_epochs.setRange(50, 10000)
        self.sp_epochs.setValue(400)
        self.sp_epochs.setSingleStep(50)
        gl.addWidget(self.sp_epochs, 2, 1)

        gl.addWidget(QLabel("Batch size:"), 3, 0)
        self.sp_batch = QSpinBox()
        self.sp_batch.setRange(8, 128)
        self.sp_batch.setValue(16)
        self.sp_batch.setSingleStep(8)
        gl.addWidget(self.sp_batch, 3, 1)

        col.addWidget(g)

        # ── Botones ──
        self.btn_gen = QPushButton("📊   1.  Generar Datos")
        self.btn_gen.clicked.connect(self.on_generate)
        col.addWidget(self.btn_gen)

        self.btn_train = QPushButton("🚀   2.  Entrenar Modelo")
        self.btn_train.setObjectName("btn_train")
        self.btn_train.setEnabled(False)
        self.btn_train.clicked.connect(self.on_train)
        col.addWidget(self.btn_train)

        # ── Barra de progreso ──
        self.pbar = QProgressBar()
        self.pbar.setValue(0)
        self.pbar.setMaximum(self.sp_epochs.value())
        self.pbar.setFormat("Época  %v / %m")
        self.pbar.setVisible(False)
        col.addWidget(self.pbar)
        self.sp_epochs.valueChanged.connect(lambda v: self.pbar.setMaximum(v))

        # ── Métricas ──
        gm = QGroupBox("📈  Métricas — set de prueba")
        gml = QGridLayout(gm)
        gml.setSpacing(8)

        def metric_label():
            l = QLabel("—")
            l.setStyleSheet(f"color:{GREEN};font-weight:bold;font-size:14px;")
            return l

        gml.addWidget(QLabel("MSE (error cuadrático medio):"), 0, 0)
        self.lbl_mse = metric_label()
        gml.addWidget(self.lbl_mse, 0, 1)

        gml.addWidget(QLabel("MAE (error absoluto medio):"), 1, 0)
        self.lbl_mae = metric_label()
        gml.addWidget(self.lbl_mae, 1, 1)

        gml.addWidget(QLabel("Época actual:"), 2, 0)
        self.lbl_ep = QLabel("—")
        self.lbl_ep.setStyleSheet(f"color:{YELLOW};font-weight:bold;")
        gml.addWidget(self.lbl_ep, 2, 1)

        col.addWidget(gm)

        # ── Interpretación ──
        gi = QGroupBox("💡  Interpretación del resultado")
        gil = QVBoxLayout(gi)
        self.txt = QTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setMinimumHeight(200)
        self.txt.setFont(QFont("Segoe UI", 11))
        gil.addWidget(self.txt)
        col.addWidget(gi, 1)

        return w

    # ── Panel derecho (pestañas) ──────────────
    def _right_panel(self):
        w = QWidget()
        col = QVBoxLayout(w)
        col.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()

        # Tab 1 – Datos 3D
        self.cv_data = Canvas(projection="3d")
        self.tabs.addTab(self._wrap(self.cv_data), "📊  Datos 3D")

        # Tab 2 – Función de pérdida
        self.cv_loss = Canvas()
        self.tabs.addTab(self._wrap(self.cv_loss), "📉  Función de Pérdida")

        # Tab 3 – Comparación
        self.cv_comp = Canvas(projection="3d")
        self.tabs.addTab(self._wrap(self.cv_comp), "🔍  Comparación")

        # Tab 4 – Predicciones
        self.tabs.addTab(self._pred_tab(), "🎯  Predicciones")

        col.addWidget(self.tabs)
        return w

    @staticmethod
    def _wrap(canvas):
        w = QWidget()
        QVBoxLayout(w).addWidget(canvas)
        return w

    def _pred_tab(self):
        w = QWidget()
        col = QVBoxLayout(w)

        # Entrada manual
        gi = QGroupBox("Ingresar un par de entrada (x, y) para predecir z")
        row = QHBoxLayout(gi)
        row.addWidget(QLabel("x :"))
        self.inp_x = QLineEdit("3.0")
        self.inp_x.setFixedWidth(90)
        row.addWidget(self.inp_x)
        row.addWidget(QLabel("y :"))
        self.inp_y = QLineEdit("4.0")
        self.inp_y.setFixedWidth(90)
        row.addWidget(self.inp_y)
        self.btn_pred = QPushButton("Calcular predicción")
        self.btn_pred.setObjectName("btn_predict")
        self.btn_pred.setEnabled(False)
        self.btn_pred.clicked.connect(self.on_predict)
        row.addWidget(self.btn_pred)
        row.addStretch()
        col.addWidget(gi)

        # Tabla de resultados
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["x", "y", "z real  (x²+y²)", "z predicha", "error  %"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        col.addWidget(self.table)

        # Botón: mostrar predicciones del test set
        self.btn_test = QPushButton("Ver 10 predicciones del set de prueba")
        self.btn_test.setEnabled(False)
        self.btn_test.clicked.connect(self.on_test_preds)
        col.addWidget(self.btn_test)

        return w

    # ──────────────────────────────────────────
    #  ACCIONES
    # ──────────────────────────────────────────
    def on_generate(self):
        n = self.sp_grid.value()
        xs = np.linspace(-10, 10, n)
        ys = np.linspace(-10, 10, n)
        xx, yy = np.meshgrid(xs, ys)
        xc = xx.ravel().reshape(-1, 1)
        yc = yy.ravel().reshape(-1, 1)

        self.X = np.hstack([xc, yc])          # (n², 2)
        self.z = xc ** 2 + yc ** 2            # (n², 1)

        idx  = np.random.permutation(len(self.X))
        cut  = int(0.8 * len(idx))
        self.X_train, self.z_train = self.X[idx[:cut]], self.z[idx[:cut]]
        self.X_test,  self.z_test  = self.X[idx[cut:]], self.z[idx[cut:]]

        self._draw_data()
        self.tabs.setCurrentIndex(0)
        self.btn_train.setEnabled(True)
        self._interp("datos", n=n, total=len(self.X))

    def on_train(self):
        if self.X_train is None:
            return

        N      = self.sp_neurons.value()
        epochs = self.sp_epochs.value()
        batch  = self.sp_batch.value()

        K.clear_session()
        self.model = Sequential([
            Dense(N, activation="relu", input_shape=(2,), name="oculta_1"),
            Dense(N, activation="relu",                   name="oculta_2"),
            Dense(1,                                      name="salida"),
        ])
        self.model.compile(optimizer="adam", loss="mse", metrics=["mae"])

        self.losses = {"train": [], "val": []}
        self.pbar.setValue(0)
        self.pbar.setVisible(True)
        self.btn_gen.setEnabled(False)
        self.btn_train.setEnabled(False)
        self.lbl_ep.setText("entrenando…")
        self._interp("entrenando", N=N, epochs=epochs, batch=batch)
        self.tabs.setCurrentIndex(1)

        self.thread = TrainingThread(self.model, self.X_train, self.z_train, epochs, batch)
        self.thread.epoch_done.connect(self._on_epoch)
        self.thread.finished.connect(self._on_done)
        self.thread.errored.connect(self._on_error)
        self.thread.start()

    # Slot: progreso por época
    def _on_epoch(self, epoch, loss, val_loss):
        self.losses["train"].append(loss)
        self.losses["val"].append(val_loss)
        self.pbar.setValue(epoch)
        self.lbl_ep.setText(f"{epoch} / {self.sp_epochs.value()}")
        if epoch % 10 == 0 or epoch == self.sp_epochs.value():
            self._draw_loss()

    # Slot: entrenamiento completado
    def _on_done(self, history):
        self.pbar.setVisible(False)
        self.btn_gen.setEnabled(True)
        self.btn_train.setEnabled(True)
        self.btn_pred.setEnabled(True)
        self.btn_test.setEnabled(True)

        mse, mae = self.model.evaluate(self.X_test, self.z_test, verbose=0)
        self.lbl_mse.setText(f"{mse:.4f}")
        self.lbl_mae.setText(f"{mae:.4f}")
        self.lbl_ep.setText(f"{self.sp_epochs.value()}  ✓")

        self._draw_loss()
        self._draw_comp()
        self.tabs.setCurrentIndex(2)
        self._interp("resultados", mse=mse, mae=mae)

    # Slot: error en el hilo
    def _on_error(self, msg):
        self.pbar.setVisible(False)
        self.btn_gen.setEnabled(True)
        self.btn_train.setEnabled(True)
        self.txt.setPlainText(f"⚠  Error durante el entrenamiento:\n\n{msg}")

    # Predicción manual
    def on_predict(self):
        if self.model is None:
            return
        try:
            xv = float(self.inp_x.text())
            yv = float(self.inp_y.text())
        except ValueError:
            return
        pred = float(self.model.predict(np.array([[xv, yv]]), verbose=0)[0][0])
        real = xv ** 2 + yv ** 2
        err  = abs(pred - real) / (abs(real) + 1e-9) * 100
        self._add_row(xv, yv, real, pred, err)
        self._interp("pred", x=xv, y=yv, real=real, pred=pred, err=err)

    # Predicciones del set de prueba
    def on_test_preds(self):
        if self.model is None:
            return
        z_pred = self.model.predict(self.X_test, verbose=0)
        self.table.setRowCount(0)
        for i in range(min(10, len(self.X_test))):
            xv, yv = self.X_test[i]
            real   = float(self.z_test[i][0])
            pred   = float(z_pred[i][0])
            err    = abs(pred - real) / (abs(real) + 1e-9) * 100
            self._add_row(xv, yv, real, pred, err)
        self.tabs.setCurrentIndex(3)

    # Insertar fila en la tabla de predicciones
    def _add_row(self, xv, yv, real, pred, err):
        r = self.table.rowCount()
        self.table.insertRow(r)
        for col, val in enumerate([f"{xv:.3f}", f"{yv:.3f}", f"{real:.4f}"]):
            self.table.setItem(r, col, QTableWidgetItem(val))
        color = GREEN if err < 5 else (YELLOW if err < 15 else RED)
        for col, val in enumerate([f"{pred:.4f}", f"{err:.2f} %"], start=3):
            item = QTableWidgetItem(val)
            item.setForeground(QColor(color))
            self.table.setItem(r, col, item)
        self.table.scrollToBottom()

    # ──────────────────────────────────────────
    #  GRÁFICAS
    # ──────────────────────────────────────────
    def _draw_data(self):
        self.cv_data.reset()
        ax = self.cv_data.ax

        sc = ax.scatter(
            self.X[:, 0], self.X[:, 1], self.z.ravel(),
            c=self.z.ravel(), cmap="plasma", s=16, alpha=0.85,
        )
        cb = self.cv_data.fig.colorbar(sc, ax=ax, pad=0.12, shrink=0.55)
        cb.set_label("z = x² + y²", color=TEXT, fontsize=9)
        cb.ax.yaxis.set_tick_params(color=TEXT, labelsize=8)
        cb.outline.set_edgecolor(BORDER)
        plt.setp(cb.ax.yaxis.get_ticklabels(), color=TEXT)

        n = self.sp_grid.value()
        ax.set_title(
            f"Superficie parabólica  z = x² + y²\n"
            f"Malla {n}×{n} = {len(self.X)} muestras, rango [-10, 10]",
            color=TEXT, fontsize=11, pad=8,
        )
        ax.set_xlabel("x", color=TEXT, labelpad=6)
        ax.set_ylabel("y", color=TEXT, labelpad=6)
        ax.set_zlabel("z", color=TEXT, labelpad=6)
        ax.tick_params(colors=TEXT, labelsize=7)

        legend = [Line2D([0], [0], marker="o", color="w",
                         markerfacecolor=PURPLE, markersize=7,
                         label=f"{len(self.X)} puntos uniformes en [-10, 10]²")]
        ax.legend(handles=legend, facecolor=BG, edgecolor=BORDER,
                  labelcolor=TEXT, fontsize=8, loc="upper left")

        self.cv_data.redraw()

    def _draw_loss(self):
        ax = self.cv_loss.ax
        ax.cla()

        epochs = range(1, len(self.losses["train"]) + 1)
        ax.plot(epochs, self.losses["train"],
                color=ACCENT,  lw=2,   label="Pérdida entrenamiento (MSE)")
        ax.plot(epochs, self.losses["val"],
                color=YELLOW,  lw=2, ls="--", label="Pérdida validación (MSE)")

        # Marca el mínimo de validación
        if len(self.losses["val"]) > 2:
            min_val = min(self.losses["val"])
            min_ep  = self.losses["val"].index(min_val) + 1
            y_rng   = max(self.losses["val"]) - min_val + 1e-9
            ty      = min_val + y_rng * 0.35
            tx      = min(min_ep + max(2, len(epochs) * 0.06),
                          len(epochs) * 0.88)
            ax.axvline(min_ep, color=GREEN, lw=1, ls=":", alpha=0.7)
            ax.annotate(
                f"Mín. validación:\n{min_val:.4f}  (época {min_ep})",
                xy=(min_ep, min_val), xytext=(tx, ty),
                color=GREEN, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1),
            )

        ax.set_title("Evolución del error durante el entrenamiento\n"
                     "Una curva descendente indica que la red está aprendiendo",
                     fontsize=11)
        ax.set_xlabel("Época")
        ax.set_ylabel("Error cuadrático medio (MSE)")
        ax.grid(True)
        ax.legend(fontsize=10)
        self.cv_loss.redraw()

    def _draw_comp(self):
        self.cv_comp.reset()
        ax = self.cv_comp.ax

        z_pred = self.model.predict(self.X_test, verbose=0)

        ax.scatter(self.X_test[:, 0], self.X_test[:, 1], self.z_test.ravel(),
                   color=BLUE,  s=24, alpha=0.85, label="Valores reales  (z = x²+y²)")
        ax.scatter(self.X_test[:, 0], self.X_test[:, 1], z_pred.ravel(),
                   color=GREEN, s=24, alpha=0.85, marker="^",
                   label="Predicciones  MLP")

        ax.set_title(
            f"Real vs. Predicho — {len(self.X_test)} puntos del set de prueba\n"
            f"Cuanto más se solapen, mejor generalizó el modelo",
            color=TEXT, fontsize=11, pad=8,
        )
        ax.set_xlabel("x", color=TEXT, labelpad=6)
        ax.set_ylabel("y", color=TEXT, labelpad=6)
        ax.set_zlabel("z", color=TEXT, labelpad=6)
        ax.tick_params(colors=TEXT, labelsize=7)
        ax.legend(facecolor=BG, edgecolor=BORDER,
                  labelcolor=TEXT, fontsize=9, loc="upper left")

        self.cv_comp.redraw()

    # ──────────────────────────────────────────
    #  TEXTOS DE INTERPRETACIÓN
    # ──────────────────────────────────────────
    def _interp(self, key, **kw):
        if key == "bienvenida":
            text = (
                "Bienvenido a la simulación interactiva.\n\n"
                "Esta aplicación entrena una red neuronal multicapa (MLP) "
                "para aproximar la superficie parabólica:\n\n"
                "         z = x² + y²\n\n"
                "─────────────────────────────────\n"
                "Flujo de trabajo:\n\n"
                "  1.  Ajuste la configuración.\n"
                "  2.  Haga clic en «Generar Datos».\n"
                "  3.  Haga clic en «Entrenar Modelo».\n"
                "  4.  Explore las pestañas de resultados.\n\n"
                "─────────────────────────────────\n"
                "¿Qué aprende la red?\n\n"
                "La MLP observa miles de pares de entrada (x, y) → z "
                "y ajusta sus pesos internos para minimizar el error "
                "cuadrático medio (MSE). En ningún momento recibe la "
                "fórmula: la deduce sola a partir de los datos."
            )
        elif key == "datos":
            n, total = kw["n"], kw["total"]
            text = (
                f"✅  Datos generados correctamente.\n\n"
                f"Se creó una malla {n}×{n} = {total} "
                f"puntos uniformes en [-10, 10] para x e y.\n\n"
                f"División aleatoria:\n"
                f"  • Entrenamiento : {int(total*0.8)} muestras (80 %)\n"
                f"  • Prueba        : {int(total*0.2)} muestras (20 %)\n\n"
                f"─────────────────────────────────\n"
                f"Interpretación de la gráfica 3D:\n\n"
                f"  • Forma de «cuenco» (paraboloide elíptico).\n"
                f"  • Mínimo z = 0 en el origen (0, 0).\n"
                f"  • Color plasma: morado = z pequeño,\n"
                f"    amarillo = z grande (lejos del origen).\n"
                f"  • La distribución uniforme de la malla garantiza\n"
                f"    buena cobertura del espacio de entrada.\n\n"
                f"Haga clic en «Entrenar Modelo» para continuar."
            )
        elif key == "entrenando":
            N = kw["N"]
            text = (
                f"⏳  Entrenando…\n\n"
                f"Arquitectura del modelo:\n"
                f"  • Entrada      :  2 neuronas  (x, y)\n"
                f"  • Capa oculta 1: {N} neuronas  (ReLU)\n"
                f"  • Capa oculta 2: {N} neuronas  (ReLU)\n"
                f"  • Salida       :  1 neurona   (z)\n\n"
                f"  Parámetros totales: {N**2 + 5*N + 1}\n\n"
                f"─────────────────────────────────\n"
                f"Hiperparámetros:\n"
                f"  • Optimizador : Adam\n"
                f"  • Loss        : MSE\n"
                f"  • Épocas      : {kw['epochs']}\n"
                f"  • Batch size  : {kw['batch']}\n"
                f"  • Val. split  : 20 %\n\n"
                f"Observe la pestaña «Función de Pérdida»:\n"
                f"si ambas curvas descienden juntas y convergen,\n"
                f"la red está generalizando correctamente.\n"
                f"Si val_loss sube mientras train_loss baja:\n"
                f"hay sobreajuste (overfitting)."
            )
        elif key == "resultados":
            mse, mae = kw["mse"], kw["mae"]
            text = (
                f"✅  Entrenamiento completado.\n\n"
                f"Métricas en el set de prueba:\n"
                f"  • MSE = {mse:.4f}\n"
                f"  • MAE = {mae:.4f}\n\n"
                f"─────────────────────────────────\n"
                f"¿Qué significan?\n\n"
                f"  MSE = {mse:.4f}\n"
                f"  Penaliza más los errores grandes. Un\n"
                f"  MSE bajo indica buena aproximación\n"
                f"  global de la superficie parabólica.\n\n"
                f"  MAE = {mae:.4f}\n"
                f"  La red se equivoca en promedio\n"
                f"  ± {mae:.2f} unidades al predecir z.\n\n"
                f"─────────────────────────────────\n"
                f"Pestaña «Comparación»:\n"
                f"  🔵  Azul   = valores reales\n"
                f"  🟢  Verde  = predicciones de la MLP\n\n"
                f"Cuanto más se solapen los dos conjuntos\n"
                f"de puntos, mejor aprendió el modelo.\n\n"
                f"Use «Predicciones» para probar valores propios."
            )
        elif key == "pred":
            x, y, real, pred, err = kw["x"], kw["y"], kw["real"], kw["pred"], kw["err"]
            text = (
                f"🎯  Predicción para  (x={x:.2f}, y={y:.2f})\n\n"
                f"  z real     = {real:.4f}\n"
                f"  z predicha = {pred:.4f}\n"
                f"  Error abs  = {abs(pred - real):.4f}\n"
                f"  Error %    = {err:.2f} %\n\n"
                f"─────────────────────────────────\n"
                f"Semáforo de calidad:\n"
                f"  🟢  Verde   → error < 5 %  (excelente)\n"
                f"  🟡  Amarillo → error 5–15 % (aceptable)\n"
                f"  🔴  Rojo    → error > 15 % (mejorable)\n\n"
                f"La red nunca vio la fórmula x²+y²: aprendió\n"
                f"a generalizar la superficie solo observando\n"
                f"ejemplos durante el entrenamiento."
            )
        else:
            text = ""
        self.txt.setPlainText(text)

    # ── Cierre limpio del hilo de entrenamiento ──
    def closeEvent(self, event):
        if self.thread and self.thread.isRunning():
            self.thread.terminate()
            self.thread.wait()
        event.accept()


# ══════════════════════════════════════════════════════════
#  PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = App()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
