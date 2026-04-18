from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from mlp_core import build_model, evaluate_model, generate_dataset, predict_batch, predict_point, train_model


BG = "#09111f"
SURF = "#0f1b2d"
SURF_SOFT = "#13243b"
BORDER = "#23344d"
TEXT = "#edf4ff"
MUTED = "#91a2ba"
BLUE = "#54a3ff"
CYAN = "#3bd3c2"
GOLD = "#f6b94e"
GREEN = "#42c97d"
RED = "#ff6b6b"


plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": SURF,
        "axes.edgecolor": BORDER,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "text.color": TEXT,
        "grid.color": BORDER,
        "grid.alpha": 0.35,
        "legend.facecolor": SURF,
        "legend.edgecolor": BORDER,
        "font.size": 10,
    }
)


st.set_page_config(
    page_title="MLP z = x^2 + y^2",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(84,163,255,0.16), transparent 30%),
                radial-gradient(circle at top right, rgba(59,211,194,0.10), transparent 28%),
                linear-gradient(180deg, #08111f 0%, #09111f 100%);
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1727 0%, #09111f 100%);
            border-right: 1px solid #23344d;
        }
        .hero {
            background:
                linear-gradient(135deg, rgba(84,163,255,0.16), rgba(59,211,194,0.08)),
                linear-gradient(180deg, #0f1b2d 0%, #0a1525 100%);
            border: 1px solid #23344d;
            border-radius: 24px;
            padding: 1.8rem 1.8rem 1.5rem 1.8rem;
            margin-bottom: 1rem;
            box-shadow: 0 14px 40px rgba(0,0,0,0.25);
        }
        .hero h1 {
            margin: 0;
            color: #edf4ff;
            font-size: 2.15rem;
            line-height: 1.1;
        }
        .hero p {
            margin: 0.65rem 0 0 0;
            color: #b8c7da;
            font-size: 1rem;
            max-width: 720px;
        }
        .pill-row {
            display: flex;
            gap: 0.55rem;
            flex-wrap: wrap;
            margin-top: 0.9rem;
        }
        .pill {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            border: 1px solid #23344d;
            color: #edf4ff;
            background: rgba(15, 27, 45, 0.9);
            font-size: 0.84rem;
        }
        /* ── Metric cards ── */
        .metric-card {
            background: linear-gradient(160deg, #0f1c30 0%, #0b1524 100%);
            border: 1px solid #23344d;
            border-left: 4px solid #54a3ff;
            border-radius: 14px;
            padding: 1.05rem 1.15rem 0.95rem 1.1rem;
            min-height: 128px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 0.25rem;
        }
        .metric-card.tone-blue  { border-left-color: #54a3ff; }
        .metric-card.tone-cyan  { border-left-color: #3bd3c2; }
        .metric-card.tone-gold  { border-left-color: #f6b94e; }
        .metric-card.tone-green { border-left-color: #42c97d; }
        .metric-card.tone-red   { border-left-color: #ff6b6b; }
        .mc-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
        }
        .mc-icon {
            font-size: 1.45rem;
            opacity: 0.65;
            line-height: 1;
        }
        .metric-label {
            color: #91a2ba;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            font-weight: 600;
        }
        .metric-value {
            color: #edf4ff;
            font-size: 2.05rem;
            font-weight: 700;
            line-height: 1;
            margin: 0.15rem 0;
        }
        .metric-note {
            color: #91a2ba;
            font-size: 0.82rem;
            line-height: 1.4;
        }
        .tone-blue  .metric-value { color: #54a3ff; }
        .tone-cyan  .metric-value { color: #3bd3c2; }
        .tone-gold  .metric-value { color: #f6b94e; }
        .tone-green .metric-value { color: #42c97d; }
        .tone-red   .metric-value { color: #ff6b6b; }

        /* ── Step / info cards ── */
        .card {
            background: linear-gradient(160deg, #0f1c30 0%, #0b1524 100%);
            border: 1px solid #23344d;
            border-radius: 16px;
            padding: 1.2rem 1.15rem 1.1rem 1.15rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            gap: 0.55rem;
        }
        .card-header {
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }
        .step-badge {
            width: 30px;
            height: 30px;
            border-radius: 50%;
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.85rem;
            background: linear-gradient(135deg, rgba(84,163,255,0.18), rgba(59,211,194,0.12));
            border: 1px solid rgba(84,163,255,0.35);
            color: #54a3ff;
        }
        .card-title {
            color: #edf4ff;
            font-size: 0.97rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .card p {
            margin: 0;
            color: #b8c7da;
            font-size: 0.9rem;
            line-height: 1.52;
        }
        .section-title {
            color: #edf4ff;
            font-size: 1.05rem;
            font-weight: 700;
            margin: 0.4rem 0 0.75rem 0;
        }
        .section-subtitle {
            color: #91a2ba;
            font-size: 0.88rem;
            margin: -0.4rem 0 0.85rem 0;
        }
        .interp {
            background: linear-gradient(180deg, rgba(84,163,255,0.10), rgba(59,211,194,0.05));
            border: 1px solid #23344d;
            border-radius: 18px;
            padding: 1rem 1.05rem;
        }
        .interp strong {
            color: #edf4ff;
        }
        .interp p {
            margin: 0.35rem 0;
            color: #c3d0e0;
            line-height: 1.5;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
        }
        .stTabs [data-baseweb="tab"] {
            background: rgba(15,27,45,0.85);
            border: 1px solid #23344d;
            border-radius: 999px;
            padding: 0.55rem 0.95rem;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(84,163,255,0.18), rgba(59,211,194,0.14));
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    defaults = {
        "dataset": None,
        "model": None,
        "history": None,
        "metrics": None,
        "prediction_rows": [],
        "last_prediction": None,
        "status_text": "Genera la malla de datos para iniciar el experimento.",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def html_metric_card(label: str, value: str, note: str, tone: str, icon: str = "") -> str:
    return f"""
    <div class="metric-card tone-{tone}">
        <div class="mc-header">
            <span class="metric-label">{label}</span>
            <span class="mc-icon">{icon}</span>
        </div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """


def html_text_card(title: str, body: str, step: str = "", icon: str = "") -> str:
    badge = f'<div class="step-badge">{step}</div>' if step else ""
    prefix = f"{icon}&nbsp;" if icon else ""
    return f"""
    <div class="card">
        <div class="card-header">
            {badge}
            <div class="card-title">{prefix}{title}</div>
        </div>
        <p>{body}</p>
    </div>
    """


def render_metric_deck(dataset, metrics, history) -> None:
    total_points = "—" if dataset is None else f"{len(dataset.X)}"
    mse_value = "—" if metrics is None else f"{metrics['mse']:.2f}"
    mae_value = "—" if metrics is None else f"{metrics['mae']:.2f}"
    best_val = "—"
    if history is not None and history.get("val_loss"):
        best_val = f"{min(history['val_loss']):.2f}"

    col1, col2, col3, col4 = st.columns(4, gap="medium")
    col1.markdown(html_metric_card("Muestras totales", total_points, "Pares (x, y) generados para entrenar y evaluar la red.", "blue", "🗂️"), unsafe_allow_html=True)
    col2.markdown(html_metric_card("MSE — prueba", mse_value, "Error cuadrático medio. Penaliza más los errores grandes.", "cyan", "📉"), unsafe_allow_html=True)
    col3.markdown(html_metric_card("MAE — prueba", mae_value, "Desviación absoluta promedio entre valor real y predicho.", "gold", "📏"), unsafe_allow_html=True)
    col4.markdown(html_metric_card("Mejor val. loss", best_val, "Menor pérdida de validación alcanzada durante el entrenamiento.", "green", "⭐"), unsafe_allow_html=True)


def prediction_quality(error_pct: float) -> tuple[str, str]:
    if error_pct < 5:
        return "Excelente", "green"
    if error_pct < 15:
        return "Aceptable", "gold"
    return "Mejorable", "red"


def model_quality(metrics: dict[str, float] | None) -> tuple[str, str]:
    if metrics is None:
        return "Sin modelo", "blue"
    if metrics["mae"] < 3:
        return "Generalización sólida", "green"
    if metrics["mae"] < 8:
        return "Ajuste razonable", "gold"
    return "Requiere ajuste", "red"


def build_analysis_frame(dataset, model) -> pd.DataFrame:
    predictions = predict_batch(model, dataset.X_test).ravel()
    real = dataset.z_test.ravel()
    residual = predictions - real
    error_pct = np.abs(residual) / (np.abs(real) + 1e-9) * 100.0

    return pd.DataFrame(
        {
            "x": dataset.X_test[:, 0],
            "y": dataset.X_test[:, 1],
            "z_real": real,
            "z_predicha": predictions,
            "residual": residual,
            "error_pct": error_pct,
        }
    )


def style_3d_axis(ax) -> None:
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor(SURF)
        pane.set_edgecolor(BORDER)
    ax.set_facecolor(SURF)
    ax.tick_params(colors=TEXT, labelsize=8)


def create_surface_figure(dataset):
    grid = dataset.grid_size
    xx = dataset.X[:, 0].reshape(grid, grid)
    yy = dataset.X[:, 1].reshape(grid, grid)
    zz = dataset.z.reshape(grid, grid)

    fig = plt.figure(figsize=(8.3, 5.4), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axis(ax)

    surface = ax.plot_surface(xx, yy, zz, cmap="magma", linewidth=0, antialiased=True, alpha=0.92)
    ax.contour(xx, yy, zz, zdir="z", offset=dataset.z.min() - 10, cmap="magma", levels=10, alpha=0.75)
    colorbar = fig.colorbar(surface, ax=ax, pad=0.08, shrink=0.62)
    colorbar.set_label("Intensidad de z", color=TEXT, fontsize=9)
    colorbar.ax.tick_params(colors=TEXT, labelsize=8)
    colorbar.outline.set_edgecolor(BORDER)

    ax.set_title("Superficie objetivo: z = x² + y²", fontsize=12, pad=12)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=28, azim=228)
    fig.tight_layout()
    return fig


def create_contour_figure(dataset):
    grid = dataset.grid_size
    xx = dataset.X[:, 0].reshape(grid, grid)
    yy = dataset.X[:, 1].reshape(grid, grid)
    zz = dataset.z.reshape(grid, grid)

    fig, ax = plt.subplots(figsize=(8.3, 4.5), facecolor=BG)
    contour = ax.contourf(xx, yy, zz, levels=18, cmap="viridis")
    lines = ax.contour(xx, yy, zz, levels=8, colors="white", alpha=0.25, linewidths=0.8)
    ax.clabel(lines, inline=True, fontsize=7, fmt="%.0f")
    ax.set_title("Mapa de calor de la superficie", fontsize=12)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(False)
    colorbar = fig.colorbar(contour, ax=ax, pad=0.02)
    colorbar.ax.tick_params(colors=TEXT, labelsize=8)
    colorbar.outline.set_edgecolor(BORDER)
    fig.tight_layout()
    return fig


def create_loss_figure(history_data):
    fig, ax = plt.subplots(figsize=(8.4, 4.8), facecolor=BG)
    train_loss = history_data.get("loss", [])
    val_loss = history_data.get("val_loss", [])
    epochs = np.arange(1, len(train_loss) + 1)

    ax.plot(epochs, train_loss, color=BLUE, linewidth=2.5, label="Entrenamiento")
    ax.plot(epochs, val_loss, color=GOLD, linewidth=2.2, linestyle="--", label="Validación")
    ax.fill_between(epochs, train_loss, alpha=0.18, color=BLUE)
    ax.fill_between(epochs, val_loss, alpha=0.12, color=GOLD)
    if val_loss:
        min_idx = int(np.argmin(val_loss))
        min_epoch = int(epochs[min_idx])
        min_val = float(val_loss[min_idx])
        ax.scatter([min_epoch], [min_val], color=CYAN, s=48, zorder=5)
        ax.annotate(
            f"mínimo val_loss\n{min_val:.2f} en época {min_epoch}",
            xy=(min_epoch, min_val),
            xytext=(min_epoch, min_val + max(val_loss) * 0.12),
            color=TEXT,
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color=CYAN, lw=1),
        )
    ax.set_title("Curva de aprendizaje", fontsize=12)
    ax.set_xlabel("Época")
    ax.set_ylabel("MSE")
    ax.grid(True, linestyle="--", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    return fig


def create_comparison_figure(analysis_frame):
    fig = plt.figure(figsize=(8.2, 5.4), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axis(ax)

    ax.scatter(
        analysis_frame["x"],
        analysis_frame["y"],
        analysis_frame["z_real"],
        color=BLUE,
        s=26,
        alpha=0.78,
        label="Valor real",
    )
    ax.scatter(
        analysis_frame["x"],
        analysis_frame["y"],
        analysis_frame["z_predicha"],
        color=CYAN,
        s=28,
        alpha=0.82,
        marker="^",
        label="Predicción",
    )
    ax.set_title("Comparación 3D en el set de prueba", color=TEXT, fontsize=12, pad=12)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=24, azim=228)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def create_parity_figure(analysis_frame):
    fig, ax = plt.subplots(figsize=(4.6, 4.5), facecolor=BG)
    real = analysis_frame["z_real"]
    pred = analysis_frame["z_predicha"]
    limit_low = min(real.min(), pred.min())
    limit_high = max(real.max(), pred.max())

    ax.scatter(real, pred, color=CYAN, s=34, alpha=0.78)
    ax.plot([limit_low, limit_high], [limit_low, limit_high], color=GOLD, linestyle="--", linewidth=1.5)
    ax.set_title("Real vs. predicho", fontsize=11)
    ax.set_xlabel("z real")
    ax.set_ylabel("z predicha")
    ax.grid(True, linestyle="--", linewidth=0.7)
    fig.tight_layout()
    return fig


def create_residual_figure(analysis_frame):
    residuals = analysis_frame["residual"]
    fig, ax = plt.subplots(figsize=(4.6, 4.5), facecolor=BG)
    ax.hist(residuals, bins=14, color=BLUE, alpha=0.82, edgecolor=SURF_SOFT)
    ax.axvline(0, color=GOLD, linestyle="--", linewidth=1.5)
    ax.set_title("Distribución de residuos", fontsize=11)
    ax.set_xlabel("Predicción - valor real")
    ax.set_ylabel("Frecuencia")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7)
    fig.tight_layout()
    return fig


def format_prediction_rows(rows):
    if not rows:
        return pd.DataFrame(columns=["x", "y", "z_real", "z_predicha", "error_pct"])
    frame = pd.DataFrame(rows)
    return frame[["x", "y", "z_real", "z_predicha", "error_pct"]]


def add_manual_prediction(x_value: float, y_value: float) -> None:
    result = predict_point(st.session_state.model, x_value, y_value)
    row = {
        "x": round(result["x"], 4),
        "y": round(result["y"], 4),
        "z_real": round(result["real"], 4),
        "z_predicha": round(result["pred"], 4),
        "error_pct": round(result["error_pct"], 2),
    }
    st.session_state.last_prediction = row
    st.session_state.prediction_rows.append(row)


def load_test_predictions(limit: int = 10) -> None:
    dataset = st.session_state.dataset
    predictions = predict_batch(st.session_state.model, dataset.X_test[:limit])

    rows = []
    for index in range(min(limit, len(dataset.X_test))):
        x_value = float(dataset.X_test[index][0])
        y_value = float(dataset.X_test[index][1])
        real = float(dataset.z_test[index][0])
        pred = float(predictions[index][0])
        error_pct = abs(pred - real) / (abs(real) + 1e-9) * 100.0
        rows.append(
            {
                "x": round(x_value, 4),
                "y": round(y_value, 4),
                "z_real": round(real, 4),
                "z_predicha": round(pred, 4),
                "error_pct": round(error_pct, 2),
            }
        )

    st.session_state.prediction_rows = rows
    st.session_state.last_prediction = rows[0] if rows else None


def build_training_interpretation(history, metrics) -> str:
    if history is None or metrics is None:
        return "<p><strong>Interpretación pendiente:</strong> primero genera datos y entrena el modelo.</p>"

    train_final = history["loss"][-1]
    val_final = history["val_loss"][-1]
    gap = abs(val_final - train_final)
    quality, tone = model_quality(metrics)

    if gap < 8 and metrics["mae"] < 4:
        reading = "La red generaliza bien: la validación acompaña al entrenamiento sin separarse demasiado."
    elif gap < 18:
        reading = "El comportamiento es razonable, aunque todavía hay margen para afinar hiperparámetros."
    else:
        reading = "Se percibe una brecha clara entre entrenamiento y validación; conviene revisar capacidad del modelo o cantidad de datos."

    tone_text = {"green": "verde", "gold": "amarillo", "red": "rojo", "blue": "azul"}[tone]
    return (
        f"<p><strong>Estado del modelo:</strong> {quality} (lectura {tone_text}).</p>"
        f"<p><strong>Qué significan las curvas:</strong> {reading}</p>"
        f"<p><strong>MSE:</strong> {metrics['mse']:.2f} y <strong>MAE:</strong> {metrics['mae']:.2f}. "
        "Mientras más bajos sean, más cerca está la predicción de la superficie real.</p>"
    )


def build_prediction_interpretation(last_prediction) -> str:
    if last_prediction is None:
        return "<p><strong>Predicción manual:</strong> ingresa un par (x, y) para contrastar la salida de la red con el valor real.</p>"

    quality, tone = prediction_quality(last_prediction["error_pct"])
    tone_text = {"green": "excelente", "gold": "aceptable", "red": "mejorable"}[tone]
    return (
        f"<p><strong>Lectura del resultado:</strong> calidad {quality.lower()}.</p>"
        f"<p>La red estimó <strong>{last_prediction['z_predicha']:.2f}</strong> frente al valor real "
        f"<strong>{last_prediction['z_real']:.2f}</strong>, con un error de "
        f"<strong>{last_prediction['error_pct']:.2f}%</strong>. Esto cae en el rango {tone_text}.</p>"
    )


def sidebar_controls():
    with st.sidebar:
        st.markdown("## Panel de Control")
        st.caption("Configura el experimento y entrena la red desde aquí.")
        grid_size = st.slider("Malla n x n", min_value=10, max_value=30, value=16)
        hidden_units = st.slider("Neuronas por capa oculta", min_value=4, max_value=128, value=32)
        epochs = st.slider("Épocas", min_value=50, max_value=800, value=250, step=25)
        batch_size = st.select_slider("Batch size", options=[8, 16, 24, 32, 48, 64, 96, 128], value=16)
        seed = st.number_input("Semilla", min_value=0, max_value=9999, value=42, step=1)

        st.markdown("---")
        generate_pressed = st.button("Generar datos", use_container_width=True, type="primary")
        train_pressed = st.button("Entrenar modelo", use_container_width=True, disabled=st.session_state.dataset is None)

        st.markdown("---")
        st.caption(st.session_state.status_text)
        if st.session_state.dataset is not None:
            st.metric("Muestras activas", len(st.session_state.dataset.X))
        if st.session_state.metrics is not None:
            st.metric("MSE final", f"{st.session_state.metrics['mse']:.2f}")
            st.metric("MAE final", f"{st.session_state.metrics['mae']:.2f}")

    return {
        "grid_size": grid_size,
        "hidden_units": hidden_units,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": int(seed),
        "generate_pressed": generate_pressed,
        "train_pressed": train_pressed,
    }


def render_overview(dataset, metrics, history) -> None:
    quality, _ = model_quality(metrics)
    st.markdown(
        f"""
        <div class="hero">
            <h1>Laboratorio Visual de Red Neuronal MLP</h1>
            <p>
                Este proyecto genera una superficie sintética para la función <strong>z = x² + y²</strong>,
                entrena una red neuronal multicapa para aproximarla y muestra cómo interpretar su aprendizaje
                con métricas, curvas y comparaciones gráficas.
            </p>
            <div class="pill-row">
                <span class="pill">Entrada: pares (x, y)</span>
                <span class="pill">Objetivo: regresión no lineal</span>
                <span class="pill">Backend web: Streamlit + scikit-learn</span>
                <span class="pill">Estado actual: {quality}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_metric_deck(dataset, metrics, history)


def render_project_explanation() -> None:
    st.markdown('<div class="section-title">¿Cómo funciona este laboratorio?</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Tres pasos del flujo completo de aprendizaje supervisado</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")
    col1.markdown(html_text_card(
        "Generación de datos",
        "Construye una malla uniforme de pares (x, y) en el plano y calcula la altura z = x² + y² para cada punto. El 80 % se usa para entrenar y el 20 % para evaluar.",
        step="1", icon="🗺️",
    ), unsafe_allow_html=True)
    col2.markdown(html_text_card(
        "Entrenamiento de la MLP",
        "La red ajusta sus pesos capa por capa para minimizar el error cuadrático medio. El optimizador Adam actualiza los parámetros en cada batch hasta completar las épocas.",
        step="2", icon="⚙️",
    ), unsafe_allow_html=True)
    col3.markdown(html_text_card(
        "Evaluación y predicción",
        "Las curvas de pérdida revelan el aprendizaje, la comparación 3D muestra la precisión espacial y las predicciones manuales permiten validar casos puntuales.",
        step="3", icon="📊",
    ), unsafe_allow_html=True)


def render_data_tab(dataset) -> None:
    if dataset is None:
        st.warning("Genera los datos desde el panel lateral para visualizar la superficie y su distribución.")
        return

    col1, col2 = st.columns([1.25, 1], gap="large")
    fig_surface = create_surface_figure(dataset)
    fig_contour = create_contour_figure(dataset)
    with col1:
        st.pyplot(fig_surface, use_container_width=True)
    with col2:
        st.pyplot(fig_contour, use_container_width=True)
        st.markdown(
            """
            <div class="interp">
                <p><strong>Interpretación de los datos:</strong> la forma de cuenco indica que z aumenta conforme x o y se alejan del origen.</p>
                <p>La vista 3D explica la geometría global y el mapa de calor resume la intensidad de la superficie desde arriba.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    plt.close(fig_surface)
    plt.close(fig_contour)


def render_loss_tab(history, metrics) -> None:
    if history is None or metrics is None:
        st.warning("Entrena el modelo para ver la curva de aprendizaje y su interpretación.")
        return

    col1, col2 = st.columns([1.35, 0.8], gap="large")
    fig_loss = create_loss_figure(history)
    with col1:
        st.pyplot(fig_loss, use_container_width=True)
    with col2:
        st.markdown('<div class="section-title">Interpretación del entrenamiento</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="interp">{build_training_interpretation(history, metrics)}</div>', unsafe_allow_html=True)
    plt.close(fig_loss)


def render_comparison_tab(analysis_frame, metrics) -> None:
    if analysis_frame is None or metrics is None:
        st.warning("Entrena el modelo para comparar valores reales, predicciones y residuos.")
        return

    left, right = st.columns([1.25, 0.95], gap="large")
    fig_3d = create_comparison_figure(analysis_frame)
    fig_parity = create_parity_figure(analysis_frame)
    fig_residual = create_residual_figure(analysis_frame)
    with left:
        st.pyplot(fig_3d, use_container_width=True)
    with right:
        upper, lower = st.columns(2, gap="medium")
        upper.pyplot(fig_parity, use_container_width=True)
        lower.pyplot(fig_residual, use_container_width=True)
        st.markdown(
            """
            <div class="interp">
                <p><strong>Cómo leer esta sección:</strong> mientras más cerca estén los puntos de la diagonal en el gráfico real vs. predicho, mejor está aproximando el modelo.</p>
                <p>Una distribución de residuos centrada alrededor de cero sugiere que el error no está sesgado hacia valores sistemáticamente altos o bajos.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    plt.close(fig_3d)
    plt.close(fig_parity)
    plt.close(fig_residual)


def render_predictions_tab() -> None:
    if st.session_state.model is None:
        st.warning("Entrena el modelo antes de calcular predicciones manuales o cargar ejemplos del test.")
        return

    form_col, insight_col = st.columns([1.1, 0.9], gap="large")
    with form_col:
        with st.form("prediction_form", clear_on_submit=False):
            st.markdown("### Predicción manual")
            x_value = st.number_input("Valor de x", value=3.0, step=0.5)
            y_value = st.number_input("Valor de y", value=4.0, step=0.5)
            submit_prediction = st.form_submit_button("Calcular predicción")
        if submit_prediction:
            add_manual_prediction(x_value, y_value)
        if st.button("Cargar 10 ejemplos del set de prueba", use_container_width=True):
            load_test_predictions(limit=10)

    with insight_col:
        last_prediction = st.session_state.last_prediction
        if last_prediction is None:
            st.markdown(html_metric_card("Predicción", "—", "Todavía no se ha calculado una predicción manual.", "blue"), unsafe_allow_html=True)
        else:
            quality, tone = prediction_quality(last_prediction["error_pct"])
            st.markdown(
                html_metric_card(
                    "Error manual",
                    f"{last_prediction['error_pct']:.2f}%",
                    f"Lectura actual: {quality}. z real = {last_prediction['z_real']:.2f}, z predicha = {last_prediction['z_predicha']:.2f}.",
                    tone,
                ),
                unsafe_allow_html=True,
            )
        st.markdown(f'<div class="interp">{build_prediction_interpretation(st.session_state.last_prediction)}</div>', unsafe_allow_html=True)

    prediction_table = format_prediction_rows(st.session_state.prediction_rows)
    st.dataframe(prediction_table, use_container_width=True, hide_index=True)


def main() -> None:
    inject_styles()
    init_state()
    controls = sidebar_controls()

    if controls["generate_pressed"]:
        st.session_state.dataset = generate_dataset(grid_size=controls["grid_size"], seed=controls["seed"])
        st.session_state.model = None
        st.session_state.history = None
        st.session_state.metrics = None
        st.session_state.prediction_rows = []
        st.session_state.last_prediction = None
        st.session_state.status_text = (
            f"Se generaron {len(st.session_state.dataset.X)} muestras con una malla "
            f"{controls['grid_size']}x{controls['grid_size']}."
        )
        st.rerun()

    if controls["train_pressed"]:
        dataset = st.session_state.dataset
        progress_bar = st.progress(0, text="Preparando entrenamiento...")
        status_placeholder = st.empty()
        chart_placeholder = st.empty()

        # Entrenamos época por época para mostrar progreso y evolución de la pérdida en tiempo real.
        def on_epoch(epoch, loss, val_loss, history):
            progress_value = int((epoch / controls["epochs"]) * 100)
            progress_bar.progress(progress_value, text=f"Época {epoch}/{controls['epochs']} | loss={loss:.2f} | val_loss={val_loss:.2f}")
            status_placeholder.caption("La red está ajustando sus pesos para aproximar la superficie.")
            refresh_every = max(1, controls["epochs"] // 16)
            if epoch % refresh_every == 0 or epoch == controls["epochs"]:
                preview = create_loss_figure(history)
                chart_placeholder.pyplot(preview, use_container_width=True)
                plt.close(preview)

        with st.spinner("Entrenando el modelo..."):
            model = build_model(controls["hidden_units"], seed=controls["seed"])
            history = train_model(
                model=model,
                X_train=dataset.X_train,
                z_train=dataset.z_train,
                epochs=controls["epochs"],
                batch_size=controls["batch_size"],
                on_epoch=on_epoch,
            )

        st.session_state.model = model
        st.session_state.history = history
        st.session_state.metrics = evaluate_model(model, dataset.X_test, dataset.z_test)
        st.session_state.status_text = (
            f"Modelo entrenado con {controls['hidden_units']} neuronas por capa, "
            f"{controls['epochs']} épocas y batch size {controls['batch_size']}."
        )
        progress_bar.progress(100, text="Entrenamiento completado.")
        status_placeholder.success("El modelo quedó listo para análisis y predicciones.")

    dataset = st.session_state.dataset
    metrics = st.session_state.metrics
    history = st.session_state.history
    analysis_frame = None
    if dataset is not None and st.session_state.model is not None:
        analysis_frame = build_analysis_frame(dataset, st.session_state.model)

    render_overview(dataset, metrics, history)
    st.markdown("<div style='margin-top:0.5rem'></div>", unsafe_allow_html=True)
    render_project_explanation()
    st.markdown("<div style='margin-top:0.6rem'></div>", unsafe_allow_html=True)
    tabs = st.tabs(["📊  Superficie", "📉  Aprendizaje", "🔍  Evaluación", "🎯  Predicciones"])
    with tabs[0]:
        render_data_tab(dataset)
    with tabs[1]:
        render_loss_tab(history, metrics)
    with tabs[2]:
        render_comparison_tab(analysis_frame, metrics)
    with tabs[3]:
        render_predictions_tab()


if __name__ == "__main__":
    main()
