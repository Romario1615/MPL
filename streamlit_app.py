from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from tensorflow.keras.callbacks import Callback

from mlp_core import build_model, evaluate_model, generate_dataset, predict_batch, predict_point, train_model


BG = "#0d1117"
SURF = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
BLUE = "#58a6ff"
GREEN = "#3fb950"
YELLOW = "#d29922"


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
        "legend.facecolor": BG,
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
        .hero {
            background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
            border: 1px solid #30363d;
            border-radius: 18px;
            padding: 1.5rem 1.6rem;
            margin-bottom: 1rem;
        }
        .hero h1 {
            margin: 0;
            color: #e6edf3;
            font-size: 2rem;
        }
        .hero p {
            margin: 0.5rem 0 0 0;
            color: #8b949e;
            font-size: 1rem;
        }
        .note {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 14px;
            padding: 1rem 1.1rem;
        }
        .note strong {
            color: #58a6ff;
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
        "status_text": "Genera datos para comenzar.",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def style_3d_axis(ax) -> None:
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor(SURF)
        pane.set_edgecolor(BORDER)
    ax.set_facecolor(SURF)
    ax.tick_params(colors=TEXT, labelsize=8)


def create_data_figure(dataset):
    fig = plt.figure(figsize=(8, 5), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axis(ax)

    scatter = ax.scatter(
        dataset.X[:, 0],
        dataset.X[:, 1],
        dataset.z.ravel(),
        c=dataset.z.ravel(),
        cmap="plasma",
        s=18,
        alpha=0.9,
    )
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.12, shrink=0.62)
    colorbar.set_label("z = x^2 + y^2", color=TEXT, fontsize=9)
    colorbar.ax.tick_params(colors=TEXT, labelsize=8)
    colorbar.outline.set_edgecolor(BORDER)

    ax.set_title(
        f"Superficie objetivo | malla {dataset.grid_size}x{dataset.grid_size} = {len(dataset.X)} muestras",
        color=TEXT,
        fontsize=11,
        pad=12,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=BLUE,
            markersize=7,
            label="Datos generados en el rango configurado",
        )
    ]
    ax.legend(handles=legend, loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def create_loss_figure(history_data):
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=BG)
    train_loss = history_data.get("loss", [])
    val_loss = history_data.get("val_loss", [])
    epochs = list(range(1, len(train_loss) + 1))

    ax.plot(epochs, train_loss, color=BLUE, linewidth=2, label="Entrenamiento")
    ax.plot(epochs, val_loss, color=YELLOW, linewidth=2, linestyle="--", label="Validacion")
    ax.set_title("Funcion de perdida", fontsize=11)
    ax.set_xlabel("Epoca")
    ax.set_ylabel("MSE")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig


def create_comparison_figure(dataset, model):
    fig = plt.figure(figsize=(8, 5), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axis(ax)

    z_pred = predict_batch(model, dataset.X_test)
    ax.scatter(
        dataset.X_test[:, 0],
        dataset.X_test[:, 1],
        dataset.z_test.ravel(),
        color=BLUE,
        s=24,
        alpha=0.82,
        label="Valores reales",
    )
    ax.scatter(
        dataset.X_test[:, 0],
        dataset.X_test[:, 1],
        z_pred.ravel(),
        color=GREEN,
        s=26,
        alpha=0.82,
        marker="^",
        label="Prediccion MLP",
    )
    ax.set_title("Comparacion real vs predicho", color=TEXT, fontsize=11, pad=12)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def format_prediction_rows(rows):
    if not rows:
        return pd.DataFrame(columns=["x", "y", "z_real", "z_predicha", "error_pct"])
    frame = pd.DataFrame(rows)
    return frame[["x", "y", "z_real", "z_predicha", "error_pct"]]


class StreamlitTrainingCallback(Callback):
    def __init__(self, total_epochs, progress_bar, status_placeholder, chart_placeholder):
        super().__init__()
        self.total_epochs = total_epochs
        self.progress_bar = progress_bar
        self.status_placeholder = status_placeholder
        self.chart_placeholder = chart_placeholder
        self.history_data = {"loss": [], "val_loss": []}

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = float(logs.get("loss", 0.0))
        val_loss = float(logs.get("val_loss", 0.0))
        self.history_data["loss"].append(loss)
        self.history_data["val_loss"].append(val_loss)

        current_epoch = epoch + 1
        progress_value = int((current_epoch / self.total_epochs) * 100)
        self.progress_bar.progress(
            progress_value,
            text=f"Epoca {current_epoch}/{self.total_epochs} | loss={loss:.4f} | val_loss={val_loss:.4f}",
        )
        self.status_placeholder.caption("Entrenando la red neuronal...")

        refresh_every = max(1, self.total_epochs // 20)
        if current_epoch % refresh_every == 0 or current_epoch == self.total_epochs:
            fig = create_loss_figure(self.history_data)
            self.chart_placeholder.pyplot(fig, use_container_width=True)
            plt.close(fig)


def add_manual_prediction(x_value: float, y_value: float) -> None:
    result = predict_point(st.session_state.model, x_value, y_value)
    st.session_state.prediction_rows.append(
        {
            "x": round(result["x"], 4),
            "y": round(result["y"], 4),
            "z_real": round(result["real"], 4),
            "z_predicha": round(result["pred"], 4),
            "error_pct": round(result["error_pct"], 2),
        }
    )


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


def sidebar_controls():
    with st.sidebar:
        st.header("Configuracion")
        grid_size = st.slider("Malla n x n", min_value=10, max_value=30, value=16)
        hidden_units = st.slider("Neuronas por capa oculta", min_value=4, max_value=128, value=16)
        epochs = st.slider("Epocas", min_value=50, max_value=1000, value=400, step=50)
        batch_size = st.select_slider(
            "Batch size",
            options=[8, 16, 24, 32, 48, 64, 96, 128],
            value=16,
        )
        seed = st.number_input("Semilla", min_value=0, max_value=9999, value=42, step=1)

        generate_pressed = st.button("1. Generar datos", use_container_width=True)
        train_pressed = st.button(
            "2. Entrenar modelo",
            use_container_width=True,
            disabled=st.session_state.dataset is None,
        )

        st.divider()
        st.caption(st.session_state.status_text)

        if st.session_state.dataset is not None:
            st.metric("Muestras", len(st.session_state.dataset.X))
        if st.session_state.metrics is not None:
            st.metric("MSE", f"{st.session_state.metrics['mse']:.4f}")
            st.metric("MAE", f"{st.session_state.metrics['mae']:.4f}")

    return {
        "grid_size": grid_size,
        "hidden_units": hidden_units,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": int(seed),
        "generate_pressed": generate_pressed,
        "train_pressed": train_pressed,
    }


def render_overview():
    st.markdown(
        """
        <div class="hero">
            <h1>Red neuronal MLP para z = x^2 + y^2</h1>
            <p>
                Version web lista para desplegar. Genera datos, entrena la red y comparte
                un link publico con cualquier persona.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown(
            """
            <div class="note">
                <strong>Flujo sugerido</strong><br/>
                1. Genera la malla de datos.<br/>
                2. Entrena el modelo con los hiperparametros elegidos.<br/>
                3. Revisa perdida, comparacion y predicciones.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        if st.session_state.metrics is None:
            st.info("Todavia no hay un modelo entrenado.")
        else:
            col1, col2 = st.columns(2)
            col1.metric("MSE", f"{st.session_state.metrics['mse']:.4f}")
            col2.metric("MAE", f"{st.session_state.metrics['mae']:.4f}")


def main():
    inject_styles()
    init_state()

    controls = sidebar_controls()
    render_overview()

    if controls["generate_pressed"]:
        st.session_state.dataset = generate_dataset(
            grid_size=controls["grid_size"],
            seed=controls["seed"],
        )
        st.session_state.model = None
        st.session_state.history = None
        st.session_state.metrics = None
        st.session_state.prediction_rows = []
        st.session_state.status_text = (
            f"Datos generados: {len(st.session_state.dataset.X)} muestras "
            f"con una malla {controls['grid_size']}x{controls['grid_size']}."
        )
        st.rerun()

    if controls["train_pressed"]:
        dataset = st.session_state.dataset
        progress_bar = st.progress(0, text="Preparando entrenamiento...")
        status_placeholder = st.empty()
        chart_placeholder = st.empty()
        callback = StreamlitTrainingCallback(
            total_epochs=controls["epochs"],
            progress_bar=progress_bar,
            status_placeholder=status_placeholder,
            chart_placeholder=chart_placeholder,
        )

        with st.spinner("Entrenando el modelo..."):
            model = build_model(controls["hidden_units"], seed=controls["seed"])
            train_model(
                model=model,
                X_train=dataset.X_train,
                z_train=dataset.z_train,
                epochs=controls["epochs"],
                batch_size=controls["batch_size"],
                callbacks=[callback],
                verbose=0,
            )

        st.session_state.model = model
        st.session_state.history = callback.history_data
        st.session_state.metrics = evaluate_model(model, dataset.X_test, dataset.z_test)
        st.session_state.status_text = (
            f"Modelo entrenado con {controls['hidden_units']} neuronas por capa, "
            f"{controls['epochs']} epocas y batch size {controls['batch_size']}."
        )
        progress_bar.progress(100, text="Entrenamiento completado.")
        status_placeholder.success("Modelo listo para hacer predicciones.")

    tabs = st.tabs(["Datos 3D", "Perdida", "Comparacion", "Predicciones"])

    with tabs[0]:
        if st.session_state.dataset is None:
            st.warning("Genera los datos desde la barra lateral para visualizar la superficie.")
        else:
            fig = create_data_figure(st.session_state.dataset)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with tabs[1]:
        if st.session_state.history is None:
            st.warning("Entrena el modelo para ver la funcion de perdida.")
        else:
            fig = create_loss_figure(st.session_state.history)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with tabs[2]:
        if st.session_state.model is None:
            st.warning("Entrena el modelo para comparar valores reales y predichos.")
        else:
            fig = create_comparison_figure(st.session_state.dataset, st.session_state.model)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with tabs[3]:
        if st.session_state.model is None:
            st.warning("Entrena el modelo antes de calcular predicciones.")
        else:
            form_col, summary_col = st.columns([1.1, 0.9], gap="large")

            with form_col:
                with st.form("prediction_form", clear_on_submit=False):
                    x_value = st.number_input("x", value=3.0, step=0.5)
                    y_value = st.number_input("y", value=4.0, step=0.5)
                    submit_prediction = st.form_submit_button("Calcular prediccion")

                if submit_prediction:
                    add_manual_prediction(x_value, y_value)

                if st.button("Cargar 10 ejemplos del set de prueba", use_container_width=True):
                    load_test_predictions(limit=10)

            with summary_col:
                st.markdown(
                    """
                    <div class="note">
                        <strong>Lectura rapida</strong><br/>
                        Verde o error bajo significa que la red se acerco bien a la
                        superficie objetivo.<br/><br/>
                        Si el error sigue alto, prueba con mas epocas o una malla mayor.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            predictions_frame = format_prediction_rows(st.session_state.prediction_rows)
            st.dataframe(predictions_frame, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
