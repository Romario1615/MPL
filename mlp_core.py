from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


@dataclass
class DatasetBundle:
    X: np.ndarray
    z: np.ndarray
    X_train: np.ndarray
    z_train: np.ndarray
    X_test: np.ndarray
    z_test: np.ndarray
    grid_size: int
    low: float
    high: float
    seed: int | None


@dataclass
class MLPBundle:
    regressor: MLPRegressor
    feature_scaler: StandardScaler
    target_scaler: StandardScaler
    seed: int | None


def generate_dataset(
    grid_size: int,
    low: float = -10.0,
    high: float = 10.0,
    test_ratio: float = 0.2,
    seed: int | None = 42,
) -> DatasetBundle:
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2.")
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1.")

    xs = np.linspace(low, high, grid_size)
    ys = np.linspace(low, high, grid_size)
    xx, yy = np.meshgrid(xs, ys)

    xc = xx.ravel().reshape(-1, 1).astype(np.float64)
    yc = yy.ravel().reshape(-1, 1).astype(np.float64)

    X = np.hstack([xc, yc]).astype(np.float64)
    z = (xc**2 + yc**2).astype(np.float64)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    cut = int((1.0 - test_ratio) * len(indices))

    train_idx = indices[:cut]
    test_idx = indices[cut:]

    return DatasetBundle(
        X=X,
        z=z,
        X_train=X[train_idx],
        z_train=z[train_idx],
        X_test=X[test_idx],
        z_test=z[test_idx],
        grid_size=grid_size,
        low=low,
        high=high,
        seed=seed,
    )


def build_model(hidden_units: int, seed: int | None = 42) -> MLPBundle:
    if hidden_units < 1:
        raise ValueError("hidden_units must be at least 1.")

    # warm_start permite continuar el entrenamiento una época a la vez y reflejar avance en la UI.
    regressor = MLPRegressor(
        hidden_layer_sizes=(hidden_units, hidden_units),
        activation="relu",
        solver="adam",
        max_iter=1,
        warm_start=True,
        shuffle=True,
        random_state=seed,
    )
    return MLPBundle(
        regressor=regressor,
        feature_scaler=StandardScaler(),
        target_scaler=StandardScaler(),
        seed=seed,
    )


def _split_training_data(
    X_train: np.ndarray,
    z_train: np.ndarray,
    validation_split: float,
    seed: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(X_train) < 5:
        raise ValueError("Need at least 5 samples to train the web model.")
    if not 0.0 < validation_split < 1.0:
        raise ValueError("validation_split must be between 0 and 1.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X_train))
    cut = int((1.0 - validation_split) * len(indices))
    cut = max(1, min(len(indices) - 1, cut))

    fit_idx = indices[:cut]
    val_idx = indices[cut:]
    return X_train[fit_idx], z_train[fit_idx], X_train[val_idx], z_train[val_idx]


def train_model(
    model: MLPBundle,
    X_train: np.ndarray,
    z_train: np.ndarray,
    epochs: int,
    batch_size: int,
    validation_split: float = 0.2,
    on_epoch: Callable[[int, float, float, dict[str, list[float]]], None] | None = None,
) -> dict[str, list[float]]:
    X_fit, z_fit, X_val, z_val = _split_training_data(X_train, z_train, validation_split, model.seed)

    # Escalamos entradas y salidas por separado para estabilizar la optimización de la MLP.
    model.feature_scaler.fit(X_fit)
    model.target_scaler.fit(z_fit)

    X_fit_scaled = model.feature_scaler.transform(X_fit)
    z_fit_scaled = model.target_scaler.transform(z_fit).ravel()

    effective_batch = max(1, min(batch_size, len(X_fit_scaled)))
    model.regressor.set_params(batch_size=effective_batch)

    history = {"loss": [], "val_loss": []}

    for epoch in range(epochs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.regressor.fit(X_fit_scaled, z_fit_scaled)

        # Las pérdidas se calculan en la escala original para que sean interpretables por el usuario.
        train_pred = predict_batch(model, X_fit)
        val_pred = predict_batch(model, X_val)

        train_loss = float(mean_squared_error(z_fit, train_pred))
        val_loss = float(mean_squared_error(z_val, val_pred))

        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if on_epoch is not None:
            on_epoch(epoch + 1, train_loss, val_loss, history)

    return history


def evaluate_model(model: MLPBundle, X_test: np.ndarray, z_test: np.ndarray) -> dict[str, float]:
    predictions = predict_batch(model, X_test)
    return {
        "mse": float(mean_squared_error(z_test, predictions)),
        "mae": float(mean_absolute_error(z_test, predictions)),
    }


def predict_batch(model: MLPBundle, X: np.ndarray) -> np.ndarray:
    values = np.asarray(X, dtype=np.float64)
    scaled = model.feature_scaler.transform(values)
    pred_scaled = model.regressor.predict(scaled).reshape(-1, 1)
    return model.target_scaler.inverse_transform(pred_scaled)


def predict_point(model: MLPBundle, x_value: float, y_value: float) -> dict[str, float]:
    real = float(x_value**2 + y_value**2)
    pred = float(predict_batch(model, np.array([[x_value, y_value]], dtype=np.float64))[0][0])
    error_pct = abs(pred - real) / (abs(real) + 1e-9) * 100.0
    return {
        "x": float(x_value),
        "y": float(y_value),
        "real": real,
        "pred": pred,
        "error_pct": float(error_pct),
    }
