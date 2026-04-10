from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Dense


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

    xc = xx.ravel().reshape(-1, 1).astype(np.float32)
    yc = yy.ravel().reshape(-1, 1).astype(np.float32)

    X = np.hstack([xc, yc]).astype(np.float32)
    z = (xc ** 2 + yc ** 2).astype(np.float32)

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


def build_model(hidden_units: int, seed: int | None = 42) -> Sequential:
    if hidden_units < 1:
        raise ValueError("hidden_units must be at least 1.")

    K.clear_session()
    if seed is not None:
        tf.keras.utils.set_random_seed(seed)

    model = Sequential(
        [
            Dense(hidden_units, activation="relu", input_shape=(2,), name="oculta_1"),
            Dense(hidden_units, activation="relu", name="oculta_2"),
            Dense(1, name="salida"),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_model(
    model: Sequential,
    X_train: np.ndarray,
    z_train: np.ndarray,
    epochs: int,
    batch_size: int,
    validation_split: float = 0.2,
    callbacks: Iterable[tf.keras.callbacks.Callback] | None = None,
    verbose: int = 0,
):
    return model.fit(
        X_train,
        z_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=list(callbacks or []),
        verbose=verbose,
    )


def evaluate_model(model: Sequential, X_test: np.ndarray, z_test: np.ndarray) -> dict[str, float]:
    mse, mae = model.evaluate(X_test, z_test, verbose=0)
    return {"mse": float(mse), "mae": float(mae)}


def predict_batch(model: Sequential, X: np.ndarray) -> np.ndarray:
    values = np.asarray(X, dtype=np.float32)
    return model.predict(values, verbose=0).reshape(-1, 1)


def predict_point(model: Sequential, x_value: float, y_value: float) -> dict[str, float]:
    real = float(x_value**2 + y_value**2)
    pred = float(predict_batch(model, np.array([[x_value, y_value]], dtype=np.float32))[0][0])
    error_pct = abs(pred - real) / (abs(real) + 1e-9) * 100.0
    return {
        "x": float(x_value),
        "y": float(y_value),
        "real": real,
        "pred": pred,
        "error_pct": float(error_pct),
    }

