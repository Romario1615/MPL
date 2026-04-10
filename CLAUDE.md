# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

This project is a **Jupyter Notebook** designed to run on **Google Colab**. The single notebook `Unidad2_red_neuronal_multicapa.ipynb` contains all code for the assignment.

**Dependencies:** TensorFlow 2.19+, Keras 3.13+, NumPy, Matplotlib

To run locally (if not using Colab):
```
jupyter notebook Unidad2_red_neuronal_multicapa.ipynb
```

## Project Overview

The notebook trains a **multilayer perceptron (MLP)** to approximate the function `y = x² + 3x + 2` using supervised learning. It covers:

1. Dataset generation (300 points, x ∈ [-10, 15]) and visualization
2. Train/test split using random permutation (80/20)
3. MLP architecture: `Dense(16, relu) → Dense(16, relu) → Dense(1)` — regression output, no activation on last layer
4. Compilation: `optimizer='adam'`, `loss='mse'`, `metrics=['mae']`
5. Training: 400 epochs, batch_size=16, validation_split=0.2
6. Evaluation and prediction on test set and new values

## Key Design Notes

- `K.clear_session()` is called before building the model to reset Keras state between runs
- Train/test split uses `np.random.permutation` (not sequential slicing) to avoid ordering bias
- The `input_shape=(1,)` is set on the first `Dense` layer
- A third hidden layer (`Dense(16, relu, name="capa_oculta_3")`) exists but is commented out — useful for experiments
- Parameter counts per layer are manually verified in the notebook for pedagogical purposes
