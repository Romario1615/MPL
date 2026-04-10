# MLP web deployable

Este proyecto ahora tiene dos entradas:

- `mlp_gui.py`: aplicacion de escritorio con PyQt5.
- `streamlit_app.py`: aplicacion web lista para despliegue.

## Ejecutar localmente la version web

1. Activa tu entorno virtual.
2. Instala dependencias:

```powershell
pip install -r requirements.txt
```

3. Ejecuta la app:

```powershell
streamlit run streamlit_app.py
```

## Que hace el proyecto

El proyecto muestra como una red neuronal multicapa aprende una relacion no lineal a partir de datos sinteticos.

- Entrada: pares `(x, y)`
- Objetivo real: `z = x² + y²`
- Salida del modelo: una prediccion continua de `z`

Flujo general del proyecto:

1. Se genera una malla uniforme de puntos en el plano.
2. Se calcula el valor real de `z` para cada par `(x, y)`.
3. Se divide el conjunto en entrenamiento y prueba.
4. Se entrena una MLP para aproximar la superficie.
5. Se analizan metricas, curva de aprendizaje, comparacion real vs. predicho y predicciones manuales.

## Como interpretar los resultados

- `MSE`: penaliza mas los errores grandes. Mientras mas bajo sea, mejor capta la forma global de la superficie.
- `MAE`: expresa el error promedio absoluto en las mismas unidades de `z`.
- Curva de aprendizaje: si entrenamiento y validacion descienden de forma parecida, el modelo esta generalizando bien.
- Comparacion real vs. predicho: cuanto mas cerca esten los puntos de la diagonal, mejor es la aproximacion.
- Residuos: si se concentran alrededor de cero, no hay un sesgo fuerte en las predicciones.

## Publicar y obtener un link publico

La forma mas simple es Streamlit Community Cloud.

1. Sube este proyecto a un repositorio de GitHub.
2. No subas la carpeta `venv/`; `.gitignore` ya la excluye.
3. Entra a `https://share.streamlit.io/`.
4. Crea una app nueva y conecta tu repositorio.
5. Selecciona como archivo principal `streamlit_app.py`.
6. En "Advanced settings", puedes dejar la version por defecto o elegir una version estable como Python `3.13`.
7. Despliega la app.
8. Streamlit te generara una URL del tipo `https://tu-app.streamlit.app`.
9. Si haces cambios en el repo, Streamlit redeploya automaticamente despues del push.
10. Si quieres que cualquier persona entre sin invitacion, deja el repo publico o cambia la app a publica desde "App settings" -> "Sharing".

## Compatibilidad con Streamlit Cloud

La version web ya no depende de TensorFlow. Usa `scikit-learn`, que publica ruedas para Python `3.14`, asi que es mas compatible con el entorno actual de Streamlit Cloud.

Si Streamlit te asigna Python `3.14.x`, esta version del proyecto deberia instalar sin ese problema de dependencias.

## Recomendaciones para que funcione mejor en la nube

- Usa mallas entre `10x10` y `20x20` para mantener tiempos de respuesta razonables.
- Si la app se pone lenta, reduce las epocas.
- Si quieres compartirla con cualquier persona, deja el repositorio y la app como publicos.
