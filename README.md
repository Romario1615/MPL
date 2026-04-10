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
