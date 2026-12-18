
# ==========================================
# 1. IMPORTAR LIBRERIAS
# ==========================================

import streamlit as st
import torch
import json
import pandas as pd
import sys
import pathlib

from PIL import Image
from fastai.vision.all import PILImage
from huggingface_hub import hf_hub_download


# ==========================================
# 2. CONFIGURACION DE LA APLICACION
# ==========================================

st.set_page_config(
    page_title="Clasificador BreakHis",
    page_icon="🔬",
    layout="centered"
)

st.title("Clasificador histológico de cáncer de mama")

st.write(
    "Clasificación automática de imágenes histológicas "
    "mediante ConvNeXt-Tiny."
)

st.write(
    "El modelo distingue ocho subtipos tumorales del conjunto BreakHis."
)


# ==========================================
# 3. CARGAR EL MODELO
# ==========================================


@st.cache_resource
def load_model():

    # Descargar directamente el modelo
    model_path = hf_hub_download(
        repo_id="Alerro03/convnext-breakhis",
        filename="model.pkl"
    )

    # Compatibilidad con rutas serializadas en otras versiones de Python
    sys.modules["pathlib._local"] = pathlib

    # Cargar el modelo en CPU sin pasar por load_learner
    learn = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    # Configurar el modelo y los DataLoaders en CPU
    learn.model = learn.model.cpu()
    learn.dls.cpu()

    # Descargar las etiquetas
    labels_path = hf_hub_download(
        repo_id="Alerro03/convnext-breakhis",
        filename="labels.json"
    )

    with open(labels_path, "r") as f:
        labels = json.load(f)

    return learn, labels



# ==========================================
# 4. INICIALIZAR EL MODELO
# ==========================================

try:

    with st.spinner("Cargando el modelo..."):
        learn, labels = load_model()

    st.success("Modelo cargado correctamente.")

except Exception as e:

    st.error("Error al cargar el modelo:")
    st.exception(e)
    st.stop()


# ==========================================
# 5. SUBIR UNA IMAGEN
# ==========================================

uploaded_file = st.file_uploader(
    "Selecciona una imagen histológica",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 6. REALIZAR LA PREDICCION
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Imagen histológica seleccionada",
        use_container_width=True
    )

    if st.button("Clasificar imagen"):

        with st.spinner("Analizando la imagen..."):

            img = PILImage.create(image)

            with torch.no_grad():
                pred, pred_idx, probabilities = learn.predict(img)

            probabilities = probabilities.cpu().numpy()

            results = {
                labels[i]: float(probabilities[i])
                for i in range(len(labels))
            }

            results = dict(
                sorted(
                    results.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
            )

            st.subheader("Resultado de la clasificación")

            st.success(
                f"Subtipo predicho: {pred}"
            )

            st.subheader("Probabilidades por subtipo")

            results_df = pd.DataFrame(
                {
                    "Subtipo": list(results.keys()),
                    "Probabilidad": [
                        value * 100 for value in results.values()
                    ]
                }
            )

            st.bar_chart(
                results_df.set_index("Subtipo")
            )

            st.dataframe(
                results_df.style.format(
                    {"Probabilidad": "{:.2f}%"}
                ),
                use_container_width=True,
                hide_index=True
            )


# ==========================================
# 7. AVISO FINAL
# ==========================================

st.divider()

st.caption(
    "Proyecto académico de investigación basado en BreakHis. "
    "Este sistema es experimental y no constituye una herramienta "
    "de diagnóstico clínico."
)


