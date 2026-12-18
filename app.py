# ==========================================
# 1. IMPORTAR LIBRERIAS
# ==========================================

import streamlit as st
import torch
import json
import pandas as pd

from PIL import Image
from fastai.vision.all import PILImage
from huggingface_hub import from_pretrained_fastai, hf_hub_download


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

    # Cargar el modelo desde Hugging Face
    learn = from_pretrained_fastai(
        "Alerro03/convnext-breakhis"
    )

    # Utilizar exclusivamente CPU
    learn.model = learn.model.cpu()
    learn.dls.to("cpu")

    # Descargar las etiquetas
    labels_path = hf_hub_download(
        repo_id="Alerro03/convnext-breakhis",
        filename="labels.json"
    )

    # Leer las etiquetas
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

    st.error("No se ha podido cargar el modelo.")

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

    # Abrir la imagen y convertirla a RGB
    image = Image.open(uploaded_file).convert("RGB")

    # Mostrar la imagen
    st.image(
        image,
        caption="Imagen histológica seleccionada",
        use_container_width=True
    )

    # Boton para iniciar la clasificacion
    if st.button("Clasificar imagen"):

        with st.spinner("Analizando la imagen..."):

            # Convertir la imagen al formato de Fastai
            img = PILImage.create(image)

            # Realizar la prediccion en CPU
            with torch.no_grad():

                pred, pred_idx, probabilities = learn.predict(img)

            # Convertir probabilidades a valores numericos
            probabilities = probabilities.cpu().numpy()

            # Asociar probabilidades y categorias
            results = {
                labels[i]: float(probabilities[i])
                for i in range(len(labels))
            }

            # Ordenar las predicciones
            results = dict(
                sorted(
                    results.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
            )

            # Mostrar el resultado principal
            st.subheader("Resultado de la clasificación")

            st.success(
                f"Subtipo predicho: {pred}"
            )

            # Mostrar todas las probabilidades
            st.subheader("Probabilidades por subtipo")

            results_df = pd.DataFrame(
                {
                    "Subtipo": list(results.keys()),
                    "Probabilidad": [
                        value * 100 for value in results.values()
                    ]
                }
            )

            # Grafico de probabilidades
            st.bar_chart(
                results_df.set_index("Subtipo")
            )

            # Tabla de probabilidades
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


