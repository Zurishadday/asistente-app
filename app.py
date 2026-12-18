import chromadb
import pandas as pd
import streamlit as st
from pydantic import BaseModel

MODELO = "gemini-3.5-flash-lite"
RAYA = 0.45
INSTRUCCION = (
    "Eres el asistente de atención de una tienda en línea. "
    "Responde solo con lo que dice el contexto. "
    "En fuente, escribe el id del trozo de donde sacaste la respuesta, tal como viene entre corchetes. "
    "Si el contexto no trae la respuesta, di que no lo sabes, deja fuente vacía y pon sabe en false."
)


class Respuesta(BaseModel):
    respuesta: str
    fuente: str
    sabe: bool


# Streamlit corre todo el programa en cada toque. Con @st.cache_resource,
# la colección se arma una sola vez y se reusa en los toques siguientes.
@st.cache_resource
def armar_coleccion():
    chroma = chromadb.Client()
    coleccion = chroma.get_or_create_collection(
        name="politicas",
        configuration={"hnsw": {"space": "cosine"}},
    )
    df = pd.read_csv("politicas.csv")
    coleccion.add(
        ids=df["id"].tolist(),
        documents=df["texto"].tolist(),
        metadatas=df[["pais", "tema", "fecha", "vigente"]].to_dict("records"),
    )
    return coleccion


# La llave vive en los secretos de la app. Sin ella, la app solo muestra la búsqueda.
try:
    llave = st.secrets["GEMINI_API_KEY"]
except Exception:
    llave = None

coleccion = armar_coleccion()
st.title("Asistente del manual")
pregunta = st.text_input("Tu pregunta")

if st.button("Preguntar"):
    r = coleccion.query(
        query_texts=[pregunta],
        n_results=3,
        where={"vigente": "si"},
    )
    distancia = r["distances"][0][0]
    st.write("Trozos del contexto:", r["ids"][0])
    st.write("Distancia del primer trozo:", round(distancia, 4))
    if distancia >= RAYA:
        st.write("No lo sé: el manual no lo dice.")
    elif llave is None:
        st.write("Sin llave: solo muestro la búsqueda.")
    else:
        from google import genai

        client = genai.Client(api_key=llave)
        partes = []
        for trozo_id, texto in zip(r["ids"][0], r["documents"][0]):
            partes.append(f"[{trozo_id}] {texto}")
        contexto = "\n".join(partes)
        llamada = client.interactions.create(
            model=MODELO,
            system_instruction=INSTRUCCION,
            input="Contexto:\n" + contexto + "\n\nPregunta: " + pregunta,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": Respuesta.model_json_schema(),
            },
        )
        respuesta = Respuesta.model_validate_json(llamada.output_text)
        st.write(respuesta.respuesta)
        st.write("Fuente:", respuesta.fuente)
