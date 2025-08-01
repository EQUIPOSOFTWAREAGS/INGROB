import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
from io import BytesIO

# --- Configuración inicial ---
st.set_page_config(page_title="Encuesta PESV", layout="wide")

# --- Cargar datos ---
@st.cache_data
def cargar_datos():
    df = pd.read_excel("db1.xlsx", sheet_name="Correciones_Base_de_Datos_PESV_", header=1)
    return df

df = cargar_datos()
preguntas = df.columns[1:]

# --- Sidebar ---
st.sidebar.title("🎛 Opciones")
pregunta_sel = st.sidebar.selectbox("📌 Selecciona una pregunta:", preguntas)
palabra_clave = st.sidebar.text_input("🔎 Filtro por palabra clave:")
mostrar_top10 = st.sidebar.checkbox("📈 Mostrar gráfico Top 10", value=True)
mostrar_nube = st.sidebar.checkbox("☁️ Mostrar nube de palabras", value=False)
mostrar_cluster = st.sidebar.checkbox("🤖 Agrupar por similitud (clustering)", value=False)
num_clusters = st.sidebar.slider("Número de grupos (clusters):", 2, 10, 4)

# --- Filtrar respuestas ---
respuestas = df[pregunta_sel].dropna().astype(str)
if palabra_clave:
    respuestas = respuestas[respuestas.str.contains(palabra_clave, case=False)]

# --- Estadísticas ---
st.title("📊 Visualizador de Encuesta PESV")
st.subheader(f"Pregunta seleccionada: {pregunta_sel}")
st.markdown(f"- Total de respuestas: **{len(respuestas)}**")
st.markdown(f"- Respuestas únicas: **{respuestas.nunique()}**")
if not respuestas.empty:
    st.markdown(f"- Respuesta más común: **{respuestas.value_counts().idxmax()}**")

# --- Mostrar tabla de respuestas ---
st.subheader("📄 Respuestas filtradas")
st.dataframe(respuestas.reset_index(drop=True), use_container_width=True)

# --- Función para exportar a Excel en memoria ---
def generar_excel(dataframe):
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        dataframe.to_excel(writer, index=False)
    output.seek(0)
    return output

# --- Descarga ---
excel_bytes = generar_excel(respuestas.to_frame())
st.download_button(
    label="💾 Descargar respuestas como Excel",
    data=excel_bytes,
    file_name="respuestas_filtradas.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

# --- Gráfico de barras ---
if mostrar_top10 and not respuestas.empty:
    st.subheader("📊 Top 10 respuestas más frecuentes")
    conteo = respuestas.value_counts().head(10)
    st.bar_chart(conteo)

# --- Nube de palabras ---
if mostrar_nube and not respuestas.empty:
    st.subheader("☁️ Nube de palabras")
    texto = " ".join(respuestas)
    wc = WordCloud(width=800, height=400, background_color="white").generate(texto)
    fig, ax = plt.subplots()
    ax.imshow(wc, interpolation='bilinear')
    ax.axis("off")
    st.pyplot(fig)

# --- Clustering semántico ---
if mostrar_cluster and not respuestas.empty:
    st.subheader("🤖 Agrupación semántica de respuestas similares")

    # Embedding + KMeans
    model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
    embeddings = model.encode(respuestas.tolist())
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    grupos = kmeans.fit_predict(embeddings)

    # Mostrar grupos
    df_clusters = pd.DataFrame({"Respuesta": respuestas.values, "Grupo": grupos})
    for g in sorted(df_clusters["Grupo"].unique()):
        st.markdown(f"### 🧩 Grupo {g + 1}")
        for r in df_clusters[df_clusters["Grupo"] == g]["Respuesta"].head(5):
            st.markdown(f"- {r}")
        if len(df_clusters[df_clusters["Grupo"] == g]) > 5:
            st.markdown("...")

