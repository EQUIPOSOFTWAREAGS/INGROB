# main.py
# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
import re

from wordcloud import WordCloud
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# =========================================================
# 1) CONFIG BÁSICA
# =========================================================
st.set_page_config(page_title="Encuesta PESV", layout="wide")

# =========================================================
# 2) BANCO DE OPCIONES EMBEBIDO
#    Clave: enunciado completo de la pregunta
#    Valor: lista de opciones posibles
#    👉 Reemplaza/Completa este dict con tu banco completo.
# =========================================================
OPCIONES_EMBEBIDAS = {
"¿Cuáles son los principales desafíos para gestionar la velocidad en el desarrollo de los desplazamientos laborales al servicio de su empresa, entidad u organización?": [
    "Falta de conciencia y cultura vial en los conductores.",
    "Resistencia de los conductores a cambiar hábitos de velocidad.",
    "Presión por tiempos de entrega o cumplimiento de rutas.",
    "Condiciones del tráfico y/o estado de las vías.",
    "Falta de sistemas de monitoreo de velocidad (ej. GPS) o su ineficacia.",
    "Vehículos propios de colaboradores o tercerizados sin control.",
    "Falta de recursos económicos para implementar tecnologías de control.",
    "Desconocimiento de normativas y exigencias de velocidad.",
    "Dificultad para administrar la información de los desplazamientos.",
    "Ausencia de sanciones o incentivos claros para el control de velocidad.",
    "Falta de personal para monitoreo y seguimiento.",
    "Antigüedad o incompatibilidad tecnológica de los vehículos.",
    "Exceso de confianza de los conductores.",
    "La naturaleza de la operación (ej. emergencias, transporte de carga).",
    "Falta de planeación o estrategias claras.",
    "Otra (especifique)"
  ],
  "¿Qué dificultades ha identificado la organización para sensibilizar a conductores/as en torno a la velocidad y sus impactos?": [
    "Resistencia de los conductores a cambiar sus hábitos.",
    "Exceso de confianza o subestimación del riesgo por parte de los conductores.",
    "Falta de interés o compromiso de los conductores.",
    "Dificultad en la disponibilidad o tiempo de los conductores para capacitaciones.",
    "Ineficacia o falta de atractivo en las metodologías de capacitación.",
    "Falta de compromiso o apoyo de la alta dirección.",
    "Desconocimiento de la norma o sus exigencias por parte de los conductores.",
    "Dispersión geográfica o dificultad para reunir al personal.",
    "Poca comprensión de los impactos de la velocidad.",
    "Falta de personal calificado para impartir la sensibilización.",
    "Problemas de conectividad o acceso a herramientas tecnológicas (virtuales).",
    "La edad o nivel educativo de los colaboradores.",
    "Falta de sanciones o incentivos claros.",
    "Falta de cultura organizacional que priorice la seguridad vial.",
    "Otra (especifique)"
  ],
  "¿Qué dificultades encuentra la organización para verificar la realización del mantenimiento preventivo y correctivo de los vehículos automotores y no automotores?": [
    "Dificultad para obtener soportes de mantenimiento de vehículos de terceros/colaboradores.",
    "Falta de un sistema o programa para el seguimiento y registro de mantenimientos.",
    "Falta de recursos económicos (presupuesto) para mantenimientos.",
    "Tiempo y/o disponibilidad limitada de los vehículos para mantenimiento.",
    "Escasez o baja calidad de talleres/proveedores de mantenimiento certificados.",
    "Falta de personal capacitado para inspeccionar o verificar mantenimientos.",
    "Resistencia o falta de compromiso de los conductores/propietarios con los mantenimientos.",
    "Desconocimiento de la normativa o procedimientos de mantenimiento.",
    "Priorización de la operación sobre el mantenimiento preventivo.",
    "Antigüedad o condiciones del vehículo que dificultan el mantenimiento.",
    "Falta de regulación interna para el cumplimiento técnico.",
    "Otra (especifique)"
  ],
  "¿Qué dificultades se han encontrado para la adquisición e instalación de los elementos de seguridad?": [
    "Altos costos o presupuesto limitado.",
    "Incompatibilidad técnica con los vehículos existentes.",
    "Falta de disponibilidad o escasez de proveedores en el mercado.",
    "Desconocimiento de los elementos de seguridad disponibles o su necesidad.",
    "Baja priorización organizacional o falta de compromiso gerencial.",
    "Los vehículos no son propiedad de la empresa (tercerizados/colaboradores).",
    "Falta de personal capacitado para la instalación.",
    "Resistencia de los conductores a adoptar nuevos dispositivos.",
    "Falta de especificaciones técnicas claras.",
    "No se ha evaluado la necesidad o viabilidad.",
    "Otra (especifique)"
  ],
  "¿Qué barreras ha encontrado la organización para asegurar que las vías públicas y/o privadas que tenga a cargo, que administre o que controle brinden condiciones de protección a los actores viales que la usan? (espacios de almacenamiento, zonas de cargue y descargue, etc.)": [
    "Mal estado de la infraestructura vial (públicas y/o privadas).",
    "Señalización vial inadecuada o faltante.",
    "Tráfico, congestión o condiciones climáticas adversas.",
    "Comportamiento inseguro de otros actores viales (externos).",
    "Falta de recursos económicos para mejoras en infraestructura.",
    "Desconocimiento de normativas o falta de regulación clara.",
    "Falta de control o supervisión interna de las vías.",
    "Uso indebido de zonas de cargue/descargue o espacios viales.",
    "Resistencia al cambio o falta de cultura vial en usuarios.",
    "Problemas de orden público o seguridad en las vías.",
    "Falta de planificación en el diseño de espacios viales.",
    "Poca cultura de autocuidado de los actores viales.",
    "Otra (especifique)"
  ],
  "¿Cuáles son los principales desafíos para promover la formación de hábitos, comportamientos y conductas seguras en los colaboradores de la organización?": [
    "Resistencia o apatía de los colaboradores al cambio.",
    "Falta de interés o compromiso de los colaboradores.",
    "Exceso de confianza o baja percepción del riesgo.",
    "Dificultad en la disponibilidad o tiempo del personal para capacitaciones.",
    "Ineficacia o falta de atractivo en las metodologías de formación.",
    "Falta de apoyo o compromiso de la alta dirección.",
    "Cultura organizacional débil en seguridad vial.",
    "Desconocimiento de normativas y protocolos de seguridad.",
    "Falta de personal idóneo o experto para la formación.",
    "Priorización de la productividad sobre la seguridad.",
    "Falta de recursos (financieros, materiales) para programas de formación.",
    "Hábitos y comportamientos inseguros arraigados.",
    "Otra (especifique)"
  ],
  "¿Qué dificultades se han presentado durante la aplicación de la normativa de seguridad vial en su empresa, entidad u organización?": [
    "Falta de compromiso de la alta dirección.",
    "Desconocimiento o mala interpretación de la normativa.",
    "Resistencia al cambio por parte del personal.",
    "Ambigüedad o falta de claridad en la normativa.",
    "Dificultades operativas o logísticas para el monitoreo.",
    "Factores externos (ej. condiciones del tráfico, infraestructura vial).",
    "Otra (especifique)."
  ],
  "¿Qué barreras ha enfrentado la organización para establecer protocolos adecuados de atención a las víctimas de siniestros viales dentro y fuera de sus instalaciones?": [
    "Falta de conocimiento o capacitación del personal.",
    "Ausencia o deficiencia de protocolos estandarizados.",
    "Recursos insuficientes (humanos, materiales, financieros).",
    "Dificultad en la coordinación con servicios de emergencia externos.",
    "Baja priorización o compromiso de la dirección.",
    "Complejidad operativa por desplazamientos fuera de instalaciones.",
    "Otra (especifique)."
  ],
  "¿Qué dificultades ha encontrado la organización para realizar simulacros de atención de emergencias viales y capacitaciones asociadas?": [
    "Falta de tiempo del personal debido a la operación.",
    "Recursos insuficientes (financieros, materiales, humanos capacitados).",
    "Dificultades logísticas o de coordinación.",
    "Falta de conocimiento o experiencia sobre cómo realizar simulacros.",
    "Baja participación o interés del personal.",
    "Otra (especifique)."
  ],
  "¿Qué dificultades ha enfrentado la organización para formular e implementar sus políticas internas de seguridad vial? ¿Cuáles?": [
    "Falta de compromiso o apoyo de la alta dirección.",
    "Desconocimiento técnico o falta de experiencia en formulación.",
    "Resistencia al cambio o baja aceptación por parte del personal.",
    "Limitaciones de recursos (financieros, humanos).",
    "Falta de claridad o adaptabilidad de las políticas.",
    "Dificultades en la socialización o implementación efectiva.",
    "Otra (especifique)."
  ],
  "¿Qué dificultades ha encontrado la organización en la asignación de recursos para implementar y sostener las iniciativas de seguridad vial?": [
    "Limitaciones presupuestarias o escasez de recursos financieros.",
    "Baja priorización de la seguridad vial frente a otras áreas.",
    "Falta de justificación clara para la inversión en seguridad vial.",
    "Desconocimiento sobre cómo planificar o asignar recursos.",
    "Dependencia excesiva de recursos externos.",
    "Otra (especifique)."
  ],
  "¿Se han encontrado dificultades para conformar el equipo de trabajo dedicado al diseño e implementación de acciones de seguridad vial de su organización? ¿Cuáles?": [
    "Falta de personal con conocimientos o experiencia en seguridad vial.",
    "Baja disponibilidad de tiempo del personal debido a otras responsabilidades.",
    "Falta de compromiso o interés del personal en participar.",
    "Falta de apoyo o priorización de la alta dirección.",
    "Roles y responsabilidades del equipo no definidos claramente.",
    "Alta rotación de personal.",
    "Sí, pero ya se encuentra conformado.",
    "No aplica (ej. empresa pequeña, no obligada).",
    "Otra (especifique)."
  ],
  "¿Qué dificultades se presentan durante la identificación de las lecciones aprendidas?": [
    "Dificultad para obtener información precisa o completa del evento.",
    "Falta de metodología o conocimiento para el análisis e investigación.",
    "Resistencia del personal a reportar o asumir responsabilidades.",
    "Falta de tiempo o recursos para la investigación.",
    "Bajo interés o compromiso con el proceso de lecciones aprendidas.",
    "El proceso no se ha implementado o no se han presentado siniestros.",
    "Otra (especifique)."
  ],
  "¿Qué dificultades se presentan durante la divulgación y toma de decisiones que son producto de la revisión de las lecciones aprendidas y de otras fuentes de información?": [
    "Canales de comunicación interna ineficaces o insuficientes.",
    "Resistencia al cambio o baja aceptación del personal.",
    "Falta de seguimiento en la implementación de las decisiones.",
    "Baja priorización o compromiso de la alta dirección.",
    "Información compleja o difícil de comprender/aplicar.",
    "El proceso no se ha implementado o no se han presentado siniestros.",
    "Otra (especifique)."
  ],
  "De haber ejecutado el Indicador 1 del PESV \"Tasa de Siniestros Viales por nivel de pérdida\", por favor escriba sus resultados para cada caso (fatales, con heridos graves, con heridos leves, choques simples).": [
    "Indicador ejecutado y resultados disponibles.",
    "Indicador en proceso de implementación/ejecución.",
    "Indicador no ejecutado o no se tienen datos.",
    "La organización no está obligada a ejecutar este indicador.",
    "Comentarios adicionales sobre los resultados (Campo de texto abierto).",
    "Otra (especifique)."
  ]
}

# =========================================================
# 3) STOPWORDS (ES) para nube de palabras
# =========================================================
STOPWORDS_ES = {
    # artículos / pronombres / preps / conectores
    "a","ante","bajo","cabe","con","contra","de","del","desde","durante","en","entre","hacia","hasta",
    "mediante","para","por","según","sin","so","sobre","tras","y","e","o","u","ni","que","como","cuando",
    "donde","quien","quienes","cual","cuales","cuyo","cuyos","cuya","cuyas","el","la","los","las","un",
    "una","unos","unas","al","lo","le","les","se","su","sus","mi","mis","tu","tus","nuestro","nuestra",
    "nuestros","nuestras","vuestro","vuestra","vuestros","vuestras","me","te","nos","os","esto","eso",
    "aquello","este","esta","estos","estas","ese","esa","esos","esas","aquel","aquella","aquellos",
    "aquellas","aquí","allí","allá","ahí","si","sí","no","también","tampoco","más","menos","muy","ya",
    "aún","aun","pero","porque","pues","aunque","mientras","cada","otro","otra","otros","otras","tal",
    "tales","etc","sino","además","demás","algo","algunos","algunas","alguno","ningún","ninguna","ninguno",
    "todo","toda","todos","todas","casi","tan","tanto","asi","así",
    # verbos frecuentes
    "ser","es","eres","somos","soy","son","era","eran","fue","fueron","estar","está","están","estaba",
    "estaban","haber","hay","había","habían","he","has","han","hace","hacer","hacemos","hacen",
    # dominio (evitar ruido)
    "organización","empresa","entidad","colaboradores","colaborador","seguridad","vial","pregunta",
    "respuesta","respuestas","opción","sugerida","otra","especifique"
}

# =========================================================
# 4) UTILIDADES Y CACHÉS
# =========================================================
@st.cache_resource
def get_encoder(model_name: str = "paraphrase-MiniLM-L6-v2"):
    return SentenceTransformer(model_name)

def _read_excel_flexible(file_or_path, sheet_name="Correciones_Base_de_Datos_PESV_", header_row=1):
    """
    Lee el Excel permitiendo:
    - archivo subido (uploader) o ruta local
    - reintentos con distintos headers / hojas
    """
    if file_or_path is None:
        raise ValueError("No se proporcionó archivo ni ruta.")
    try:
        df = pd.read_excel(file_or_path, sheet_name=sheet_name, header=header_row)
        return df
    except Exception as e1:
        try:
            df = pd.read_excel(file_or_path, sheet_name=sheet_name, header=0)
            return df
        except Exception:
            try:
                df = pd.read_excel(file_or_path, header=header_row)
                return df
            except Exception as e3:
                raise e1

@st.cache_data(show_spinner=False)
def cargar_datos(file_obj, ruta_local, sheet_name, header_row):
    if file_obj is not None:
        return _read_excel_flexible(file_obj, sheet_name=sheet_name, header_row=header_row)
    if ruta_local:
        return _read_excel_flexible(ruta_local, sheet_name=sheet_name, header_row=header_row)
    return _read_excel_flexible("db1.xlsx", sheet_name=sheet_name, header_row=header_row)

@st.cache_data(show_spinner=False)
def precompute_opciones_embeddings(pregunta_key: str):
    """
    Devuelve (opciones, embs_opciones, enunciado_match) buscando en OPCIONES_EMBEBIDAS
    el enunciado más parecido al nombre de la columna seleccionada.
    """
    if not OPCIONES_EMBEBIDAS:
        return [], np.zeros((0, 384), dtype=np.float32), None

    encoder = get_encoder()
    base_emb = encoder.encode([str(pregunta_key)], convert_to_numpy=True)

    enunciados = list(OPCIONES_EMBEBIDAS.keys())
    enun_embs = encoder.encode(enunciados, convert_to_numpy=True)
    sims = cosine_similarity(base_emb, enun_embs).ravel()
    idx = int(sims.argmax())

    enunciado_match = enunciados[idx]
    opciones = OPCIONES_EMBEBIDAS[enunciado_match]
    embs = encoder.encode(opciones, convert_to_numpy=True) if opciones else np.zeros((0,384), np.float32)
    return opciones, embs, enunciado_match

@st.cache_data(show_spinner=False)
def sugerir_opciones(resps: pd.Series, pregunta_key: str, threshold: float = 0.55):
    """
    Sugerir, para cada respuesta abierta, la opción del banco embebido más parecida.
    """
    opciones, embs_opt, enunciado_match = precompute_opciones_embeddings(pregunta_key)
    encoder = get_encoder()

    if len(opciones) == 0 or embs_opt.shape[0] == 0 or resps.empty:
        df_sug = pd.DataFrame({
            "Respuesta": resps.values,
            "Opción sugerida": ["(sin banco de opciones)"] * len(resps),
            "Similitud": [np.nan] * len(resps)
        })
        return df_sug, enunciado_match

    embs_resp = encoder.encode(resps.tolist(), convert_to_numpy=True)
    sims = cosine_similarity(embs_resp, embs_opt)
    idx_max = sims.argmax(axis=1)
    max_vals = sims[np.arange(sims.shape[0]), idx_max]

    sugeridas = [opciones[idx_max[i]] if float(sc) >= float(threshold) else "Otra (especifique)"
                 for i, sc in enumerate(max_vals)]

    df_sug = pd.DataFrame({
        "Respuesta": resps.values,
        "Opción sugerida": sugeridas,
        "Similitud": max_vals
    })
    return df_sug, enunciado_match

def generar_excel_enriquecido(resps: pd.Series,
                              df_sugerencias: pd.DataFrame | None,
                              conteo_top: pd.Series | None,
                              df_clusters: pd.DataFrame | None,
                              metadatos: dict | None,
                              resumen_sug: pd.DataFrame | None = None,
                              pareto_df: pd.DataFrame | None = None,
                              crosstab_df: pd.DataFrame | None = None):
    """
    Genera un Excel con:
    - Respuestas, Sugerencias, Top10, Clusters, Resumen
    - Resumen_OpcionSugerida, Pareto_OpcionSugerida, Crosstab (si aplica)
    """
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        resps.to_frame(name="Respuesta").to_excel(writer, index=False, sheet_name="Respuestas")

        if df_sugerencias is not None:
            df_sugerencias.to_excel(writer, index=False, sheet_name="Sugerencias")

        if conteo_top is not None:
            conteo_df = conteo_top.reset_index()
            colname = conteo_top.index.name or "Respuesta"
            conteo_df.columns = [colname, "Frecuencia"]
            conteo_df.to_excel(writer, index=False, sheet_name="Top10")

        if df_clusters is not None:
            df_clusters.to_excel(writer, index=False, sheet_name="Clusters")

        if metadatos:
            meta_df = pd.DataFrame(list(metadatos.items()), columns=["Clave", "Valor"])
            meta_df.to_excel(writer, index=False, sheet_name="Resumen")

        if resumen_sug is not None:
            resumen_sug.to_excel(writer, index=False, sheet_name="Resumen_OpcionSugerida")

        if pareto_df is not None:
            pareto_df.to_excel(writer, index=False, sheet_name="Pareto_OpcionSugerida")

        if crosstab_df is not None:
            crosstab_df.to_excel(writer, sheet_name="Crosstab")
    output.seek(0)
    return output

# =========================================================
# 5) SIDEBAR
# =========================================================
st.sidebar.title("📁 Datos de entrada")
uploaded = st.sidebar.file_uploader("Sube tu Excel base (db1.xlsx)", type=["xlsx"])
ruta_local = st.sidebar.text_input("...o escribe una ruta local (usa r'C:\\...' en Windows o '/')", value="")
sheet_name = st.sidebar.text_input("Nombre de la hoja", value="Correciones_Base_de_Datos_PESV_")
header_row = st.sidebar.number_input("Fila de encabezados (0-based)", min_value=0, value=1, step=1)

st.sidebar.markdown("---")
st.sidebar.title("🎛 Opciones generales")
usar_sugerencias = st.sidebar.checkbox("💡 Sugerir opción más parecida (banco embebido)", value=True)
umbral = st.sidebar.slider("Umbral de similitud (0–1):", 0.0, 1.0, 0.55, 0.01)
mostrar_score = st.sidebar.checkbox("🔬 Mostrar puntaje de similitud", value=False)

st.sidebar.markdown("---")
st.sidebar.title("📊 Gráficas y análisis (Opción sugerida)")
top_n = st.sidebar.slider("Top N para gráficos", 5, 20, 10, 1)
excluir_otra = st.sidebar.checkbox("Excluir 'Otra (especifique)' en análisis", value=False)
mostrar_bar_top = st.sidebar.checkbox("Barras Top-N (Opción sugerida)", value=True)
mostrar_pastel = st.sidebar.checkbox("Gráfico de pastel (Top-N)", value=False)
mostrar_pareto = st.sidebar.checkbox("Gráfico Pareto (Top-N)", value=True)
mostrar_heatmap = st.sidebar.checkbox("Mapa de calor (crosstab)", value=False)

st.sidebar.markdown("---")
st.sidebar.title("☁️ Nube de palabras")
mostrar_nube = st.sidebar.checkbox("Mostrar nube de palabras (limpia)", value=False)
nube_usar_sugerida = st.sidebar.checkbox("Usar 'Opción sugerida' para la nube (si hay)", value=False)
min_len = st.sidebar.slider("Longitud mínima de palabra", 2, 8, 3, 1)
extra_stop = st.sidebar.text_input("Stopwords extra (separadas por coma)", value="")

st.sidebar.markdown("---")
st.sidebar.title("🤖 Clustering")
mostrar_cluster = st.sidebar.checkbox("Agrupar por similitud (clustering)", value=False)
num_clusters = st.sidebar.slider("Número de grupos (clusters):", 2, 10, 4)

# =========================================================
# 6) CARGA DE DATOS Y ESTADÍSTICAS
# =========================================================
try:
    df = cargar_datos(uploaded, ruta_local, sheet_name, header_row)
except Exception as e:
    st.error(f"Error leyendo el Excel: {e}")
    st.stop()

if df.shape[1] < 2:
    st.error("El archivo no tiene suficientes columnas. Revisa la hoja y la fila de encabezado.")
    st.stop()

preguntas = df.columns[1:]  # como en tu código original

st.title("📊 Visualizador de Encuesta PESV")

# Selector de pregunta (con key para comparar cambios)
pregunta_sel = st.sidebar.selectbox("📌 Selecciona una pregunta:", preguntas, key="pregunta_sel")

# Si cambia la pregunta, resetea la selección del crosstab
if st.session_state.get("prev_pregunta") != pregunta_sel:
    st.session_state["prev_pregunta"] = pregunta_sel
    st.session_state["crosstab_col"] = "(ninguna)"

palabra_clave = st.sidebar.text_input("🔎 Filtro por palabra clave:")

# Opciones para crosstab (todas las columnas excepto la pregunta activa)
crosstab_options = ["(ninguna)"] + [c for c in df.columns if c != pregunta_sel]
prev_val = st.session_state.get("crosstab_col", "(ninguna)")
if prev_val not in crosstab_options:
    prev_val = "(ninguna)"
    st.session_state["crosstab_col"] = prev_val
idx = crosstab_options.index(prev_val)

columna_crosstab = st.sidebar.selectbox(
    "Comparar 'Opción sugerida' vs:",
    options=crosstab_options,
    index=idx,
    key="crosstab_col",
)

tab1, tab2, tab3 = st.tabs(["Pestaña 1", "Pestaña 2", "Pestaña 3"])

with tab1:
    # =========================================================
    # 7) FILTRADO Y RESUMEN
    # =========================================================
    respuestas = df[pregunta_sel].dropna().astype(str).str.strip()
    if palabra_clave:
        respuestas = respuestas[respuestas.str.contains(palabra_clave, case=False)]

    st.subheader(f"Pregunta seleccionada: {pregunta_sel}")
    st.markdown(f"- Total de respuestas: **{len(respuestas)}**")
    st.markdown(f"- Respuestas únicas: **{respuestas.nunique()}**")
    if not respuestas.empty:
        st.markdown(f"- Respuesta más común: **{respuestas.value_counts().idxmax()}**")

    # =========================================================
    # 8) TABLA + SUGERENCIAS
    # =========================================================
    st.subheader("📄 Respuestas filtradas")
    df_sug = None
    enunciado_match = None

    if usar_sugerencias and not respuestas.empty:
        df_sug, enunciado_match = sugerir_opciones(respuestas, pregunta_sel, umbral)
        df_mostrar = df_sug if mostrar_score else df_sug.drop(columns=["Similitud"])
        st.dataframe(df_mostrar.reset_index(drop=True), use_container_width=True)
        if enunciado_match:
            st.caption(f"🔗 Banco embebido usado: “{enunciado_match}”")
    else:
        st.dataframe(respuestas.reset_index(drop=True).to_frame(name="Respuesta"), use_container_width=True)

    # =========================================================
    # 9) KPIs + GRÁFICAS basadas en Opción sugerida
    # =========================================================
    conteo = None
    pareto_df = None
    resumen_sug_df = None
    crosstab_df = None

    def serie_sugerida_limpia(df_sug_):
        s = df_sug_["Opción sugerida"].dropna().astype(str).str.strip()
        if excluir_otra:
            s = s[s != "Otra (especifique)"]
        return s

    if usar_sugerencias and df_sug is not None and "Opción sugerida" in df_sug.columns and not df_sug.empty:
        serie_sug = serie_sugerida_limpia(df_sug)

        # KPIs
        total_resp = len(df_sug)
        total_analizadas = len(serie_sug)
        cobertura = 100.0 * (total_analizadas / total_resp) if total_resp else 0.0
        top_opt = serie_sug.value_counts().idxmax() if not serie_sug.empty else "(sin datos)"
        otras_pct = 100.0 * (df_sug["Opción sugerida"].eq("Otra (especifique)").mean())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Respuestas analizadas", f"{total_analizadas:,}")
        c2.metric("Cobertura análisis", f"{cobertura:.1f}%")
        c3.metric("Opción más frecuente", top_opt)
        c4.metric("% 'Otra (especifique)'", f"{otras_pct:.1f}%")

        # Conteos completos y Top-N
        conteo_full = serie_sug.value_counts()
        conteo = conteo_full.head(top_n)
        conteo.index.name = "Opción sugerida"

        # Barras Top-N
        if mostrar_bar_top and not serie_sug.empty:
            st.subheader("📊 Frecuencia Top-N (Opción sugerida)")
            st.bar_chart(conteo)

        # Pastel Top-N
        if mostrar_pastel and not serie_sug.empty:
            st.subheader("🥧 Distribución (Top-N)")
            fig, ax = plt.subplots()
            ax.pie(conteo.values, labels=conteo.index, autopct="%1.1f%%", startangle=90)
            ax.axis("equal")
            st.pyplot(fig)

        # Pareto
        if mostrar_pareto and not serie_sug.empty:
            st.subheader("📈 Pareto (Top-N)")
            freqs = conteo.values
            labels = list(conteo.index)
            cum_pct = np.cumsum(freqs) / freqs.sum() * 100.0

            fig, ax1 = plt.subplots()
            ax1.bar(labels, freqs)
            ax1.set_ylabel("Frecuencia")
            ax1.set_xticks(range(len(labels)))
            ax1.set_xticklabels(labels, rotation=45, ha="right")

            ax2 = ax1.twinx()
            ax2.plot(range(len(labels)), cum_pct, marker="o")
            ax2.set_ylabel("% acumulado")
            ax2.set_ylim(0, 110)
            st.pyplot(fig)

            # DataFrame Pareto completo (para Excel)
            freqs_full = conteo_full.values
            labels_full = list(conteo_full.index)
            cum_pct_full = np.cumsum(freqs_full) / freqs_full.sum() * 100.0
            pareto_df = pd.DataFrame({
                "Opción sugerida": labels_full,
                "Frecuencia": freqs_full,
                "Porcentaje": np.round(100.0 * freqs_full / freqs_full.sum(), 2),
                "Porcentaje_acumulado": np.round(cum_pct_full, 2),
            })

        # Heatmap (crosstab) Opción sugerida vs otra columna
        if mostrar_heatmap and columna_crosstab != "(ninguna)":
            if columna_crosstab in df.columns:
                base = pd.DataFrame({
                    "opcion": serie_sugerida_limpia(df_sug),
                    "comp": df[columna_crosstab].astype(str).str.strip()
                }).dropna()
                if not base.empty:
                    top_op = base["opcion"].value_counts().head(top_n).index
                    top_comp = base["comp"].value_counts().head(top_n).index
                    base_fil = base[base["opcion"].isin(top_op) & base["comp"].isin(top_comp)]

                    crosstab_df = pd.crosstab(base_fil["opcion"], base_fil["comp"])
                    st.subheader("🗺️ Mapa de calor (Crosstab)")
                    fig, ax = plt.subplots()
                    im = ax.imshow(crosstab_df.values, aspect="auto")
                    ax.set_xticks(range(crosstab_df.shape[1]))
                    ax.set_yticks(range(crosstab_df.shape[0]))
                    ax.set_xticklabels(crosstab_df.columns, rotation=45, ha="right")
                    ax.set_yticklabels(crosstab_df.index)
                    ax.set_xlabel(columna_crosstab)
                    ax.set_ylabel("Opción sugerida")
                    fig.colorbar(im, ax=ax, label="Frecuencia")
                    st.pyplot(fig)
                else:
                    st.info("No hay datos suficientes para el crosstab con la columna seleccionada.")
            else:
                st.info("Selecciona una columna válida para el crosstab.")

    # =========================================================
    # 10) NUBE DE PALABRAS (limpia)
    # =========================================================
    if mostrar_nube and not respuestas.empty:
        st.subheader("☁️ Nube de palabras (palabras clave)")
        # Base para la nube: opción sugerida (si disponible) o respuestas originales
        if nube_usar_sugerida and usar_sugerencias and df_sug is not None and "Opción sugerida" in df_sug.columns:
            serie_nube = df_sug["Opción sugerida"]
        else:
            serie_nube = respuestas

        stop_dynamic = set([s.strip().lower() for s in extra_stop.split(",") if s.strip()])
        stopwords = STOPWORDS_ES.union(stop_dynamic)

        tokens = []
        for txt in serie_nube.astype(str).tolist():
            for w in re.findall(r"\b[\wáéíóúñüÁÉÍÓÚÑÜ]+\b", txt.lower()):
                if w.isdigit():
                    continue
                if len(w) < int(min_len):
                    continue
                if w in stopwords:
                    continue
                tokens.append(w)

        if len(tokens) == 0:
            st.info("No hay palabras clave después de aplicar stopwords y filtros.")
        else:
            texto_limpio = " ".join(tokens)
            wc = WordCloud(width=800, height=400, background_color="white",
                           stopwords=stopwords, collocations=False).generate(texto_limpio)
            fig, ax = plt.subplots()
            ax.imshow(wc, interpolation='bilinear')
            ax.axis("off")
            st.pyplot(fig)

    # =========================================================
    # 11) CLUSTERING (opcional, sobre respuestas originales)
    # =========================================================
    df_clusters_export = None
    if mostrar_cluster and not respuestas.empty:
        st.subheader("🤖 Agrupación semántica de respuestas similares")
        encoder = get_encoder()
        embeddings = encoder.encode(respuestas.tolist(), convert_to_numpy=True)
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        grupos = kmeans.fit_predict(embeddings)
        df_clusters = pd.DataFrame({"Respuesta": respuestas.values, "Grupo": grupos})
        for g in sorted(df_clusters["Grupo"].unique()):
            st.markdown(f"### 🧩 Grupo {g + 1}")
            for r in df_clusters[df_clusters["Grupo"] == g]["Respuesta"].head(5):
                st.markdown(f"- {r}")
            if len(df_clusters[df_clusters["Grupo"] == g]) > 5:
                st.markdown("...")
        df_clusters_export = df_clusters

    # =========================================================
    # 12) EXCEL ENRIQUECIDO
    # =========================================================
    meta = {
        "Pregunta seleccionada": str(pregunta_sel),
        "Filtro palabra clave": palabra_clave or "(sin filtro)",
        "Umbral sugerencia": umbral if usar_sugerencias else "(no aplicado)",
        "Banco embebido (match)": enunciado_match or "(no disponible)",
        "Total respuestas": len(respuestas),
        "Respuestas únicas": respuestas.nunique()
    }

    # Resumen por opción sugerida (para Excel)
    if usar_sugerencias and df_sug is not None and "Opción sugerida" in df_sug.columns and not df_sug.empty:
        serie_export = df_sug["Opción sugerida"].dropna().astype(str).str.strip()
        if excluir_otra:
            serie_export = serie_export[serie_export != "Otra (especifique)"]
        if not serie_export.empty:
            conteo_export = serie_export.value_counts()
            resumen_sug_df = pd.DataFrame({
                "Opción sugerida": conteo_export.index,
                "Frecuencia": conteo_export.values,
                "Porcentaje": np.round(100.0 * conteo_export.values / conteo_export.values.sum(), 2)
            })
    else:
        resumen_sug_df = None

    excel_bytes = generar_excel_enriquecido(
        respuestas,
        df_sugerencias=df_sug if usar_sugerencias else None,
        conteo_top=conteo,                 # Serie del top usado en la barra
        df_clusters=df_clusters_export,
        metadatos=meta,
        resumen_sug=resumen_sug_df,        # Conteo completo y %
        pareto_df=pareto_df,               # Pareto completo
        crosstab_df=crosstab_df            # Crosstab si se generó
    )

    st.download_button(
        label="💾 Descargar Excel enriquecido",
        data=excel_bytes,
        file_name="analisis_encuesta_PESV.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    st.success("Listo ✅. Análisis y gráficas basadas en la 'Opción sugerida' agregados y exportados al Excel.")

with tab2:
    st.info("Contenido disponible próximamente.")

with tab3:
    st.info("Contenido disponible próximamente.")
