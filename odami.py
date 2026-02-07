import streamlit as st
import pandas as pd
import re
import unicodedata

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(
    page_title="Buscador Lingüístico Ódami",
    page_icon="🌵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 1. CAPA DE DATOS ---
@st.cache_data
def load_data():
    """
    Carga el diccionario CSV y lo prepara para búsquedas rápidas.
    Maneja errores si el archivo no existe.
    """
    try:
        df = pd.read_csv("vocabulario_odami_rivas_vega.csv")
        # Limpieza básica para asegurar que no haya nulos
        df = df.fillna("")
        return df
    except FileNotFoundError:
        st.error("⚠️ No se encontró el archivo 'vocabulario_odami_rivas_vega.csv'. Asegúrate de descargarlo y ponerlo en la misma carpeta.")
        return pd.DataFrame(columns=["odami", "spanish"])

# --- 2. CAPA LINGÜÍSTICA (EL MOTOR) ---

def normalize_text(text):
    """
    Normaliza texto para búsquedas:
    - Elimina acentos estándar del español (para facilitar búsqueda).
    - Mantiene caracteres especiales del Ódami si es necesario, 
      pero para búsqueda laxa los simplifica.
    - Convierte a minúsculas.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    # Descomposición NFD para separar acentos
    text = unicodedata.normalize('NFD', text)
    # Filtrar caracteres diacríticos (excepto la diéresis si es crucial, pero aquí simplificamos)
    text = "".join(c for c in text if unicodedata.category(c) != 'Mn')
    return text

def levenshtein_distance(s1, s2):
    """
    Calcula la distancia de edición entre dos cadenas (Algoritmo Levenshtein).
    Sin librerías externas para máxima portabilidad.
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]

def analyze_morphology(word):
    """
    Intenta descomponer una palabra ódami basándose en sufijos comunes
    documentados en la gramática (Bascom/Carrillo).
    Retorna la raíz potencial y los morfemas detectados.
    """
    # Lista de sufijos comunes (Gramática Ódami)
    # Ordenados por longitud para evitar falsos positivos cortos
    suffixes = [
        ("tadai", "Pasado Imperfecto / Remoto"),
        ("kami", "Participio / El que..."),
        ("dhai", "Imperativo / Causativo"),
        ("gai", "Estativo / Abstracto"),
        ("ana", "Locativo (En...)"),
        ("ni", "Futuro / Potencial"),
        ("in", "Sujeto 1ra Persona (Yo)")
    ]
    
    detected = []
    root = word
    
    # Proceso iterativo de stripping (de derecha a izquierda)
    found_suffix = True
    while found_suffix:
        found_suffix = False
        for suffix, desc in suffixes:
            if root.endswith(suffix) and len(root) > len(suffix) + 1: # +1 para dejar algo de raíz
                detected.append(f"-{suffix} ({desc})")
                root = root[:-len(suffix)]
                found_suffix = True
                break # Reiniciar loop para buscar más sufijos en la nueva raíz
                
    return root, detected

# --- 3. LÓGICA DE BÚSQUEDA ---
def search_engine(query, df, direction="es_to_od"):
    results = []
    query_norm = normalize_text(query)
    
    if not query_norm:
        return results

    # Columnas según dirección
    col_target = "odami" if direction == "od_to_es" else "spanish"
    col_result = "spanish" if direction == "od_to_es" else "odami"

    # A. Búsqueda Exacta y Parcial (Substring)
    for idx, row in df.iterrows():
        val = normalize_text(row[col_target])
        if query_norm in val:
            score = 100 if query_norm == val else 85 # Prioridad a exactos
            results.append({
                "Término": row[col_target],
                "Traducción": row[col_result],
                "Tipo": "Coincidencia",
                "Score": score
            })

    # B. Análisis Morfológico (Solo si buscamos Ódami -> Español)
    morph_info = None
    if direction == "od_to_es" and len(results) == 0:
        root, detected_suffixes = analyze_morphology(query_norm)
        if detected_suffixes:
            morph_info = {
                "root": root,
                "suffixes": detected_suffixes
            }
            # Buscar la raíz extraída
            for idx, row in df.iterrows():
                val = normalize_text(row["odami"])
                if root == val:
                    results.append({
                        "Término": query, # Mostramos la original
                        "Traducción": f"Raíz: {row['spanish']} + {' '.join(detected_suffixes)}",
                        "Tipo": "Análisis Morfológico",
                        "Score": 90
                    })

    # C. Búsqueda Difusa (Fuzzy) - Solo si hay pocos resultados
    if len(results) < 3:
        for idx, row in df.iterrows():
            val = normalize_text(row[col_target])
            # Optimización: Solo calcular si la longitud es similar
            if abs(len(val) - len(query_norm)) <= 2:
                dist = levenshtein_distance(query_norm, val)
                # Umbral de tolerancia: 1 error por cada 4 letras aprox
                threshold = max(1, len(query_norm) // 4)
                
                if dist <= threshold and dist > 0: # >0 para no duplicar exactos
                    results.append({
                        "Término": row[col_target],
                        "Traducción": row[col_result],
                        "Tipo": f"¿Quisiste decir...?",
                        "Score": 70 - dist
                    })

    # Ordenar por relevancia
    results.sort(key=lambda x: x["Score"], reverse=True)
    return results, morph_info

# --- 4. INTERFAZ GRÁFICA (FRONTEND) ---

st.title("🌲 Traductor Ódami - Español")
st.markdown("""
*Proyecto de rescate lingüístico del Tepehuano del Norte.* Basado en el corpus de Rivas Vega, Carrillo y Bascom.
""")

# Sidebar con controles
with st.sidebar:
    st.header("Configuración")
    direction = st.radio(
        "Dirección de traducción:",
        ("Español ➡️ Ódami", "Ódami ➡️ Español")
    )
    st.info("💡 **Tip:** El buscador ignora acentos y mayúsculas. Intenta buscar raíces si no encuentras la palabra conjugada.")

# Carga de datos
df = load_data()
st.write(f"📚 **{len(df)}** entradas cargadas en la base de datos.")

# Input principal
query = st.text_input("Escribe una palabra:", placeholder="Ej: comer, gogoxi, casa...", key="search_box")

if query:
    mode_code = "od_to_es" if "Ódami" in direction and direction.startswith("Ódami") else "es_to_od"
    results, morph_data = search_engine(query, df, mode_code)
    
    st.divider()
    
    # Mostrar desglose morfológico si existe
    if morph_data:
        st.success("🔍 **Patrón Gramatical Detectado**")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Palabra Original", query)
        with col2:
            st.metric("Raíz Detectada", morph_data["root"])
        with col3:
            st.metric("Sufijos", len(morph_data["suffixes"]))
        
        st.caption(f"Estructura: `{' + '.join([morph_data['root']] + morph_data['suffixes'])}`")
        st.divider()

    # Mostrar lista de resultados
    if results:
        for res in results:
            with st.container():
                # Diseño de tarjeta para cada resultado
                c1, c2 = st.columns([1, 3])
                with c1:
                    st.markdown(f"**{res['Término']}**")
                    if res['Tipo'] != "Coincidencia":
                        st.caption(f"({res['Tipo']})")
                with c2:
                    st.markdown(f"#### {res['Traducción']}")
                st.markdown("---")
    else:
        st.warning("No se encontraron resultados exactos ni aproximados.")
        if mode_code == "od_to_es":
            st.markdown("Intenta simplificar la palabra (quita sufijos como *-tadai, -gai, -in*).")

# Footer académico
st.markdown("""
<div style="text-align: center; color: grey; font-size: 0.8em; margin-top: 50px;">
    Desarrollado con Python & Streamlit | Fuentes: INALI, ILV, Archivo de Lenguas Indígenas
</div>
""", unsafe_allow_html=True)