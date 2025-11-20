"""
🌍 Análisis de Recurrencia Sísmica Interactivo
---------------------------------------------
USGS / CSV + Mc (MAXC) + Declustering + Gutenberg-Richter + Bootstrap + Monte Carlo

Autora: Yanina Castro
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from datetime import datetime
import pydeck as pdk
import plotly.graph_objects as go
from scipy import stats
from collections import deque
import matplotlib.pyplot as plt
import folium
from folium.plugins import Draw
from streamlit_folium import st_folium

# -------------------------------------------------------------------
# CONFIGURACIÓN DE LA PÁGINA
# -------------------------------------------------------------------
st.set_page_config(page_title="Análisis Sísmico", page_icon="🌍", layout="wide")

# Estilos personalizados
st.markdown("""
    <style>
    /* Cambiar color del botón primario a azul con transparencia */
    div.stButton > button[kind="primary"] {
        background-color: rgba(74, 144, 226, 0.8) !important;
        border-color: rgba(74, 144, 226, 0.8) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: rgba(53, 122, 189, 0.9) !important;
        border-color: rgba(53, 122, 189, 0.9) !important;
    }
    div.stButton > button[kind="primary"]:focus {
        box-shadow: none !important;
        border-color: rgba(74, 144, 226, 0.8) !important;
        color: white !important;
    }
    
    /* Botón Reset - rojo con transparencia */
    button[data-testid="baseButton-secondary"][key="reset_button"],
    div.stButton > button:not([kind="primary"]) {
        background-color: rgba(220, 53, 69, 0.7) !important;
        border-color: rgba(220, 53, 69, 0.7) !important;
        color: white !important;
    }
    div.stButton > button:not([kind="primary"]):hover {
        background-color: rgba(200, 35, 51, 0.85) !important;
        border-color: rgba(200, 35, 51, 0.85) !important;
    }
    
    /* Ocultar iconos de enlace en los encabezados */
    .stHeadingWithActionElements > div > button,
    h1 > a, h2 > a, h3 > a,
    [data-testid="stHeaderActionElements"] {
        display: none !important;
        visibility: hidden !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🌍 Análisis de Recurrencia Sísmica Interactivo")
st.markdown("#### Descarga/CSV · Mc (MAXC) · Declustering · Gutenberg-Richter · Monte Carlo")

# -------------------------------------------------------------------
# PARÁMETROS DE CONVERSIÓN
# -------------------------------------------------------------------
PARAMETROS_CONVERSION = {
    'Global (Scordilis 2006)': {
        'mb': (1.03, 0.85),
        'ms': (2.07, 0.67),
        'ml': (0.0, 1.0),
        'md': (0.0, 1.0),
        'ref': 'Scordilis (2006) - Estándar global',
        'nota': 'Validado con >3000 eventos. ML y md como aproximación.'
    },
    'Argentina (INPRES 2022) 🇦🇷': {
        'mb': (0.10, 0.91),
        'ms': (0.07, 0.95),
        'ml': (0.13, 0.89),
        'md': (0.20, 0.85),
        'ref': 'INPRES (2022) - Jornadas AIER',
        'nota': 'Calibrado para Argentina (Nuevo Mapa de Amenaza Sísmica)'
    },
    'Chile (Barrientos 1980) 🇨🇱': {
        'mb': (0.85, 0.63),
        'ms': (0.61, 1.03),
        'ml': (0.0, 1.0),
        'md': (0.0, 1.0),
        'ref': 'Barrientos (1980)',
        'nota': 'Subducción chilena'
    },
    'Personalizado ✏️': {
        'mb': (None, None),
        'ms': (None, None),
        'ml': (None, None),
        'md': (None, None),
        'ref': 'Usuario',
        'nota': 'Define tus propios coeficientes'
    }
}

# -------------------------------------------------------------------
# FUNCIONES AUXILIARES
# -------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def descargar_usgs(lat_min, lat_max, lon_min, lon_max, fecha_inicio, fecha_fin, mag_min):
    """Descarga catálogo USGS en formato estándar."""
    url = "https://earthquake.usgs.gov/fdsnws/event/1/query"

    params = {
        'format': 'geojson',
        'starttime': fecha_inicio.strftime('%Y-%m-%d'),
        'endtime':   fecha_fin.strftime('%Y-%m-%d'),
        'minlatitude':  lat_min,
        'maxlatitude':  lat_max,
        'minlongitude': lon_min,
        'maxlongitude': lon_max,
        'minmagnitude': mag_min,
        'orderby': 'time-asc',
        'limit': 20000
    }

    try:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()

        eventos = []
        for f in data["features"]:
            p = f["properties"]
            c = f["geometry"]["coordinates"]
            eventos.append({
                "time": pd.to_datetime(p["time"], unit="ms"),
                "latitude":  c[1],
                "longitude": c[0],
                "depth":     c[2],
                "mag":       p["mag"],
                "magType":   p["magType"],
            })
        df = pd.DataFrame(eventos)
        
        # Validar que hay datos y columna time
        if df.empty or "time" not in df.columns:
            return df, None
        
        # Convertir de UTC a hora de Argentina (UTC-3)
        df["time"] = df["time"].dt.tz_localize("UTC").dt.tz_convert("America/Argentina/Buenos_Aires")
        return df, None
    except Exception as e:
        return None, str(e)


def unificar_magnitudes(df, params_dict):
    """Convierte todas las magnitudes a Mw usando las ecuaciones elegidas."""
    df = df.copy()

    def convertir(row):
        mag_type = str(row["magType"]).lower()
        m = row["mag"]
        if pd.isna(m):
            return np.nan

        # ya es momento Mw
        if mag_type in ["mw", "mwc", "mww", "mwr", "mwb"]:
            return m

        if mag_type in params_dict and params_dict[mag_type][0] is not None:
            a, b = params_dict[mag_type]
            return a + b * m

        # fallback: la tratamos como Mw
        return m

    df["Mw"] = df.apply(convertir, axis=1)
    return df


def calcular_mc_maxc(df, bin_width=0.1):
    """Calcula Mc por MAXC (máximo de la distribución de magnitudes)."""
    mags = df["Mw"].dropna().values
    if len(mags) == 0:
        raise ValueError("No hay Mw válidas para calcular Mc.")

    mags_min = mags.min()
    mags_max = mags.max()

    bins = np.arange(mags_min, mags_max + bin_width, bin_width)
    counts, edges = np.histogram(mags, bins=bins)

    if counts.sum() == 0:
        raise ValueError("Histograma vacío para Mw.")

    idx = np.argmax(counts)
    # centro del bin de máximo recuento
    Mc = (edges[idx] + edges[idx + 1]) / 2.0
    return Mc, counts, edges, mags_min, mags_max


def declustering_gardner_knopoff(df, K=50, max_ventana_dias=100, progress_callback=None):
    """
    Declustering temporal tipo Gardner-Knopoff simplificado.
    Usa ventanas ≤ 100 días para evitar problemas de performance.
    t_ij = K * 10^(0.5 Mj − 1.5), truncado a max_ventana_dias.
    """
    df = df.sort_values("time").reset_index(drop=True).copy()
    if "Mw" not in df.columns:
        raise ValueError("Falta columna Mw para declustering.")

    n = len(df)
    if n == 0:
        df["is_mainshock"] = []
        return df

    mainshocks = [True]
    candidatos = deque([0])
    paso = max(1, n // 100)

    for i in range(1, n):
        ti = df.loc[i, "time"]

        # limpiar candidatos viejos (más de max_ventana_dias)
        while candidatos:
            j0 = candidatos[0]
            tj0 = df.loc[j0, "time"]
            if (ti - tj0).days > max_ventana_dias:
                candidatos.popleft()
            else:
                break

        es_main = True
        for j in list(candidatos):
            if not mainshocks[j]:
                continue
            tj = df.loc[j, "time"]
            Mj = df.loc[j, "Mw"]
            if pd.isna(Mj):
                continue

            dt = (ti - tj).days
            ventana_j = K * (10 ** (0.5 * Mj - 1.5))
            ventana_j = min(ventana_j, max_ventana_dias)

            if dt <= ventana_j:
                es_main = False
                break

        mainshocks.append(es_main)
        if es_main:
            candidatos.append(i)

        if progress_callback and (i % paso == 0 or i == n - 1):
            progress_callback(i / max(1, n - 1))

    df["is_mainshock"] = mainshocks
    return df[df["is_mainshock"]].copy()


def gutenberg_richter(df, Mc):
    """Ajusta Gutenberg-Richter a eventos Mw ≥ Mc."""
    df = df[df["Mw"] >= Mc].copy()
    mags = df["Mw"].dropna().values
    if len(mags) < 5:
        raise ValueError("Muy pocos eventos ≥ Mc para ajustar G-R.")

    mag_bins = np.arange(Mc, mags.max() + 0.1, 0.1)
    counts, edges = np.histogram(mags, bins=mag_bins)
    N_cum = np.cumsum(counts[::-1])[::-1]
    M = (edges[:-1] + edges[1:]) / 2

    mask = N_cum > 0
    M_fit = M[mask]
    logN = np.log10(N_cum[mask])

    slope, intercept, r_value, _, _ = stats.linregress(M_fit, logN)
    a = intercept
    b = -slope
    R2 = r_value ** 2

    return a, b, R2, M, N_cum, M_fit, logN


def bootstrap_gr(df, Mc, n_iter, progress_callback=None):
    """Bootstrap de parámetros G-R."""
    df = df[df["Mw"] >= Mc].dropna(subset=["Mw"]).copy()
    n = len(df)
    if n < 5:
        return np.array([]), np.array([])

    a_vals, b_vals = [], []
    paso = max(1, n_iter // 100)

    for k in range(n_iter):
        muestra = df.sample(n=n, replace=True)
        try:
            a, b, _, _, _, _, _ = gutenberg_richter(muestra, Mc)
            a_vals.append(a)
            b_vals.append(b)
        except Exception:
            pass

        if progress_callback and (k % paso == 0 or k == n_iter - 1):
            progress_callback((k + 1) / n_iter)

    return np.array(a_vals), np.array(b_vals)


def monte_carlo(a_boot, b_boot, magnitudes, horizontes, n_sim, duracion, progress_callback=None):
    """Simulaciones Monte Carlo para distintos umbrales y horizontes."""
    resultados = {}
    total = len(magnitudes) * len(horizontes) * n_sim
    total = max(1, total)
    k = 0
    paso = max(1, total // 100)

    for M in magnitudes:
        resultados[M] = {}
        for h in horizontes:
            Ns = []
            for _ in range(n_sim):
                idx = np.random.randint(0, len(a_boot))
                a = a_boot[idx]
                b = b_boot[idx]
                lam_M = 10 ** (a - b * M) / duracion
                lam_t = lam_M * h
                
                if pd.isna(lam_t) or lam_t < 0:
                    Ns.append(0)
                else:
                    Ns.append(np.random.poisson(lam_t))

                k += 1
                if progress_callback and (k % paso == 0 or k == total):
                    progress_callback(k / total)

            Ns = np.array(Ns)
            resultados[M][h] = {
                "N": Ns,
                "mean": Ns.mean(),
                "std": Ns.std(),
                "P_N_geq_1": (Ns >= 1).mean(),
                "P_N_geq_2": (Ns >= 2).mean(),
                "lambda": 10 ** (a_boot.mean() - b_boot.mean() * M) / duracion,
                "Tr": 1 / (10 ** (a_boot.mean() - b_boot.mean() * M) / duracion),
            }

    return resultados


def mostrar_mapa(df):
    """Mapa simple con pydeck de los eventos."""
    if df.empty:
        st.info("Sin eventos para mostrar en el mapa.")
        return

    # Preparar datos para visualización
    df_map = df.copy()
    
    # Formatear fecha y magnitud para tooltip
    df_map["formatted_time"] = df_map["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_map["formatted_mw"] = df_map["Mw"].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "N/A")
    
    # Asignar colores según magnitud
    def get_color(row):
        m = row["Mw"]
        if pd.isna(m): return [200, 200, 200, 160] # Gris si no hay Mw
        if m < 4.0:
            return [0, 255, 0, 160]   # Verde
        elif m < 5.0:
            return [255, 255, 0, 160] # Amarillo
        elif m < 6.0:
            return [255, 165, 0, 160] # Naranja
        elif m < 7.0:
            return [255, 69, 0, 160]  # Rojo naranja
        else:
            return [255, 0, 0, 160]   # Rojo puro
    df_map["fill_color"] = df_map.apply(get_color, axis=1)

    # Radio dinámico según magnitud (base * Mw)
    df_map["radius"] = df_map["Mw"].apply(lambda x: max(5000, x * 2000) if pd.notna(x) else 5000)

    # Reset index para evitar problemas con Pydeck
    df_map = df_map.reset_index(drop=True)

    mid_lat = float(df_map["latitude"].mean())
    mid_lon = float(df_map["longitude"].mean())

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=df_map,
        get_position=["longitude", "latitude"],
        get_radius="radius",
        get_fill_color="fill_color",
        filled=True,
        pickable=True,
        auto_highlight=True,
        radius_scale=1,
        radius_max_pixels=30,
        stroked=True,
        get_line_color=[50, 50, 50, 200],
        get_line_width=500,
        line_width_min_pixels=1,
    )

    view_state = pdk.ViewState(
        latitude=mid_lat,
        longitude=mid_lon,
        zoom=5,
        pitch=0,
    )

    r = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip={"text": "Fecha: {formatted_time}\nMw: {formatted_mw}\nProfundidad: {depth} km"},
    )

    st.pydeck_chart(r, use_container_width=True)

    # Leyenda de colores
    legend_html = """
    <div style="display: flex; flex-direction: row; gap: 15px; font-size: 12px; margin-top: 10px;">
        <div style="display: flex; align-items: center;"><div style="width: 12px; height: 12px; background: rgba(0, 255, 0, 0.6); border-radius: 50%; margin-right: 5px;"></div>&lt; 4.0</div>
        <div style="display: flex; align-items: center;"><div style="width: 12px; height: 12px; background: rgba(255, 255, 0, 0.6); border-radius: 50%; margin-right: 5px;"></div>4.0 - 4.9</div>
        <div style="display: flex; align-items: center;"><div style="width: 12px; height: 12px; background: rgba(255, 165, 0, 0.6); border-radius: 50%; margin-right: 5px;"></div>5.0 - 5.9</div>
        <div style="display: flex; align-items: center;"><div style="width: 12px; height: 12px; background: rgba(255, 69, 0, 0.6); border-radius: 50%; margin-right: 5px;"></div>6.0 - 6.9</div>
        <div style="display: flex; align-items: center;"><div style="width: 12px; height: 12px; background: rgba(255, 0, 0, 0.6); border-radius: 50%; margin-right: 5px;"></div>≥ 7.0</div>
    </div>
    """
    st.markdown(legend_html, unsafe_allow_html=True)


# -------------------------------------------------------------------
# SIDEBAR – CONFIGURACIÓN
# -------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuración general")

    # Conversión de magnitudes
    st.subheader("Conversión a Mw")
    region_conv = st.selectbox("Región", list(PARAMETROS_CONVERSION.keys()), index=1)
    st.caption(PARAMETROS_CONVERSION[region_conv]["ref"])
    st.caption(PARAMETROS_CONVERSION[region_conv]["nota"])

    if "Personalizado" in region_conv:
        st.markdown("**mb → Mw**")
        a_mb = st.number_input("α_mb", 0.0, 5.0, 0.10, 0.01)
        b_mb = st.number_input("β_mb", 0.0, 5.0, 0.91, 0.01)
        st.markdown("**Ms → Mw**")
        a_ms = st.number_input("α_ms", 0.0, 5.0, 0.07, 0.01)
        b_ms = st.number_input("β_ms", 0.0, 5.0, 0.95, 0.01)
        st.markdown("**ML → Mw**")
        a_ml = st.number_input("α_ML", 0.0, 5.0, 0.13, 0.01)
        b_ml = st.number_input("β_ML", 0.0, 5.0, 0.89, 0.01)
        st.markdown("**md → Mw**")
        a_md = st.number_input("α_md", 0.0, 5.0, 0.20, 0.01)
        b_md = st.number_input("β_md", 0.0, 5.0, 0.85, 0.01)

        params_conv = {
            "mb": (a_mb, b_mb),
            "ms": (a_ms, b_ms),
            "ml": (a_ml, b_ml),
            "md": (a_md, b_md),
        }
    else:
        params_conv = PARAMETROS_CONVERSION[region_conv]

    st.markdown("---")
    st.subheader("Descarga USGS")
    mag_min_usgs = st.number_input("Magnitud mínima USGS", 2.0, 7.0, 3.0, 0.1)

    st.markdown("---")
    st.subheader("Declustering")
    usar_declustering = st.checkbox("Aplicar declustering (Gardner-Knopoff)", True)
    K_decl = st.slider("K (días) en t = K·10^(0.5M−1.5)", 10, 100, 50)
    st.caption("La ventana máxima se trunca a 100 días.")

    st.markdown("---")
    st.subheader("Bootstrap")
    n_bootstrap = st.slider("Iteraciones bootstrap", 1000, 10000, 5000, 1000)

    st.markdown("---")
    st.subheader("Monte Carlo")
    n_mc = st.slider("Simulaciones Monte Carlo", 2000, 20000, 10000, 1000)
    usar_mult_h = st.checkbox("Varios horizontes", False)
    if usar_mult_h:
        horizontes = st.multiselect("Horizontes (años)", [10, 25, 50, 75, 100], [50, 100])
    else:
        horizonte_unico = st.slider("Horizonte (años)", 10, 200, 50, 5)
        horizontes = [horizonte_unico]

    umbrales_mc = st.multiselect(
        "Umbrales de magnitud para Monte Carlo",
        [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0],
        [5.0, 6.0, 7.0],
    )

# -------------------------------------------------------------------
# TABS
# -------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["🗺️ Selección y datos", "📊 Mc + Declustering", "📈 Gutenberg-Richter", "🎲 Monte Carlo"]
)

# -------------------------------------------------------------------
# TAB 1 – SELECCIÓN Y DATOS
# -------------------------------------------------------------------
with tab1:
    st.subheader("Fuente de datos y selección de región")

    fuente = st.radio("Fuente de datos", ["Descargar de USGS", "Subir CSV"])

    if fuente == "Descargar de USGS":
        st.markdown("### Seleccionar región")
        
        # Inicializar session_state si no existen
        if 'lat_min' not in st.session_state: st.session_state['lat_min'] = -35.0
        if 'lat_max' not in st.session_state: st.session_state['lat_max'] = -28.0
        if 'lon_min' not in st.session_state: st.session_state['lon_min'] = -72.0
        if 'lon_max' not in st.session_state: st.session_state['lon_max'] = -65.0

        # Función para mostrar el mapa
        def mostrar_selector_mapa():
            m = folium.Map(location=[(st.session_state['lat_min'] + st.session_state['lat_max'])/2, 
                                     (st.session_state['lon_min'] + st.session_state['lon_max'])/2], 
                           zoom_start=5)
            
            Draw(
                export=False,
                position='topleft',
                draw_options={'polyline': False, 'polygon': False, 'circle': False, 'marker': False, 'circlemarker': False, 'rectangle': True},
                edit_options={'edit': False, 'remove': False}
            ).add_to(m)

            # Dibujar el rectángulo actual si existe
            folium.Rectangle(
                bounds=[[st.session_state['lat_min'], st.session_state['lon_min']], 
                        [st.session_state['lat_max'], st.session_state['lon_max']]],
                color='#ff7800',
                fill=True,
                fill_color='#ffff00',
                fill_opacity=0.2
            ).add_to(m)

            output = st_folium(m, width=None, height=400, use_container_width=True)
            return output

        st.caption("💡 Para cambiar la selección, simplemente dibuja un nuevo rectángulo sobre el mapa.")
        # Mostrar mapa y capturar output
        map_output = mostrar_selector_mapa()

        # Actualizar coordenadas si se dibujó un rectángulo
        if map_output and map_output.get("all_drawings"):
            last_drawing = map_output["all_drawings"][-1]
            if last_drawing['geometry']['type'] == 'Polygon':
                coords = last_drawing['geometry']['coordinates'][0]
                lons = [c[0] for c in coords]
                lats = [c[1] for c in coords]
                st.session_state['lat_min'] = min(lats)
                st.session_state['lat_max'] = max(lats)
                st.session_state['lon_min'] = min(lons)
                st.session_state['lon_max'] = max(lons)
                st.rerun()

        colA, colB = st.columns(2)
        with colA:
            lat_min = st.number_input("Lat mín", -90.0, 90.0, key='lat_min', format="%.2f")
            lat_max = st.number_input("Lat máx", -90.0, 90.0, key='lat_max', format="%.2f")
        with colB:
            lon_min = st.number_input("Lon mín", -180.0, 180.0, key='lon_min', format="%.2f")
            lon_max = st.number_input("Lon máx", -180.0, 180.0, key='lon_max', format="%.2f")

        colC, colD = st.columns(2)
        with colC:
            fecha_inicio = st.date_input(
                "Inicio",
                datetime(1944, 1, 1).date(),
                min_value=datetime(1800, 1, 1).date(),
                max_value=datetime.now().date()
            )
        with colD:
            fecha_fin = st.date_input(
                "Fin",
                datetime.now().date(),
                min_value=datetime(1800, 1, 1).date(),
                max_value=datetime.now().date()
            )

        # Validación de fecha futura (warning)
        if fecha_fin > datetime.now().date():
            st.warning("⚠️ Has seleccionado una fecha futura. Asegurate de que sea correcto.")

        duracion = (fecha_fin - fecha_inicio).days / 365.25
        st.metric("Duración del catálogo", f"{duracion:.1f} años")

        # Botones de descarga y reset
        col_btn1, col_btn2 = st.columns([1, 1])
        with col_btn1:
            btn_descargar = st.button("🚀 Descargar y homogeneizar", type="primary", use_container_width=True)
        with col_btn2:
            btn_reset = st.button("🔄 Reset", use_container_width=True, key="reset_button")
        
        # Acción del botón Reset
        if btn_reset:
            # Limpiar session_state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.success("✅ Todos los datos han sido limpiados. Refresca la página para volver a los valores por defecto.")
            st.rerun()

        if btn_descargar:
            # Validaciones previas a la descarga
            errores = []
            if lat_min >= lat_max:
                errores.append("La latitud mínima debe ser menor que la latitud máxima.")
            if lon_min >= lon_max:
                errores.append("La longitud mínima debe ser menor que la longitud máxima.")
            if fecha_inicio > fecha_fin:
                errores.append("La fecha de inicio debe ser anterior a la fecha de fin.")

            if errores:
                for e in errores:
                    st.error(e)
            else:
                try:
                    with st.spinner("⏳ Descargando datos de USGS..."):
                        df_raw, err = descargar_usgs(
                            lat_min, lat_max, lon_min, lon_max,
                            fecha_inicio, fecha_fin, mag_min_usgs
                        )
                except Exception as e:
                    st.error(f"Error al descargar USGS: {e}")
                    df_raw = None
                    err = str(e) # Ensure err is set for the following checks

                if err:
                    st.error(f"Error al descargar USGS: {err}")
                elif df_raw is None or df_raw.empty:
                    st.warning("USGS no devolvió eventos para ese recuadro / período.")
                else:
                    df_raw = unificar_magnitudes(df_raw, params_conv)
                    
                    # Filtrar eventos después de la conversión a Mw
                    eventos_antes = len(df_raw)
                    df_raw = df_raw[df_raw["Mw"] >= mag_min_usgs].copy()
                    eventos_filtrados = eventos_antes - len(df_raw)
                    
                    st.session_state["catalogo"] = df_raw
                    st.session_state["duracion"] = duracion
                    
                    st.success(f"Catálogo cargado: {len(df_raw)} eventos con Mw ≥ {mag_min_usgs:.2f}")
                    if eventos_filtrados > 0:
                        st.info(f"ℹ️ Se filtraron {eventos_filtrados} eventos que después de la conversión a Mw quedaron por debajo de {mag_min_usgs:.2f}")
                    
                    # Warning si se alcanzó el límite de USGS
                    if len(df_raw) >= 19999:
                        st.warning("⚠️ Se alcanzó el límite de 20,000 eventos de USGS. Es posible que falten datos. Considerá aumentar la magnitud mínima o reducir el rango temporal/espacial.")
                    
                    # Mostrar rango de fechas real del catálogo descargado
                    min_date = df_raw["time"].min()
                    max_date = df_raw["time"].max()
                    st.info(f"Rango de fechas descargado: {min_date.date()} al {max_date.date()}")

    else:  # CSV
        archivo = st.file_uploader("Subí el catálogo CSV", type=["csv"])
        if archivo is not None:
            df_raw = pd.read_csv(archivo)
            # intentamos estandarizar nombres básicos
            if "time" in df_raw.columns:
                df_raw["time"] = pd.to_datetime(df_raw["time"])
            elif "fecha" in df_raw.columns:
                df_raw["time"] = pd.to_datetime(df_raw["fecha"])

            # si ya tiene Mw, no convertimos
            if "Mw" not in df_raw.columns and {"mag", "magType"} <= set(df_raw.columns):
                df_raw = unificar_magnitudes(df_raw, params_conv)
            
            # Filtrar eventos por magnitud mínima (después de conversión a Mw)
            if "Mw" in df_raw.columns:
                eventos_antes = len(df_raw)
                df_raw = df_raw[df_raw["Mw"] >= mag_min_usgs].copy()
                eventos_filtrados = eventos_antes - len(df_raw)
                
                if eventos_filtrados > 0:
                    st.info(f"ℹ️ Se filtraron {eventos_filtrados} eventos con Mw < {mag_min_usgs:.2f}")

            st.session_state["catalogo"] = df_raw
            st.session_state["duracion"] = (
                df_raw["time"].max() - df_raw["time"].min()
            ).days / 365.25
            st.success(f"CSV cargado: {len(df_raw)} eventos con Mw ≥ {mag_min_usgs:.2f}")

    st.markdown("---")

    if "catalogo" in st.session_state:
        df = st.session_state["catalogo"]
        c1, c2 = st.columns(2)
        c1.metric("Eventos totales", len(df))
        c2.metric("Con Mw válido", df["Mw"].notna().sum())

        st.subheader("Mapa de eventos (pydeck)")
        mostrar_mapa(df)
        st.caption("Si el mapa no aparece, revisá que existan columnas 'latitude' y 'longitude' en el catálogo.")

    else:
        st.info("Todavía no cargaste / descargaste ningún catálogo.")

# -------------------------------------------------------------------
# TAB 2 – Mc + DECLUSTERING
# -------------------------------------------------------------------
with tab2:
    st.subheader("Magnitud de Completitud (Mc) — MAXC")

    if "catalogo" not in st.session_state:
        st.info("Primero cargá un catálogo en la pestaña 'Selección y datos'.")
    else:
        df = st.session_state["catalogo"].copy()
        df = df.dropna(subset=["Mw"])

        try:
            Mc, counts, edges, Mw_min, Mw_max = calcular_mc_maxc(df)
        except Exception as e:
            st.error(f"No se pudo calcular Mc: {e}")
            st.stop()


        # Mostrar estadísticas del catálogo
        col_stats1, col_stats2, col_stats3 = st.columns(3)
        col_stats1.metric("📊 Eventos analizados", f"{len(df):,}")
        col_stats2.metric("📉 Magnitud mínima", f"{Mw_min:.2f}")
        col_stats3.metric("📈 Magnitud máxima", f"{Mw_max:.2f}")
        st.markdown("")  # Espacio


        # Histograma con matplotlib (más robusto que plotly aquí)
        centers = (edges[:-1] + edges[1:]) / 2.0
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(centers, counts, width=0.09)
        ax.axvline(Mc, color="red", linestyle="--", label=f"Mc = {Mc:.2f}")
        ax.set_xlabel("Mw")
        ax.set_ylabel("Frecuencia")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        st.success(f"Mc (MAXC) = **{Mc:.2f}**")

        # Catálogo que se usará para G-R: Mw ≥ Mc
        df_gr = df[df["Mw"] >= Mc].copy()
        st.metric("Eventos ≥ Mc", len(df_gr))

        # Declustering sobre ese subconjunto
        if usar_declustering:
            st.subheader("Declustering temporal (Gardner-Knopoff) sobre eventos ≥ Mc")
            barra = st.progress(0.0)
            with st.spinner("Aplicando declustering..."):

                def cb(p):
                    barra.progress(p)

                df_main = declustering_gardner_knopoff(df_gr, K=K_decl, max_ventana_dias=100, progress_callback=cb)

            barra.empty()
            c1, c2, c3 = st.columns(3)
            c1.metric("Mainshocks", len(df_main))
            c2.metric("Réplicas eliminadas", len(df_gr) - len(df_main))
            if len(df_gr) > 0:
                c3.metric("% mainshocks", f"{100 * len(df_main) / len(df_gr):.1f}%")
            else:
                c3.metric("% mainshocks", "0.0%")

        else:
            st.info("Declustering desactivado: se usarán todos los eventos ≥ Mc.")
            df_main = df_gr.copy()

        # guardamos catálogo final para G-R y Monte Carlo
        st.session_state["df_gr"] = df_main
        st.session_state["Mc"] = Mc

# -------------------------------------------------------------------
# TAB 3 – GUTENBERG-RICHTER + BOOTSTRAP
# -------------------------------------------------------------------
with tab3:
    st.subheader("Ajuste Gutenberg-Richter")

    if "df_gr" not in st.session_state:
        st.info("Primero calculá Mc y declustering en la pestaña anterior.")
    else:
        df_gr = st.session_state["df_gr"]
        Mc = st.session_state["Mc"]
        duracion = st.session_state.get("duracion", 1.0)

        try:
            a, b, R2, M, N_cum, M_fit, logN = gutenberg_richter(df_gr, Mc)
        except Exception as e:
            st.error(f"No se pudo ajustar G-R: {e}")
            st.stop()

        c1, c2, c3 = st.columns(3)
        c1.metric("a", f"{a:.3f}")
        c2.metric("b", f"{b:.3f}")
        c3.metric("R²", f"{R2:.4f}")

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=M, y=np.log10(N_cum),
                mode="markers",
                name="Observado",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=M_fit, y=a - b * M_fit,
                mode="lines",
                name=f"log N = {a:.2f} − {b:.2f}M",
            )
        )
        fig.update_layout(
            xaxis_title="Mw",
            yaxis_title="log₁₀ N",
            height=500,
            title=f"Gutenberg-Richter (Mc = {Mc:.2f})"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("Bootstrap de parámetros G-R")

        barra = st.progress(0.0)
        with st.spinner(f"Ejecutando {n_bootstrap} réplicas de bootstrap..."):

            def cb(p):
                barra.progress(p)

            a_boot, b_boot = bootstrap_gr(df_gr, Mc, n_bootstrap, progress_callback=cb)

        barra.empty()

        if len(a_boot) == 0:
            st.error("Bootstrap no produjo muestras válidas. Quizás el catálogo es muy pequeño.")
        else:
            a_ci = np.percentile(a_boot, [2.5, 97.5])
            b_ci = np.percentile(b_boot, [2.5, 97.5])

            c1, c2 = st.columns(2)
            c1.metric("IC 95% de a", f"[{a_ci[0]:.3f}, {a_ci[1]:.3f}]")
            c2.metric("IC 95% de b", f"[{b_ci[0]:.3f}, {b_ci[1]:.3f}]")

            st.session_state["a_boot"] = a_boot
            st.session_state["b_boot"] = b_boot

# -------------------------------------------------------------------
# TAB 4 – MONTE CARLO
# -------------------------------------------------------------------
with tab4:
    st.subheader("Simulaciones Monte Carlo")

    if "a_boot" not in st.session_state or "b_boot" not in st.session_state:
        st.info("Primero corré el bootstrap en la pestaña Gutenberg-Richter.")
    else:
        a_boot = st.session_state["a_boot"]
        b_boot = st.session_state["b_boot"]
        duracion = st.session_state.get("duracion", 1.0)

        if not umbrales_mc:
            st.warning("Seleccioná al menos un umbral de magnitud en la barra lateral.")
        else:
            st.write(f"Umbrales: {umbrales_mc} | Horizontes: {horizontes}")

            barra = st.progress(0.0)
            with st.spinner("Ejecutando simulaciones Monte Carlo..."):

                def cb(p):
                    barra.progress(p)

                resultados_mc = monte_carlo(
                    a_boot, b_boot,
                    umbrales_mc, horizontes,
                    n_mc, duracion,
                    progress_callback=cb,
                )

            barra.empty()

            filas_export = []

            for M in umbrales_mc:
                st.markdown(f"### M ≥ {M}")
                for h in horizontes:
                    res = resultados_mc[M][h]
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("E[N]", f"{res['mean']:.2f}")
                    c2.metric("P(N≥1)", f"{res['P_N_geq_1']:.1%}")
                    c3.metric("P(N≥2)", f"{res['P_N_geq_2']:.1%}")
                    c4.metric("Tr (años)", f"{res['Tr']:.1f}")

                    fig_h = go.Figure()
                    fig_h.add_trace(go.Histogram(x=res["N"], nbinsx=50))
                    fig_h.add_vline(
                        x=res["mean"],
                        line_dash="dash",
                        annotation_text=f"E[N]={res['mean']:.2f}",
                    )
                    fig_h.update_layout(
                        title=f"N eventos (M≥{M}, t={h} años)",
                        xaxis_title="N",
                        yaxis_title="Frecuencia",
                        height=350,
                    )
                    st.plotly_chart(fig_h, use_container_width=True)
                    st.markdown("---")

                    filas_export.append(
                        {
                            "M_umbral": M,
                            "Horizonte_años": h,
                            "E[N]": res["mean"],
                            "P(N≥1)": res["P_N_geq_1"],
                            "P(N≥2)": res["P_N_geq_2"],
                            "lambda": res["lambda"],
                            "Tr": res["Tr"],
                        }
                    )

            # Monte Carlo completado - No hay descarga de archivos

# -------------------------------------------------------------------
# FOOTER
# -------------------------------------------------------------------
st.markdown("---")

# Crear columnas para logo y texto
col_footer1, col_footer2, col_footer3 = st.columns([1, 2, 1])

with col_footer2:
    
    
    st.markdown(
        """
        <div style='text-align:center;color:gray;'>
            <strong>Modelos y Simulación - 2025</strong><br>
            Alumna: Yanina Castro | Docentes: Tissera Cristian, Vallejo Enrique<br>
            <strong>Universidad Nacional de San Luis</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )
