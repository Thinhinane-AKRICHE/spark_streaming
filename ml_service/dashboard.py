"""
Dashboard Streamlit - Visualisation des predictions meteo en streaming.
Lit les CSV du dossier output/ et affiche les resultats + les photos.
"""
import streamlit as st
import pandas as pd
import glob
import os

# --- Config de la page ---
st.set_page_config(page_title="Meteo Streaming", page_icon="🌦️", layout="wide")
st.title("🌦️ Reconnaissance meteo en streaming")
st.caption("Resultats du pipeline Spark + modele ONNX")

OUTPUT_DIR = "C:/Users/Sirine/Documents/weather-streaming/output"

# --- 1. Charger tous les CSV du dossier output/ ---
@st.cache_data
def charger_donnees():
    fichiers = glob.glob(os.path.join(OUTPUT_DIR, "*.csv"))
    if not fichiers:
        return pd.DataFrame()
    dfs = [pd.read_csv(f) for f in fichiers]
    return pd.concat(dfs, ignore_index=True)

df = charger_donnees()

if df.empty:
    st.warning("Aucune donnee trouvee dans output/. Lance d'abord le Consumer + Producer.")
    st.stop()

# --- 2. Les grands chiffres (KPI) ---
total = len(df)
corrects = (df["vraie_meteo"] == df["meteo_predite"]).sum()
precision = corrects / total * 100 if total > 0 else 0

col1, col2, col3 = st.columns(3)
col1.metric("Images traitees", total)
col2.metric("Predictions correctes", corrects)
col3.metric("Precision", f"{precision:.1f} %")

st.divider()

# --- 3. Repartition des meteos predites (graphique) ---
st.subheader("📊 Repartition des meteos predites")
repartition = df["meteo_predite"].value_counts()
st.bar_chart(repartition)

st.divider()

# --- 4. Explorer les images une par une ---
st.subheader("🖼️ Explorer les predictions")

# filtre par categorie
categories = ["Toutes"] + sorted(df["vraie_meteo"].unique().tolist())
choix = st.selectbox("Filtrer par vraie meteo :", categories)

df_filtre = df if choix == "Toutes" else df[df["vraie_meteo"] == choix]

# on montre 12 images
nb_photos = st.slider("Nombre de photos à afficher :", 4, 40, 12, step=4)
for i in range(0, min(nb_photos, len(df_filtre)), 4):
    cols = st.columns(4)
    for j, col in enumerate(cols):
        if i + j < len(df_filtre):
            ligne = df_filtre.iloc[i + j]
            with col:
                chemin = ligne["chemin_image"]
                if os.path.exists(chemin):
                    st.image(chemin, use_container_width=True)
                vraie = ligne["vraie_meteo"]
                predite = ligne["meteo_predite"]
                if vraie == predite:
                    st.success(f"✅ {predite}")
                else:
                    st.error(f"❌ predit: {predite} (vrai: {vraie})")