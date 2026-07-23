"""
Dashboard Streamlit - Visualisation des predictions meteo en streaming.
Lit :
  - output/*.csv        -> les predictions (1 ligne = 1 image)
  - metrics/metrics.csv -> les metriques par batch (1 ligne = 1 batch)
"""
import streamlit as st
import pandas as pd
import glob
import os

# --- Config de la page ---
st.set_page_config(page_title="Meteo Streaming", page_icon="🌦️", layout="wide")
st.title("🌦️ Reconnaissance meteo en streaming")
st.caption("Resultats du pipeline Spark + modele ONNX")

BASE = "C:/Users/Sirine/Documents/weather-streaming"
OUTPUT_DIR = f"{BASE}/output"
METRICS_FILE = f"{BASE}/metrics/metrics.csv"

# ============================================================
# 1. CHARGEMENT DES DONNEES
# ============================================================
@st.cache_data
def charger_predictions():
    fichiers = glob.glob(os.path.join(OUTPUT_DIR, "*.csv"))
    if not fichiers:
        return pd.DataFrame()
    dfs = [pd.read_csv(f) for f in fichiers]
    return pd.concat(dfs, ignore_index=True)

@st.cache_data
def charger_metriques():
    if not os.path.exists(METRICS_FILE):
        return pd.DataFrame()
    return pd.read_csv(METRICS_FILE)

df = charger_predictions()
dfm = charger_metriques()

if df.empty:
    st.warning("Aucune donnee dans output/. Lance d'abord le Consumer + Producer.")
    st.stop()

# bouton pour rafraichir les donnees
if st.button("🔄 Rafraichir les donnees"):
    st.cache_data.clear()
    st.rerun()

# ============================================================
# 2. LES GRANDS CHIFFRES (KPI)
# ============================================================
total = len(df)
corrects = (df["vraie_meteo"] == df["meteo_predite"]).sum()
precision = corrects / total * 100 if total > 0 else 0
temps_moyen = df["temps_total_s"].mean() if "temps_total_s" in df.columns else 0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Images traitees", total)
col2.metric("Predictions correctes", corrects)
col3.metric("Precision", f"{precision:.1f} %")
col4.metric("Temps moyen (pipeline)", f"{temps_moyen:.2f} s")

st.divider()

# ============================================================
# 3. GRAPHIQUES PAR BATCH  (demande 1 du prof)
# ============================================================
st.subheader("📊 Consommation par batch")

if dfm.empty:
    st.info("Aucune metrique trouvee. Relance le Consumer pour generer metrics/metrics.csv")
else:
    dfm = dfm.sort_values("batch_id")

    # --- Latence par batch ---
    st.markdown("**⏱️ Latence de traitement par batch (ms)**")
    st.caption("Plus le debit augmente, plus la duree de traitement d'un batch grandit.")
    st.line_chart(dfm.set_index("batch_id")["duree_ms"])

    # --- Nombre d'images par batch ---
    st.markdown("**📦 Nombre d'images par batch**")
    st.caption("Quand les images arrivent plus vite, elles s'accumulent : les batches grossissent.")
    st.bar_chart(dfm.set_index("batch_id")["nb_images"])

    # --- Deux colonnes : precision + temps bout en bout ---
    g1, g2 = st.columns(2)

    with g1:
        st.markdown("**🎯 Precision par batch (%)**")
        st.caption("Elle reste stable quel que soit le debit.")
        st.line_chart(dfm.set_index("batch_id")["precision"])

    with g2:
        st.markdown("**🚀 Temps de bout en bout moyen (s)**")
        st.caption("Temps de traversee complet du pipeline par image.")
        st.line_chart(dfm.set_index("batch_id")["temps_moyen_s"])

    # --- Tableau recapitulatif ---
    with st.expander("📋 Voir le detail des batches"):
        st.dataframe(dfm, use_container_width=True)

st.divider()

# ============================================================
# 4. TEMPS DE BOUT EN BOUT  (demande 2 du prof)
# ============================================================
st.subheader("⏱️ Temps de traversee du pipeline")
st.caption("Temps entre l'arrivee de l'image dans dest/ et l'ecriture du resultat.")

if "temps_total_s" in df.columns:
    t1, t2, t3 = st.columns(3)
    t1.metric("Minimum", f"{df['temps_total_s'].min():.3f} s")
    t2.metric("Moyenne", f"{df['temps_total_s'].mean():.3f} s")
    t3.metric("Maximum", f"{df['temps_total_s'].max():.3f} s")

    st.markdown("**Distribution des temps de traversee**")
    # on regroupe les temps par tranches pour voir la repartition
    tranches = pd.cut(df["temps_total_s"], bins=10).value_counts().sort_index()
    tranches.index = [f"{i.left:.2f}-{i.right:.2f}s" for i in tranches.index]
    st.bar_chart(tranches)
else:
    st.info("La colonne temps_total_s n'existe pas encore. Relance le Consumer.")

st.divider()

# ============================================================
# 5. REPARTITION DES METEOS PREDITES
# ============================================================
st.subheader("🌤️ Repartition des meteos predites")
repartition = df["meteo_predite"].value_counts()
st.bar_chart(repartition)

st.divider()

# ============================================================
# 6. EXPLORER LES IMAGES
# ============================================================
st.subheader("🖼️ Explorer les predictions")

categories = ["Toutes"] + sorted(df["vraie_meteo"].unique().tolist())
choix = st.selectbox("Filtrer par vraie meteo :", categories)
df_filtre = df if choix == "Toutes" else df[df["vraie_meteo"] == choix]

nb_photos = st.slider("Nombre de photos a afficher :", 4, 40, 12, step=4)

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
                temps = ligne.get("temps_total_s", None)
                suffixe = f"  ·  {temps:.2f}s" if temps is not None else ""
                if vraie == predite:
                    st.success(f"✅ {predite}{suffixe}")
                else:
                    st.error(f"❌ predit: {predite} (vrai: {vraie}){suffixe}")