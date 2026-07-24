"""
Dashboard Streamlit - Visualisation du pipeline meteo en streaming.

ROLE : lire et afficher uniquement. Aucune prediction, aucun traitement d'image.
Conformement a la consigne, aucune prediction n'est affichee image par image :
seules les MESURES du pipeline sont montrees.

Sources lues :
  - ml_service/data/test  -> images en attente d'envoi (rangees en sous-dossiers)
  - dest/                 -> images deposees par le Producer (a plat)
  - output/*.csv          -> resultats ecrits par le Consumer
  - metrics/metrics.csv   -> metriques par batch du Consumer
"""
import streamlit as st
import pandas as pd
import glob
import os
import time
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================
BASE        = "C:/Users/Sirine/Documents/weather-streaming"
SOURCE_DIR  = f"{BASE}/ml_service/data/test"
DEST_DIR    = f"{BASE}/dest"
OUTPUT_DIR  = f"{BASE}/output"
METRICS_FILE= f"{BASE}/metrics/metrics.csv"
MODEL_FILE  = f"{BASE}/model/weather_model.onnx"

# Palette identique au rapport et au PowerPoint
TEAL        = "#14B8A6"
TEAL_FONCE  = "#0F766E"
VIOLET      = "#7C3AED"
ORANGE      = "#EA580C"
VERT        = "#16A34A"
SLATE       = "#475569"

st.set_page_config(page_title="Meteo Streaming", page_icon="🌦️", layout="wide")

# ============================================================
# FONCTIONS UTILITAIRES (lecture seule)
# ============================================================
def compter_images(dossier, recursif=False):
    """Compte les fichiers .jpg d'un dossier.

    recursif=False -> ne regarde QUE le premier niveau (dest/, images a plat)
    recursif=True  -> descend dans les sous-dossiers (data/test/, un dossier par classe)
    """
    if not os.path.isdir(dossier):
        return 0
    try:
        if recursif:
            return sum(1 for _, _, fichiers in os.walk(dossier)
                         for f in fichiers if f.lower().endswith(".jpg"))
        return sum(1 for f in os.listdir(dossier) if f.lower().endswith(".jpg"))
    except Exception:
        return 0

def derniere_activite(dossier):
    """Renvoie le nombre de secondes depuis la derniere ecriture dans un dossier."""
    if not os.path.isdir(dossier):
        return None
    try:
        temps = [os.path.getmtime(os.path.join(dossier, f)) for f in os.listdir(dossier)]
        if not temps:
            return None
        return time.time() - max(temps)
    except Exception:
        return None

# --- graphiques : noms d'axes + couleur ----------------------
# x_label / y_label existent depuis Streamlit 1.39, color depuis 1.27.
# Si la version installee est plus ancienne, on replie proprement.
def _graphe(fonction, donnees, x_label, y_label, couleur):
    try:
        fonction(donnees, x_label=x_label, y_label=y_label, color=couleur)
        return
    except TypeError:
        pass
    try:
        fonction(donnees, color=couleur)
    except TypeError:
        fonction(donnees)
    st.caption(f"Axe X : {x_label}  ·  Axe Y : {y_label}")

def graphe_ligne(donnees, x_label, y_label, couleur=TEAL):
    _graphe(st.line_chart, donnees, x_label, y_label, couleur)

def graphe_aire(donnees, x_label, y_label, couleur=TEAL):
    _graphe(st.area_chart, donnees, x_label, y_label, couleur)

def graphe_barres(donnees, x_label, y_label, couleur=TEAL):
    _graphe(st.bar_chart, donnees, x_label, y_label, couleur)

@st.cache_data(ttl=2)
def charger_predictions():
    fichiers = glob.glob(os.path.join(OUTPUT_DIR, "*.csv"))
    if not fichiers:
        return pd.DataFrame()
    dfs = [pd.read_csv(f) for f in fichiers]
    return pd.concat(dfs, ignore_index=True)

@st.cache_data(ttl=2)
def charger_metriques():
    if not os.path.exists(METRICS_FILE):
        return pd.DataFrame()
    return pd.read_csv(METRICS_FILE)

# ============================================================
# PANNEAU LATERAL (etat des services + reglages)
# ============================================================
with st.sidebar:
    st.header("⚙️ Services Spark")

    inactif_depuis = derniere_activite(OUTPUT_DIR)
    if inactif_depuis is not None and inactif_depuis < 20:
        st.success("🟢 Consumer — actif")
        st.caption(f"derniere ecriture il y a {inactif_depuis:.0f} s")
    else:
        st.info("⚪ Consumer — en attente")
        st.caption("aucune ecriture recente")
    st.caption("Spark UI : http://localhost:4040")

    st.divider()
    st.subheader("🔄 Rafraichissement")
    auto_refresh = st.checkbox("Rafraichissement automatique", value=False)
    delai = st.slider("Toutes les (secondes)", 2, 30, 5)
    if st.button("Rafraichir maintenant", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    with st.expander("📁 Chemins et modele"):
        st.caption(f"**SOURCE** : {SOURCE_DIR}")
        st.caption(f"**DEST** : {DEST_DIR}")
        st.caption(f"**OUTPUT** : {OUTPUT_DIR}")
        modele_ok = "✅" if os.path.exists(MODEL_FILE) else "❌"
        st.caption(f"**MODELE** : {modele_ok} weather_model.onnx")

# ============================================================
# TITRE
# ============================================================
st.title("🌦️ Reconnaissance meteo en streaming")
st.caption(f"Pipeline Spark + modele ONNX  ·  derniere lecture : "
           f"{datetime.now().strftime('%H:%M:%S')}")

df  = charger_predictions()
dfm = charger_metriques()

# ============================================================
# COMPTAGES (ou en sont les images ?)
# ============================================================
nb_source  = compter_images(SOURCE_DIR, recursif=True)   # rangees par categorie
nb_dest    = compter_images(DEST_DIR)                    # a plat
nb_traite  = len(df)
nb_attente = max(nb_source - nb_dest, 0)     # pas encore envoyees par le Producer
nb_transit = max(nb_dest - nb_traite, 0)     # deposees mais pas encore traitees

if df.empty:
    st.warning("Aucun resultat dans output/. Lance le Consumer puis le Producer.")
    if auto_refresh:
        time.sleep(delai)
        st.rerun()
    st.stop()

# --- mesures globales ---
temps_moyen = df["temps_total_s"].mean() if "temps_total_s" in df.columns else 0
total       = len(df)
corrects    = (df["vraie_meteo"] == df["meteo_predite"]).sum()
precision   = corrects / total * 100 if total > 0 else 0

if not dfm.empty:
    dfm = dfm.sort_values("batch_id")
    dfm["debit_img_s"] = dfm.apply(
        lambda r: r["nb_images"] / (r["duree_ms"] / 1000) if r["duree_ms"] > 0 else 0,
        axis=1)
    total_secondes = dfm["duree_ms"].sum() / 1000
    debit_global   = dfm["nb_images"].sum() / total_secondes if total_secondes > 0 else 0
    nb_batches     = len(dfm)
else:
    debit_global = 0
    nb_batches   = 0

# ============================================================
# PHRASE BILAN (le resume en une ligne)
# ============================================================
st.info(
    f"**Dernier run** : {nb_traite} images  ·  {nb_batches} batches  ·  "
    f"debit moyen **{debit_global:.1f} img/s**  ·  "
    f"latence moyenne **{temps_moyen:.2f} s**  ·  "
    f"precision **{precision:.1f} %**"
)

# ============================================================
# BANDEAU : OU EN SONT LES IMAGES ?
# ============================================================
st.subheader("🚚 Suivi du pipeline")

c1, c2, c3, c4 = st.columns(4)
c1.metric("En attente (source)", nb_attente)
c2.metric("En transit (dest)", nb_transit)
c3.metric("Traitees (output)", nb_traite)
c4.metric("Latence moyenne", f"{temps_moyen:.2f} s")

if nb_source > 0:
    st.progress(min(nb_traite / nb_source, 1.0))
    st.caption(f"{nb_traite} / {nb_source} images arrivees au bout du pipeline")

st.divider()

# ============================================================
# ONGLETS
# ============================================================
onglet_debit, onglet_temps, onglet_qualite, onglet_detail = st.tabs([
    "⚡ Debit & latence",
    "⏱️ Temps de traversee",
    "🎯 Qualite",
    "📋 Detail des batches",
])

# ------------------------------------------------------------
# ONGLET 1 : DEBIT & LATENCE  (le coeur du sujet)
# ------------------------------------------------------------
with onglet_debit:
    if dfm.empty:
        st.info("Aucune metrique. Relance le Consumer pour generer metrics/metrics.csv")
    else:
        d1, d2, d3 = st.columns(3)
        d1.metric("Debit moyen du Consumer", f"{debit_global:.1f} img/s")
        d2.metric("Debit maximum atteint", f"{dfm['debit_img_s'].max():.1f} img/s")
        d3.metric("Batch le plus long", f"{dfm['duree_ms'].max()/1000:.1f} s")

        st.markdown("**⚡ Debit du Consumer (images / seconde)**")
        st.caption("Vitesse reelle de traitement. Si le Producer envoie plus vite que ce "
                   "debit, la file s'allonge et la latence grimpe.")
        graphe_aire(dfm.set_index("batch_id")["debit_img_s"],
                    x_label="Numero de batch",
                    y_label="Debit (images / seconde)",
                    couleur=TEAL)

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**⏱️ Latence de traitement par batch**")
            st.caption("Plus le debit augmente, plus un batch est long a traiter.")
            graphe_ligne(dfm.set_index("batch_id")["duree_ms"],
                         x_label="Numero de batch",
                         y_label="Duree du batch (ms)",
                         couleur=ORANGE)
        with g2:
            st.markdown("**📦 Nombre d'images par batch**")
            st.caption("Quand les images arrivent plus vite, les batches grossissent.")
            graphe_barres(dfm.set_index("batch_id")["nb_images"],
                          x_label="Numero de batch",
                          y_label="Nombre d'images",
                          couleur=VIOLET)

# ------------------------------------------------------------
# ONGLET 2 : TEMPS DE TRAVERSEE
# ------------------------------------------------------------
with onglet_temps:
    st.caption("Temps entre l'arrivee de l'image dans dest/ et l'ecriture du resultat.")

    if "temps_total_s" in df.columns:
        t1, t2, t3 = st.columns(3)
        t1.metric("Minimum", f"{df['temps_total_s'].min():.3f} s")
        t2.metric("Moyenne", f"{df['temps_total_s'].mean():.3f} s")
        t3.metric("Maximum", f"{df['temps_total_s'].max():.3f} s")

        h1, h2 = st.columns(2)
        with h1:
            st.markdown("**📊 Distribution des temps de traversee**")
            st.caption("Combien d'images dans chaque tranche de temps.")
            tranches = pd.cut(df["temps_total_s"], bins=10).value_counts().sort_index()
            # Streamlit trie les etiquettes de texte par ordre alphabetique
            # ("10" avant "3") : on les numerote pour forcer l'ordre croissant.
            tranches.index = [f"{n:02d}. {i.left:.1f}-{i.right:.1f}s"
                              for n, i in enumerate(tranches.index, start=1)]
            graphe_barres(tranches,
                          x_label="Tranche de temps (s)",
                          y_label="Nombre d'images",
                          couleur=VIOLET)
        with h2:
            st.markdown("**🚀 Temps de bout en bout moyen par batch**")
            st.caption("Chaque image attend de plus en plus longtemps son tour.")
            if not dfm.empty:
                graphe_ligne(dfm.set_index("batch_id")["temps_moyen_s"],
                             x_label="Numero de batch",
                             y_label="Temps moyen par image (s)",
                             couleur=TEAL_FONCE)
            else:
                st.info("metrics.csv absent.")

# ------------------------------------------------------------
# ONGLET 3 : QUALITE
# ------------------------------------------------------------
with onglet_qualite:
    k1, k2, k3 = st.columns(3)
    k1.metric("Images traitees", total)
    k2.metric("Predictions correctes", int(corrects))
    k3.metric("Precision", f"{precision:.1f} %")

    st.markdown("**🎯 Precision par batch (%)**")
    st.caption("Elle reste stable quel que soit le debit : la charge degrade la latence, "
               "jamais la qualite.")
    if not dfm.empty:
        graphe_ligne(dfm.set_index("batch_id")["precision"],
                     x_label="Numero de batch",
                     y_label="Precision (%)",
                     couleur=VERT)
    else:
        st.info("metrics.csv absent.")

    st.caption("Conformement a la consigne, aucune prediction n'est affichee image par "
               "image : seuls les taux agreges sont montres.")

# ------------------------------------------------------------
# ONGLET 4 : DETAIL
# ------------------------------------------------------------
with onglet_detail:
    if dfm.empty:
        st.info("Aucune metrique a afficher.")
    else:
        st.caption("Les mesures brutes ecrites par le Consumer, batch par batch.")
        st.dataframe(dfm, use_container_width=True, hide_index=True)

# ============================================================
# RAFRAICHISSEMENT AUTOMATIQUE (relit les fichiers, ne calcule rien)
# ============================================================
if auto_refresh:
    time.sleep(delai)
    st.rerun()