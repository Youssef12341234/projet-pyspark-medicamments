# ===== PHARMAPRIX MAROC : TABLEAU DE BORD D'AIDE A LA DECISION =====
# Backend : tables produites par Spark (notebook Databricks), lues via un SQL Warehouse.

import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from databricks import sql
from databricks.sdk.core import Config

st.set_page_config(page_title="PharmaPrix Maroc", page_icon="💊", layout="wide")

BLEU, VERT, ORANGE = "#1F6FEB", "#2EA66F", "#E8833A"
COULEURS = {"Princeps": BLEU, "Générique": VERT}

# --- Style (CSS) : bandeau, cartes d'indicateurs, onglets ---
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1350px;}
#MainMenu, footer {visibility: hidden;}
.hero {background: linear-gradient(120deg, #0B3C5D 0%, #1F6FEB 100%);
       padding: 1.5rem 2rem; border-radius: 14px; color: #fff; margin-bottom: 1.1rem;}
.hero h1 {margin: 0; font-size: 1.9rem; color: #fff; padding: 0;}
.hero p {margin: .35rem 0 0; opacity: .92; font-size: .95rem;}
.kpi {border: 1px solid rgba(128,128,128,.28); border-left: 5px solid #1F6FEB; border-radius: 10px;
      padding: .85rem 1.1rem; background: rgba(128,128,128,.07); height: 100%;}
.kpi .l {font-size: .74rem; opacity: .7; text-transform: uppercase; letter-spacing: .05em;}
.kpi .v {font-size: 1.65rem; font-weight: 700; line-height: 1.25;}
.kpi .s {font-size: .78rem; opacity: .7;}
.step {border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: .8rem .9rem;
       background: rgba(31,111,235,.07); text-align: center; height: 100%;}
.step .n {font-size: .75rem; opacity: .7;}
.step .t {font-weight: 700; font-size: 1.05rem;}
.step .d {font-size: .78rem; opacity: .75;}
button[data-baseweb="tab"] {font-size: 1rem; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, valeur, sous="", couleur=BLEU):
    """Carte d'indicateur."""
    col.markdown(f"<div class='kpi' style='border-left-color:{couleur}'>"
                 f"<div class='l'>{label}</div><div class='v'>{valeur}</div>"
                 f"<div class='s'>{sous}</div></div>", unsafe_allow_html=True)


# --- Connexion au SQL Warehouse (identité de l'app, aucun mot de passe dans le code) ---
cfg = Config()
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID")


@st.cache_data(ttl=600, show_spinner="Interrogation des tables Spark...")
def lire(requete: str) -> pd.DataFrame:
    with sql.connect(server_hostname=cfg.host,
                     http_path=f"/sql/1.0/warehouses/{WAREHOUSE_ID}",
                     credentials_provider=lambda: cfg.authenticate) as conn:
        with conn.cursor() as cur:
            cur.execute(requete)
            return cur.fetchall_arrow().to_pandas()


try:
    pred = lire("SELECT * FROM workspace.default.predictions_medicaments")
    met = lire("SELECT * FROM workspace.default.resultats_metriques")
except Exception as e:
    st.error("Impossible de lire les tables Spark. Vérifiez les permissions (GRANT SELECT) "
             "et la ressource SQL Warehouse de l'application.")
    st.exception(e)
    st.stop()

for c in ["ppv", "ppv_predit", "ecart_pct", "is_princeps", "type_predit"]:
    pred[c] = pd.to_numeric(pred[c])
met["valeur"] = pd.to_numeric(met["valeur"])
pred["type"] = pred["is_princeps"].map({1: "Princeps", 0: "Générique"})
pred["type_predit_lib"] = pred["type_predit"].map({1: "Princeps", 0: "Générique"})


def metrique(modele, nom):
    s = met[(met["modele"] == modele) & (met["metrique"] == nom)]["valeur"]
    return float(s.iloc[0]) if len(s) else float("nan")


# --- Barre latérale : filtres globaux (agissent sur tous les onglets) ---
with st.sidebar:
    st.markdown("## 🎛️ Filtres")
    types = st.multiselect("Type de médicament", ["Princeps", "Générique"],
                           default=["Princeps", "Générique"])
    top_formes = pred["forme"].value_counts().head(25).index.tolist()
    formes = st.multiselect("Forme galénique", top_formes, placeholder="Toutes les formes")
    pmax = float(pred["ppv"].max())
    prix = st.slider("Prix public de vente (DH)", 0.0, pmax, (0.0, pmax))
    jeu = st.radio("Données", ["Toutes", "Jeu de test uniquement"])
    if st.button("🔄 Actualiser les données"):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.caption("Source : Référentiel des médicaments (CNOPS), data.gov.ma. "
               "Traitements : Spark sur Databricks.")

f = pred[pred["type"].isin(types) & pred["ppv"].between(prix[0], prix[1])]
if formes:
    f = f[f["forme"].isin(formes)]
if jeu.startswith("Jeu"):
    f = f[f["jeu"] == "test"]
if f.empty:
    st.warning("Aucun médicament ne correspond aux filtres choisis.")
    st.stop()

# --- En-tête et indicateurs ---
st.markdown("<div class='hero'><h1>💊 PharmaPrix Maroc</h1>"
            "<p>Analyse et prédiction des prix des médicaments : aide à la décision sur le remboursement "
            "et les médicaments génériques.</p></div>", unsafe_allow_html=True)

k1, k2, k3, k4, k5 = st.columns(5)
kpi(k1, "Médicaments", f"{len(f):,}".replace(",", " "), "après filtres")
kpi(k2, "PPV médian", f"{f['ppv'].median():.1f} DH", "prix public de vente", VERT)
kpi(k3, "Part de princeps", f"{100 * f['is_princeps'].mean():.0f} %", "le reste : génériques", ORANGE)
kpi(k4, "R² prix", f"{metrique('Régression linéaire v2', 'r2'):.2f}", "régression linéaire (MLlib)")
kpi(k5, "Précision type", f"{metrique('Régression logistique', 'accuracy'):.0%}",
    "princeps / générique (MLlib)", VERT)
st.write("")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Vue d'ensemble", "🚨 Prix atypiques",
                                        "🔎 Explorateur", "🧠 Modèles", "⚙️ Pipeline"])

# --- Onglet 1 : vue d'ensemble ---
with tab1:
    g1, g2 = st.columns([2, 1])
    fig = px.histogram(f, x="ppv", color="type", nbins=60, log_x=True, barmode="overlay",
                       opacity=0.7, color_discrete_map=COULEURS,
                       labels={"ppv": "Prix public de vente (DH, échelle log)"},
                       title="Répartition des prix")
    g1.plotly_chart(fig)
    fig = px.pie(f, names="type", hole=0.55, color="type", color_discrete_map=COULEURS,
                 title="Princeps / génériques")
    g2.plotly_chart(fig)

    top10 = f["forme"].value_counts().head(10).index
    fig = px.box(f[f["forme"].isin(top10)], x="forme", y="ppv", color="type", log_y=True,
                 color_discrete_map=COULEURS,
                 labels={"forme": "Forme galénique", "ppv": "PPV (DH, échelle log)"},
                 title="Prix par forme galénique (10 formes les plus fréquentes)")
    st.plotly_chart(fig)

# --- Onglet 2 : prix atypiques ---
with tab2:
    st.write("Écart entre le prix réel et le prix prédit par le modèle. Un écart **positif** signifie "
             "un prix plus élevé que prévu : un candidat à une revue de prix.")
    seuil = st.slider("Écart minimal (%)", 0, 500, 100, step=10)
    atyp = f[f["ecart_pct"] >= seuil].sort_values("ecart_pct", ascending=False)
    st.write(f"**{len(atyp)} médicaments** dépassent un écart de {seuil} %.")

    ech = f.sample(min(len(f), 3000), random_state=1)
    fig = px.scatter(ech, x="ppv_predit", y="ppv", color="type", log_x=True, log_y=True,
                     color_discrete_map=COULEURS, opacity=0.6,
                     hover_data=["nom", "dci", "presentation", "ecart_pct"],
                     labels={"ppv_predit": "Prix prédit (DH)", "ppv": "Prix réel (DH)"},
                     title="Prix réel contre prix prédit (au-dessus de la ligne : plus cher que prévu)")
    lo, hi = float(min(ech["ppv"].min(), ech["ppv_predit"].min())), float(max(ech["ppv"].max(), ech["ppv_predit"].max()))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Prix prédit = prix réel",
                             line=dict(color=ORANGE, dash="dash")))
    st.plotly_chart(fig)

    st.dataframe(atyp[["nom", "dci", "presentation", "type", "ppv", "ppv_predit", "ecart_pct"]].head(300),
                 hide_index=True,
                 column_config={"nom": "Médicament", "dci": "Molécule", "presentation": "Présentation",
                                "type": "Type",
                                "ppv": st.column_config.NumberColumn("Prix réel (DH)", format="%.1f"),
                                "ppv_predit": st.column_config.NumberColumn("Prix prédit (DH)", format="%.1f"),
                                "ecart_pct": st.column_config.NumberColumn("Écart (%)", format="%.0f")})
    st.download_button("⬇️ Exporter la liste (CSV)", atyp.to_csv(index=False).encode("utf-8"),
                       "prix_atypiques.csv", "text/csv")

# --- Onglet 3 : explorateur d'un médicament ---
with tab3:
    mot = st.text_input("Nom commercial ou molécule", placeholder="ex : AMOXICILLINE, XELODA").strip().upper()
    if not mot:
        st.info("Saisissez un nom ou une molécule pour comparer les prix.")
    else:
        res = pred[pred["nom"].str.contains(mot, na=False, regex=False)
                   | pred["dci"].str.contains(mot, na=False, regex=False)]
        if res.empty:
            st.warning("Aucun résultat.")
        else:
            res = res.assign(libelle=res["nom"] + " | " + res["presentation"])
            choix = st.selectbox(f"{len(res)} résultat(s)", res["libelle"].tolist())
            m = res[res["libelle"] == choix].iloc[0]

            a, b, c, d = st.columns(4)
            kpi(a, "Prix réel", f"{m['ppv']:.1f} DH")
            kpi(b, "Prix prédit", f"{m['ppv_predit']:.1f} DH", "modèle Spark MLlib", VERT)
            kpi(c, "Écart", f"{m['ecart_pct']:+.0f} %", "réel contre prédit",
                ORANGE if m["ecart_pct"] > 0 else VERT)
            kpi(d, "Type", m["type"], f"prédit : {m['type_predit_lib']}")
            st.write("")

            meme = pred[pred["dci"] == m["dci"]].sort_values("ppv")
            gen = meme[meme["is_princeps"] == 0]
            if m["is_princeps"] == 1 and len(gen):
                eco = 100 * (1 - gen["ppv"].min() / m["ppv"])
                if eco > 0:
                    st.success(f"💡 Le générique le moins cher de {m['dci']} coûte {gen['ppv'].min():.1f} DH, "
                               f"soit {eco:.0f} % de moins (dosage et forme à vérifier).")
            aff = meme.head(25).assign(lib=lambda x: x["nom"] + " | " + x["presentation"])
            fig = px.bar(aff, x="ppv", y="lib", color="type", orientation="h",
                         color_discrete_map=COULEURS,
                         labels={"ppv": "PPV (DH)", "lib": ""},
                         title=f"Présentations de {m['dci']} (25 moins chères)")
            fig.update_layout(yaxis={"categoryorder": "total descending"}, height=max(320, 26 * len(aff)))
            st.plotly_chart(fig)

# --- Onglet 4 : performance des modèles ---
with tab4:
    st.markdown("#### Régression : prix public de vente")
    reg = met[(met["tache"] == "Régression du prix") & (met["metrique"] == "r2")]
    c1, c2 = st.columns([1, 2])
    kpi(c1, "Meilleur modèle", "Régression linéaire", f"R² = {metrique('Régression linéaire v2', 'r2'):.3f} | "
        f"erreur moyenne {metrique('Régression linéaire v2', 'erreur_moy_%'):.0f} %")
    fig = px.bar(reg, x="modele", y="valeur", text_auto=".3f", color_discrete_sequence=[BLEU],
                 labels={"modele": "", "valeur": "R² (test)"}, title="R² par modèle")
    c2.plotly_chart(fig)

    st.markdown("#### Classification : princeps ou générique")
    clf = met[met["tache"].str.startswith("Classification")]
    fig = px.bar(clf, x="metrique", y="valeur", color="modele", barmode="group", text_auto=".2f",
                 labels={"metrique": "", "valeur": "Score (test)", "modele": "Modèle"},
                 title="Accuracy, F1 et AUC")
    st.plotly_chart(fig)
    st.info("Limites : données d'environ 2014, sans date ni marque ; erreur moyenne du modèle de prix "
            "d'environ 60 %. L'écart de prix est un signal d'alerte, pas un verdict.")

# --- Onglet 5 : pipeline ---
with tab5:
    st.write("Chaîne de traitement complète, exécutée sur Databricks :")
    etapes = [("1", "Collecte", "data.gov.ma (CNOPS)"), ("2", "Streaming", "Structured Streaming, 6 lots"),
              ("3", "Spark SQL", "nettoyage, agrégations"), ("4", "MLlib", "régression + classification"),
              ("5", "Tables Delta", "prédictions, métriques"), ("6", "Application", "Databricks Apps")]
    for col, (n, t, d) in zip(st.columns(len(etapes)), etapes):
        col.markdown(f"<div class='step'><div class='n'>Étape {n}</div><div class='t'>{t}</div>"
                     f"<div class='d'>{d}</div></div>", unsafe_allow_html=True)
    st.write("")
    st.markdown("**Jeu de données :** [Référentiel des médicaments (CNOPS)]"
                "(https://data.gov.ma/data/dataset/referentiel-des-medicaments)")