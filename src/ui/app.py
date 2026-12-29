"""Streamlit client for the EcoSort API: classification, usage and data drift."""

import os
from html import escape
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

CLASS_LABELS = {
    "cardboard": "Carton",
    "glass": "Verre",
    "metal": "Métal",
    "paper": "Papier",
    "plastic": "Plastique",
    "trash": "Autres déchets",
}
METRIC_LABELS = {
    "mean_r": "Rouge moyen",
    "mean_g": "Vert moyen",
    "mean_b": "Bleu moyen",
    "mean_brightness": "Luminosité moyenne",
    "confidence": "Confiance du modèle",
    "predicted_class": "Répartition des classes",
}
TEST_LABELS = {"ks": "Kolmogorov-Smirnov", "chi2": "Chi-2"}
REASONS = {
    "insufficient_data": "Pas encore assez de prédictions pour lancer les tests",
    "reference_samples_missing": "Le fichier de référence ne contient pas d'échantillons",
}
GREEN, BLUE, ORANGE = "#0b6b57", "#257de0", "#f47230"

# French sorting rules: glass, packaging and paper, then everything else.
BINS = {"glass": "vert", "trash": "gris"}
DEFAULT_BIN = "jaune"
# Three colors melted into the page background. They follow the bin of the last prediction.
GRADIENTS = {
    None: ("#a8e6d3", "#b5d8f7", "#fbe7a6"),
    "vert": ("#7fdcb4", "#b9f0c8", "#a5e3e0"),
    "jaune": ("#ffd95e", "#ffe9a8", "#ffc9a3"),
    "gris": ("#b9c4cf", "#d8dee6", "#c9c6dc"),
}
# "3c" and "3e" escapes stand for angle brackets: Streamlit drops a style that contains tags.
STYLE = """
<style>
@property --melt-1 { syntax: "\\3c color\\3e"; inherits: true; initial-value: #a8e6d3; }
@property --melt-2 { syntax: "\\3c color\\3e"; inherits: true; initial-value: #b5d8f7; }
@property --melt-3 { syntax: "\\3c color\\3e"; inherits: true; initial-value: #fbe7a6; }
.stApp {
    --melt-1: %s; --melt-2: %s; --melt-3: %s;
    background:
        radial-gradient(60rem 48rem at 8%% 0%%, var(--melt-1), transparent 70%%),
        radial-gradient(56rem 46rem at 100%% 12%%, var(--melt-2), transparent 70%%),
        radial-gradient(64rem 44rem at 62%% 108%%, var(--melt-3), transparent 72%%),
        #f3faf7;
    transition: --melt-1 1.2s ease, --melt-2 1.2s ease, --melt-3 1.2s ease;
}
.stAppHeader { background: transparent; }
.stMainBlockContainer { max-width: 68rem; padding-top: 3.5rem; }
.stSidebar {
    background:
        radial-gradient(22rem 20rem at 0%% 0%%, #1c9c7c, transparent 75%%),
        radial-gradient(24rem 26rem at 110%% 100%%, #1f5f8b, transparent 75%%),
        #0b4f43;
}
.stSidebar h2 { font-size: 2.1rem; font-weight: 800; letter-spacing: -0.035em; line-height: 1.05; }
.status { display: grid; gap: 1rem; margin-top: 0.75rem; }
.status div { display: grid; grid-template-columns: 0.7rem 1fr; column-gap: 0.75rem; }
.status i { width: 0.7rem; height: 0.7rem; border-radius: 50%%; margin-top: 0.45rem; }
.status b { font-weight: 600; }
.status span { grid-column: 2; font-size: 0.9rem; opacity: 0.85; overflow-wrap: anywhere; }
.status .ok i { background: #7ff0c4; box-shadow: 0 0 0 0.3rem rgba(127, 240, 196, 0.22); }
.status .wait i { background: transparent; border: 2px solid #f1fbf7; }
.status .bad i { background: #ffb39c; box-shadow: 0 0 0 0.3rem rgba(255, 179, 156, 0.25); }
.stApp h1 {
    font-size: clamp(2.8rem, 7vw, 4.6rem); font-weight: 800;
    letter-spacing: -0.045em; line-height: 0.95; padding-bottom: 0.4rem;
}
.st-key-lead p { font-size: 1.2rem; max-width: 44rem; }
.st-key-panel {
    background: rgba(255, 255, 255, 0.72); backdrop-filter: blur(24px);
    border-radius: 1.75rem; padding: clamp(1.1rem, 3vw, 2.2rem);
}
.st-key-answer h2 {
    font-size: clamp(2.4rem, 5vw, 3.6rem); font-weight: 800;
    letter-spacing: -0.04em; line-height: 1; padding: 0;
}
.st-key-answer p { font-size: 1.1rem; }
@media (prefers-reduced-motion: reduce) { .stApp { transition: none; } }
</style>
"""


def call_api(method: str, path: str, api_key: str, **kwargs) -> dict[str, Any] | None:
    """Call the API and display any error. Return None on failure."""
    try:
        response = requests.request(
            method, f"{API_URL}{path}", headers={"X-API-Key": api_key}, timeout=30, **kwargs
        )
        if response.ok:
            return response.json()
    except (requests.RequestException, UnicodeError):
        st.error("L'API ne répond pas. Vérifier qu'elle est démarrée, puis réessayer.")
        return None
    messages = {
        400: "Cette image est illisible. Essayer avec un autre fichier JPG ou PNG.",
        401: "Clé API refusée. Vérifier la clé saisie dans la barre latérale.",
        413: "Image trop lourde : 10 Mo au maximum.",
        503: "Le modèle ou les statistiques de référence ne sont pas disponibles.",
    }
    st.error(messages.get(response.status_code, f"Erreur {response.status_code} de l'API."))
    return None


def apply_style() -> None:
    _, prediction = st.session_state.get("prediction", (None, None))
    name = prediction["predicted_class"] if prediction else None
    st.html(STYLE % GRADIENTS[BINS.get(name, DEFAULT_BIN) if name else None])


def read_health() -> tuple[str, str, str]:
    """Return the state (ok or bad), title and detail of the API."""
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
    except (requests.RequestException, ValueError):
        return "bad", "API injoignable", "Vérifier que le service est démarré."
    if not health.get("model_loaded"):
        return "bad", "Modèle non chargé", "L'API répond, mais ne peut pas classer de photo."
    return "ok", "API en ligne", f"Modèle actif : {os.path.basename(health['model_path'])}"


def read_key(api_key: str) -> tuple[str, str, str]:
    """Return the state (ok, bad or wait), title and detail of the key."""
    if not api_key:
        return "wait", "Clé attendue", "Demandez-la à l'équipe EcoSort si vous n'en avez pas."
    # Checked once per key, not on every click.
    if st.session_state.get("valid_key") != api_key:
        try:
            response = requests.get(
                f"{API_URL}/usage", headers={"X-API-Key": api_key}, timeout=10
            )
        except (requests.RequestException, UnicodeError):
            return "bad", "Clé non vérifiée", "L'API n'a pas répondu."
        if response.status_code == 401:
            return "bad", "Clé refusée", "Vérifiez qu'elle est complète et sans espace."
        if not response.ok:
            return "bad", "Clé non vérifiée", f"Erreur {response.status_code} de l'API."
        st.session_state["valid_key"] = api_key
    return "ok", "Clé acceptée", "Vos requêtes sont comptées à votre nom."


def access_panel() -> tuple[str, bool]:
    """Draw the sidebar. Return the API key and whether it can be used."""
    with st.sidebar:
        st.header("Votre accès")
        st.write("Entrez votre clé pour trier vos déchets et suivre le modèle.")
        api_key = st.text_input(
            "Clé API (X-API-Key)", type="password", placeholder="Collez votre clé, puis Entrée"
        ).strip()
        key_status = read_key(api_key)
        rows = "".join(
            f'<div class="{state}"><i></i><b>{escape(title)}</b><span>{escape(detail)}</span></div>'
            for state, title, detail in (key_status, read_health())
        )
        st.html(f'<div class="status">{rows}</div>')
    return api_key, key_status[0] == "ok"


def probability_chart(probabilities: dict[str, float]) -> alt.LayerChart:
    data = pd.DataFrame(
        {
            "classe": [CLASS_LABELS.get(name, name) for name in probabilities],
            "probabilité": list(probabilities.values()),
            "étiquette": [french(value * 100, 1, " %") for value in probabilities.values()],
        }
    )
    base = alt.Chart(data).encode(
        y=alt.Y("classe:N", sort="-x", title=None),
        x=alt.X(
            "probabilité:Q",
            # Room on the right for the label of a bar close to 100%.
            scale=alt.Scale(domain=[0, 1.12]),
            axis=None,
        ),
        tooltip=["classe", alt.Tooltip("étiquette:N", title="probabilité")],
    )
    bars = base.mark_bar(color=GREEN, size=18, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=5, color="#4d6663").encode(text="étiquette:N")
    return (bars + labels).properties(height=230, background="transparent")


def class_chart(report: dict[str, Any]) -> alt.Chart:
    data = pd.DataFrame(
        [
            {"classe": CLASS_LABELS.get(name, name), "source": source, "part": share}
            for source, key in (("Référence", "reference"), ("Production", "production"))
            for name, share in report[key].items()
        ]
    )
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("classe:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("source:N", sort=["Référence", "Production"]),
            y=alt.Y("part:Q", title="Part des prédictions", axis=alt.Axis(format="%", tickCount=5)),
            color=alt.Color(
                "source:N",
                title=None,
                scale=alt.Scale(domain=["Référence", "Production"], range=[BLUE, ORANGE]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["classe", "source", alt.Tooltip("part:Q", format=".1%")],
        )
        .properties(height=280, background="transparent")
    )


def french(value: float | None, digits: int, unit: str = "") -> str:
    return "-" if value is None else f"{value:.{digits}f}{unit}".replace(".", ",")


def format_p_value(value: float | None) -> str:
    return "< 0,0001" if value is not None and value < 0.0001 else french(value, 4)


def verdict(p_value: float | None, report: dict[str, Any]) -> str:
    """Same thresholds as the API: a global alert needs a metric below global_alpha."""
    if p_value is None:
        return "Non testé"
    if p_value < report["global_alpha"]:
        return "Drift"
    return "À surveiller" if p_value < report["alpha"] else "Stable"


def drift_table(report: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name, metric in {**report["features"], **report["outputs"]}.items():
        reference, production = metric.get("reference_mean"), metric.get("production_mean")
        rows.append(
            {
                "Mesure": METRIC_LABELS.get(name, name),
                "Test": TEST_LABELS.get(metric["test"], metric["test"]),
                "Référence": french(reference, 3),
                "Production": french(production, 3),
                "p-value": format_p_value(metric["p_value"]),
                "Résultat": verdict(metric["p_value"], report),
            }
        )
    return pd.DataFrame(rows)


def classification_tab(api_key: str) -> None:
    upload = st.file_uploader(
        "Votre photo (JPG ou PNG)", type=["jpg", "jpeg", "png"], max_upload_size=10
    )
    if upload is None:
        st.session_state.pop("prediction", None)
        return

    # Classified as soon as it is uploaded, once: Streamlit runs this again on every click.
    if st.session_state.get("prediction", (None, None))[0] != upload.file_id:
        files = {"file": (upload.name, upload.getvalue(), upload.type)}
        with st.spinner("Analyse de la photo"):
            result = call_api("POST", "/predict", api_key, files=files)
        if result is None:
            st.session_state.pop("prediction", None)
            st.button("Réessayer")
            return
        st.session_state["prediction"] = (upload.file_id, result)
    result = st.session_state["prediction"][1]

    image_column, result_column = st.columns([2, 3], gap="large")
    with image_column:
        st.image(upload, width="stretch")
    with result_column:
        name = result["predicted_class"]
        with st.container(key="answer"):
            st.header(CLASS_LABELS.get(name, name))
            st.write(f"À jeter dans le bac {BINS.get(name, DEFAULT_BIN)}.")
        confidence, latency = st.columns(2)
        confidence.metric("Confiance", french(result["confidence"] * 100, 1, " %"))
        latency.metric("Temps de calcul", french(result["latency_ms"], 1, " ms"))
        st.altair_chart(probability_chart(result["probabilities"]), width="stretch")
        st.caption(
            f"Modèle {result['model_version']}, utilisateur {result['user']}. "
            "La couleur des bacs peut changer selon la commune."
        )


def show_drift(api_key: str) -> None:
    title, choice = st.columns([3, 2], vertical_alignment="bottom")
    title.subheader("Data drift")
    limit = choice.selectbox(
        "Analyser les dernières prédictions", [50, 100, 200, 500, 1000], index=2
    )
    report = call_api("GET", "/drift", api_key, params={"limit": limit})
    if report is None:
        return
    if "outputs" not in report:
        st.info("Cette version de l'API ne fournit pas encore l'analyse de drift.")
        return

    if report["drift_detected"] is None:
        reason = REASONS.get(report["reason"], report["reason"])
        st.info(f"{reason} ({report['n_records']} sur {report['min_records']} au minimum).")
    elif report["drift_detected"]:
        st.error("Drift détecté : les photos reçues ne ressemblent plus à la référence. "
            "Regarder les mesures marquées « Drift » ci-dessous.")
    else:
        st.success("Pas de drift : les photos reçues ressemblent à la référence.")

    st.dataframe(drift_table(report), hide_index=True, width="stretch")
    st.caption(
        f"{report['n_records']} prédictions comparées à {report['n_reference']} photos de "
        f"référence. À surveiller : p-value sous {french(report['alpha'], 2)}. Drift, avec "
        f"alerte : p-value sous {french(report['global_alpha'], 4)}, un seuil plus strict "
        "car six tests sont lancés à la fois."
    )
    if report["n_records_same_model"] < report["n_records"]:
        st.caption(
            f"Confiance et classes : {report['n_records_same_model']} prédictions utilisées, "
            "celles du modèle de référence."
        )
    if report["n_records_same_model"]:
        st.markdown("**Classes prédites**")
        st.altair_chart(class_chart(report["outputs"]["predicted_class"]), width="stretch")


def show_usage(api_key: str) -> None:
    st.subheader("Usage par utilisateur")
    result = call_api("GET", "/usage", api_key)
    if result is None:
        return
    rows = []
    for row in result["usage"]:
        last = row["last_request_at"]
        rows.append(
            {
                "Utilisateur": row["user"],
                "Requêtes": row["request_count"],
                "Latence moyenne": french(row["avg_latency_ms"], 1, " ms"),
                "Dernière requête (UTC)": (
                    pd.to_datetime(last, utc=True).strftime("%d/%m/%Y %H:%M") if last else "-"
                ),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="EcoSort", layout="wide")
    st.title("EcoSort")
    with st.container(key="lead"):
        st.write("Déposez la photo d'un déchet, EcoSort vous dit dans quel bac le jeter.")

    api_key, has_access = access_panel()
    if not has_access:
        with st.container(key="panel"):
            st.write("Entrez une clé API valide dans le panneau de gauche pour commencer.")
        return

    # Unlike st.tabs, only the selected view is run: no monitoring call while sorting.
    view = st.segmented_control(
        "Vue",
        ["Trier un déchet", "Surveillance du modèle", "Utilisateurs"],
        default="Trier un déchet",
        required=True,
        label_visibility="collapsed",
    )
    with st.container(key="panel"):
        if view == "Trier un déchet":
            classification_tab(api_key)
        elif view == "Surveillance du modèle":
            show_drift(api_key)
        else:
            show_usage(api_key)


main()
# Last, once the prediction that sets the background colors is known.
apply_style()
