import streamlit as st
import httpx
import itertools
import pandas as pd

# Configuration API
API_KEY = st.secrets["ODDS_API_KEY"]  # Pense à sécuriser cette clé plus tard
REGIONS = "eu"
MARKETS = "h2h"

# Les 10 championnats majeurs
# Les 24 championnats et coupes majeurs
CHAMPIONNATS = [
    # Coupes d'Europe
    "soccer_uefa_champs_league",             # Ligue des Champions
    "soccer_uefa_europa_league",             # Ligue Europa
    "soccer_uefa_europa_conference_league",  # Ligue Conférence

    # Top 5 Européen
    "soccer_france_ligue_one",               # Ligue 1 (France)
    "soccer_epl",                            # Premier League (Angleterre)
    "soccer_spain_la_liga",                  # La Liga (Espagne)
    "soccer_germany_bundesliga",             # Bundesliga (Allemagne)
    "soccer_italy_serie_a",                  # Serie A (Italie)

    # Deuxièmes divisions du Top 5
    "soccer_france_ligue_two",               # Ligue 2 (France)
    "soccer_efl_champ",                      # Championship (Angleterre)
    "soccer_spain_segunda_division",         # La Liga 2 (Espagne)
    "soccer_germany_bundesliga2",            # Bundesliga 2 (Allemagne)
    "soccer_italy_serie_b",                  # Serie B (Italie)

    # Autres ligues européennes importantes
    "soccer_portugal_primeira_liga",         # Liga Portugal
    "soccer_netherlands_eredivisie",         # Eredivisie (Pays-Bas)
    "soccer_belgium_first_div",              # Pro League (Belgique)
    "soccer_turkey_super_league",            # Süper Lig (Turquie)
    "soccer_switzerland_superleague",        # Super League (Suisse)
    "soccer_scotland_premiership",           # Premiership (Écosse)
    "soccer_greece_super_league",            # Super League (Grèce)
    "soccer_denmark_superliga",              # Superliga (Danemark)

    # Amériques
    "soccer_brazil_campeonato",              # Serie A (Brésil)
    "soccer_usa_mls",                        # MLS (USA)
    "soccer_argentina_primera_division"      # Primera Division (Argentine)
]

BOOKMAKERS = {
    "Betclic": "betclic",
    "Unibet": "unibet",
    "Winamax": "winamax",
    "Bet365": "bet365"
}

def calculer_conversion_individuelle(cotes):
    try:
        if any(c <= 1 for c in cotes): return 0
        return 1 / sum(1 / (c - 1) for c in cotes)
    except ZeroDivisionError:
        return 0

def calculer_taux_conversion_combine(match1, match2, match3):
    somme_inverses = 0
    for c1 in match1["cotes"]:
        for c2 in match2["cotes"]:
            for c3 in match3["cotes"]:
                cote_comb = c1 * c2 * c3
                if cote_comb <= 1: return 0
                somme_inverses += 1 / (cote_comb - 1)
    return 1 / somme_inverses

# --- LE SYSTÈME DE CACHE STREAMLIT ---
# ttl=3600 signifie que les données sont gardées en mémoire pendant 1 heure (3600 secondes).
# Aucun nouvel appel API ne sera fait dans ce laps de temps, même si tu cliques plusieurs fois.
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_odds():
    tous_les_matchs = []
    
    with httpx.Client() as client:
        for sport in CHAMPIONNATS:
            url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds/"
            response = client.get(url, params={
                "apiKey": API_KEY, 
                "regions": REGIONS, 
                "markets": MARKETS, 
                "dateFormat": "iso"
            })
            
            if response.status_code == 200:
                events = response.json()
                tous_les_matchs.extend([(sport, match) for match in events])
                
    return tous_les_matchs


# --- INTERFACE STREAMLIT ---
st.set_page_config(page_title="Optimiseur de Freebets", page_icon="⚽", layout="centered")
st.title("⚽ Optimiseur de Freebets")
st.markdown("Trouve la meilleure combinaison de 3 matchs pour convertir tes paris gratuits sans exploser tes quotas d'API.")

# Bouton pour forcer le rafraîchissement manuel du cache de manière dynamique
if st.button(f"🔄 Rafraîchir les données (Consomme {len(CHAMPIONNATS)} crédits)"):
    fetch_all_odds.clear()
    st.success("Cache vidé. Les cotes seront mises à jour lors de la prochaine recherche.")

nom_bookmaker = st.selectbox("Choisis ton bookmaker :", list(BOOKMAKERS.keys()))
bookmaker_key = BOOKMAKERS[nom_bookmaker]

if st.button(f"🔍 Chercher les meilleurs matchs sur {nom_bookmaker}"):
    matchs_bookie = []
    
    with st.spinner("Analyse des cotes en cours (Récupération depuis l'API ou le cache)..."):
        # On appelle la fonction en cache (instantané si déjà requêté il y a moins d'une heure)
        raw_data = fetch_all_odds()
        
        # On filtre la donnée brute (en mémoire) spécifiquement pour le bookmaker choisi
        for sport, match in raw_data:
            data_bookie = next((b for b in match.get("bookmakers", []) if bookmaker_key in b["key"].lower()), None)
            if data_bookie:
                h2h = next((m for m in data_bookie["markets"] if m["key"] == "h2h"), None)
                if h2h and len(h2h["outcomes"]) == 3:
                    cotes = [o["price"] for o in h2h["outcomes"]]
                    matchs_bookie.append({
                        "Match": f"{match['home_team']} vs {match['away_team']}",
                        "Championnat": sport.replace("soccer_", "").replace("_", " ").title(),
                        "cotes": cotes,
                        "Score Indiv": calculer_conversion_individuelle(cotes)
                    })

    if not matchs_bookie:
        st.warning(f"Aucun match trouvé pour {nom_bookmaker} actuellement.")
    else:
        st.success(f"✅ {len(matchs_bookie)} matchs analysés avec succès.")
        
        # On prend le Top 15 pour éviter l'explosion combinatoire
        matchs_tries = sorted(matchs_bookie, key=lambda x: x["Score Indiv"], reverse=True)[:15]
        combinaisons = list(itertools.combinations(matchs_tries, 3))
        
        meilleure_combo = None
        meilleur_taux = 0
        
        progress_bar = st.progress(0)
        total_combos = len(combinaisons)
        
        for idx, combo in enumerate(combinaisons):
            taux = calculer_taux_conversion_combine(combo[0], combo[1], combo[2])
            if taux > meilleur_taux:
                meilleur_taux = taux
                meilleure_combo = combo
            if idx % 50 == 0:
                progress_bar.progress(idx / total_combos)
                
        progress_bar.progress(1.0)
        
        st.divider()
        st.subheader("🏆 Meilleure combinaison trouvée")
        st.metric(label="Taux de conversion estimé", value=f"{meilleur_taux * 100:.2f} %")
        
        df_results = pd.DataFrame([
            {"Championnat": meilleure_combo[0]["Championnat"], "Match": meilleure_combo[0]["Match"], "Cotes (1N2)": meilleure_combo[0]["cotes"]},
            {"Championnat": meilleure_combo[1]["Championnat"], "Match": meilleure_combo[1]["Match"], "Cotes (1N2)": meilleure_combo[1]["cotes"]},
            {"Championnat": meilleure_combo[2]["Championnat"], "Match": meilleure_combo[2]["Match"], "Cotes (1N2)": meilleure_combo[2]["cotes"]}
        ])
        
        st.dataframe(df_results, use_container_width=True)