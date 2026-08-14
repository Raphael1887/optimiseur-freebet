import streamlit as st
import httpx
import itertools
import pandas as pd

# Configuration API
try:
    API_KEY = st.secrets["ODDS_API_KEY"]
except:
    API_KEY = "4a4b5af7d9fb4103dc127ed09ac6abcc"

REGIONS = "eu,uk"
MARKETS = "h2h"

# Dictionnaire pour traduire les championnats en français
CHAMPIONNATS_FR = {
    "soccer_uefa_champs_league": "Ligue des Champions",
    "soccer_uefa_europa_league": "Ligue Europa",
    "soccer_uefa_europa_conference_league": "Ligue Conférence",
    "soccer_france_ligue_one": "Ligue 1",
    "soccer_france_ligue_two": "Ligue 2",
    "soccer_epl": "Premier League (UK)",
    "soccer_efl_champ": "Championship (UK)",
    "soccer_spain_la_liga": "La Liga (Espagne)",
    "soccer_spain_segunda_division": "La Liga 2 (Espagne)",
    "soccer_germany_bundesliga": "Bundesliga (Allemagne)",
    "soccer_germany_bundesliga2": "Bundesliga 2 (Allemagne)",
    "soccer_italy_serie_a": "Serie A (Italie)",
    "soccer_italy_serie_b": "Serie B (Italie)",
    "soccer_portugal_primeira_liga": "Liga Portugal",
    "soccer_netherlands_eredivisie": "Eredivisie (Pays-Bas)",
    "soccer_belgium_first_div": "Pro League (Belgique)",
    "soccer_turkey_super_league": "Süper Lig (Turquie)",
    "soccer_switzerland_superleague": "Super League (Suisse)",
    "soccer_spl": "Premiership (Écosse)",
    "soccer_greece_super_league": "Super League (Grèce)",
    "soccer_denmark_superliga": "Superliga (Danemark)",
    "soccer_brazil_campeonato": "Serie A (Brésil)",
    "soccer_usa_mls": "MLS (USA)",
    "soccer_argentina_primera_division": "Primera Division (Argentine)"
}

CHAMPIONNATS = list(CHAMPIONNATS_FR.keys())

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

def calculer_trj(cotes):
    marge_raw = sum(1 / c for c in cotes)
    return (1 / marge_raw) * 100

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_odds():
    tous_les_matchs = []
    api_error = None
    with httpx.Client(timeout=15.0) as client:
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
            elif response.status_code == 429:
                api_error = "Erreur 429 : Quota dépassé. Tu as consommé tes 500 requêtes gratuites."
                break  # On arrête tout uniquement si le quota est vide
            elif response.status_code == 401:
                api_error = "Erreur 401 : Clé API invalide."
                break  # On arrête tout uniquement si la clé est mauvaise
            else:
                # Si c'est une erreur 404 (Sport inconnu/hors saison), on l'ignore en silence et on passe au suivant !
                continue
                
    return tous_les_matchs, api_error

# --- INTERFACE STREAMLIT ---
st.set_page_config(page_title="Optimiseur de Freebets", page_icon="⚽", layout="centered")
st.title("⚽ Optimiseur de Freebets")

# Calcule dynamiquement le multiplicateur en fonction du nombre de régions (ex: "eu,uk" = 2)
multiplicateur_region = len(REGIONS.split(','))
cout_reel = len(CHAMPIONNATS) * multiplicateur_region

if st.button(f"🔄 Rafraîchir les cotes (Consomme {cout_reel} crédits)"):
    fetch_all_odds.clear()
    st.success("Cache vidé. Clique sur le bouton de recherche ci-dessous pour actualiser.")

nom_bookmaker = st.selectbox("Choisis ton bookmaker :", list(BOOKMAKERS.keys()))
bookmaker_key = BOOKMAKERS[nom_bookmaker]

if st.button(f"🔍 Chercher les meilleurs matchs sur {nom_bookmaker}"):
    matchs_bookie = []
    
    with st.spinner("Analyse des cotes en cours..."):
        # On récupère maintenant les données ET les éventuelles erreurs
        raw_data, api_error = fetch_all_odds()
        
        # Affichage de l'erreur s'il y en a une
        if api_error:
            st.error("🚨 L'API a bloqué la requête :")
            st.code(api_error)
            if "429" in api_error or "requests limit" in api_error.lower():
                st.warning("💡 C'est l'erreur 429 : Tu as consommé tes 500 requêtes gratuites. Il faut utiliser une nouvelle clé API ou attendre le mois prochain.")
        
        for sport, match in raw_data:
            data_bookie = next((b for b in match.get("bookmakers", []) if bookmaker_key in b["key"].lower()), None)
            if data_bookie:
                h2h = next((m for m in data_bookie["markets"] if m["key"] == "h2h"), None)
                if h2h and len(h2h["outcomes"]) == 3:
                    
                    home_team = match['home_team']
                    away_team = match['away_team']
                    heure_match_brute = match.get('commence_time', '')
                    
                    try:
                        dt = pd.to_datetime(heure_match_brute)
                        date_formattee = dt.tz_convert('Europe/Paris').strftime('%d/%m/%Y %H:%M')
                    except:
                        date_formattee = heure_match_brute
                    
                    cote_1 = next((o["price"] for o in h2h["outcomes"] if o["name"] == home_team), None)
                    cote_2 = next((o["price"] for o in h2h["outcomes"] if o["name"] == away_team), None)
                    cote_N = next((o["price"] for o in h2h["outcomes"] if o["name"] == "Draw"), None)
                    
                    if cote_1 and cote_N and cote_2:
                        cotes = [cote_1, cote_N, cote_2]
                        
                        matchs_bookie.append({
                            "Championnat": CHAMPIONNATS_FR.get(sport, sport),
                            "Date": date_formattee,
                            "Home": home_team,
                            "Away": away_team,
                            "cotes": cotes,
                            "Score Indiv": calculer_conversion_individuelle(cotes),
                            "TRJ": calculer_trj(cotes)
                        })

    if not matchs_bookie and not api_error:
        st.warning(f"Aucun match trouvé pour {nom_bookmaker} actuellement. (Le bookmaker n'a peut-être pas encore sorti ses cotes pour ces championnats).")
    elif matchs_bookie:
        st.success(f"✅ {len(matchs_bookie)} matchs analysés avec succès.")
        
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
        st.metric(label="Taux de conversion global", value=f"{meilleur_taux * 100:.2f} %".replace(".", ","))
        
        lignes_tableau = []
        for match in meilleure_combo:
            lignes_tableau.append({
                "Date": match["Date"],
                "Équipe 1": match["Home"],
                "Nul (Texte)": "NUL",
                "Équipe 2": match["Away"],
                "Victoire": str(match["cotes"][0]).replace(".", ","),
                "Nul": str(match["cotes"][1]).replace(".", ","),
                "Défaite": str(match["cotes"][2]).replace(".", ","),
                "TRJ": str(match["TRJ"]).replace(".", ",")
            })
            
        df_results = pd.DataFrame(lignes_tableau)
        st.dataframe(df_results, use_container_width=True, hide_index=True)
