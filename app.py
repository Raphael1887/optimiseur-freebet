import streamlit as st
import httpx
import itertools
import pandas as pd
import datetime
import numpy as np
from scipy.optimize import linprog

# --- CONFIGURATION API ---
try:
    api_keys_str = st.secrets["ODDS_API_KEYS"]
    API_KEYS = [k.strip() for k in api_keys_str.split(",")]
except:
    API_KEYS = ["CLE_SECOURS_1"]

REGIONS = "eu"
MARKETS = "h2h"

CHAMPIONNATS_FR = {
    "soccer_uefa_nations_league": "Ligue des Nations (UEFA)",
    "soccer_france_ligue_one": "Ligue 1",
    "soccer_france_ligue_two": "Ligue 2",
    "soccer_epl": "Premier League (UK)",
    "soccer_spain_la_liga": "La Liga (Espagne)",
    "soccer_germany_bundesliga": "Bundesliga (Allemagne)",
    "soccer_italy_serie_a": "Serie A (Italie)",
    "soccer_portugal_primeira_liga": "Liga Portugal",
    "soccer_netherlands_eredivisie": "Eredivisie (Pays-Bas)",
    "soccer_belgium_first_div": "Pro League (Belgique)",
    "soccer_uefa_champs_league": "Ligue des Champions",
    "soccer_uefa_europa_league": "Ligue Europa"
}
CHAMPIONNATS = list(CHAMPIONNATS_FR.keys())

BOOKMAKERS = {
    "Betclic": "betclic",
    "Unibet": "unibet",
    "Winamax": "winamax",
}

# --- FONCTIONS UTILITAIRES DE BASE ---
def calculer_conversion_individuelle(cotes):
    try:
        if any(c <= 1 for c in cotes): return 0
        return 1 / sum(1 / (c - 1) for c in cotes)
    except: return 0

def calculer_taux_conversion_combine(match1, match2, match3):
    somme_inverses = 0
    for c1 in match1["cotes"]:
        for c2 in match2["cotes"]:
            for c3 in match3["cotes"]:
                cote_comb = c1 * c2 * c3
                if cote_comb <= 1: return 0
                somme_inverses += 1 / (cote_comb - 1)
    if somme_inverses == 0: return 0
    return 1 / somme_inverses

def calculer_trj(cotes):
    marge_raw = sum(1 / c for c in cotes)
    return (1 / marge_raw) * 100

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_odds():
    tous_les_matchs = []
    api_error = None
    cle_index = 0
    
    with httpx.Client(timeout=15.0) as client:
        for sport in CHAMPIONNATS:
            if api_error and "Toutes les clés" in api_error: break
            succes = False
            while not succes and cle_index < len(API_KEYS):
                cle_active = API_KEYS[cle_index]
                url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds/"
                response = client.get(url, params={"apiKey": cle_active, "regions": REGIONS, "markets": MARKETS, "dateFormat": "iso"})
                
                if response.status_code == 200:
                    events = response.json()
                    tous_les_matchs.extend([(sport, match) for match in events])
                    succes = True
                    api_error = None
                elif response.status_code in [429, 401]:
                    cle_index += 1
                    if cle_index >= len(API_KEYS): api_error = "Erreur : Toutes tes clés API ont épuisé leur quota."
                else:
                    succes = True 
    return tous_les_matchs, api_error

# --- FONCTION D'OPTIMISATION MATHÉMATIQUE (PAGE 2) ---
def optimize_allocation(odds_matrix, budgets):
    bookies = list(budgets.keys())
    B = len(bookies)
    O = len(odds_matrix[bookies[0]])

    c = np.zeros(B * O + 1)
    c[-1] = -1

    A_ub = np.zeros((O, B * O + 1))
    b_ub = np.zeros(O)

    for i in range(O):
        for k, b_name in enumerate(bookies):
            A_ub[i, k * O + i] = -(odds_matrix[b_name][i] - 1)
        A_ub[i, -1] = 1

    A_budget = np.zeros((B, B * O + 1))
    b_budget = np.zeros(B)

    for k, b_name in enumerate(bookies):
        A_budget[k, k * O : (k + 1) * O] = 1
        b_budget[k] = budgets[b_name]

    A_ub_total = np.vstack((A_ub, A_budget))
    b_ub_total = np.concatenate((b_ub, b_budget))
    bounds = [(0, None)] * (B * O) + [(0, None)]

    res = linprog(c, A_ub=A_ub_total, b_ub=b_ub_total, bounds=bounds, method='highs')

    if not res.success: return 0, {}

    profit = res.x[-1]
    allocations = {}
    for k, b_name in enumerate(bookies):
        allocations[b_name] = res.x[k * O : (k + 1) * O]
    return profit, allocations

# ==========================================
# GESTION DES PAGES (MENU LATÉRAL)
# ==========================================
st.set_page_config(page_title="Optimiseur Freebets", page_icon="⚽", layout="wide")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Choisis ton module :", [
    "🔍 Page 1 : Mono-Bookmaker", 
    "🧠 Page 2 : Répartition Multi-Bookmakers"
])

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎯 Filtres Globaux")
filtre_nations = st.sidebar.checkbox("🌍 Afficher UNIQUEMENT la Ligue des Nations", value=False)
filtre_weekend = st.sidebar.checkbox("📅 UNIQUEMENT matchs du Week-end", value=False)

if st.sidebar.button(f"🔄 Rafraîchir toutes les cotes API"):
    fetch_all_odds.clear()
    st.sidebar.success("Cache vidé !")

# Récupération globale des données
raw_data, api_error = fetch_all_odds()

# ==========================================
# PAGE 1 : L'ANCIEN SYSTÈME (MONO-BOOKMAKER)
# ==========================================
if page == "🔍 Page 1 : Mono-Bookmaker":
    st.title("⚽ Optimiseur de Freebets (Simple)")
    
    nom_bookmaker = st.selectbox("Choisis ton bookmaker :", list(BOOKMAKERS.keys()) + ["Betclic (FR)", "Winamax (FR)", "Unibet (FR)"])
    # Ajustement pour la rétrocompatibilité des noms
    bookmaker_key = "winamax" if "winamax" in nom_bookmaker.lower() else "unibet" if "unibet" in nom_bookmaker.lower() else "betclic"

    if st.button(f"🔍 Chercher les meilleurs matchs sur {nom_bookmaker}"):
        matchs_bookie = []
        
        with st.spinner("Analyse des cotes en cours..."):
            if api_error: st.error(api_error)
            
            for sport, match in raw_data:
                if filtre_nations and sport != "soccer_uefa_nations_league": continue
                    
                data_bookie = next((b for b in match.get("bookmakers", []) if bookmaker_key in b["key"].lower()), None)
                if data_bookie:
                    h2h = next((m for m in data_bookie["markets"] if m["key"] == "h2h"), None)
                    if h2h and len(h2h["outcomes"]) == 3:
                        heure_match_brute = match.get('commence_time', '')
                        try:
                            dt = pd.to_datetime(heure_match_brute)
                            dt_paris = dt.tz_convert('Europe/Paris')
                            date_formattee = dt_paris.strftime('%d/%m/%Y %H:%M')
                            if filtre_weekend:
                                aujourd_hui = datetime.datetime.now(datetime.timezone.utc)
                                jours_avant_vendredi = (4 - aujourd_hui.weekday()) % 7
                                debut_weekend = aujourd_hui.replace(hour=0, minute=0, second=0, microsecond=0) if aujourd_hui.weekday() >= 4 else (aujourd_hui + datetime.timedelta(days=jours_avant_vendredi)).replace(hour=0, minute=0, second=0, microsecond=0)
                                fin_weekend = debut_weekend + datetime.timedelta(days=2, hours=23, minutes=59)
                                if not (debut_weekend <= dt <= fin_weekend): continue 
                        except:
                            date_formattee = heure_match_brute
                            if filtre_weekend: continue 
                        
                        home_team, away_team = match['home_team'], match['away_team']
                        cote_1 = next((o["price"] for o in h2h["outcomes"] if o["name"] == home_team), None)
                        cote_2 = next((o["price"] for o in h2h["outcomes"] if o["name"] == away_team), None)
                        cote_N = next((o["price"] for o in h2h["outcomes"] if o["name"] == "Draw"), None)
                        
                        if cote_1 and cote_N and cote_2:
                            cotes = [cote_1, cote_N, cote_2]
                            matchs_bookie.append({
                                "Championnat": CHAMPIONNATS_FR.get(sport, sport),
                                "Date": date_formattee, "Home": home_team, "Away": away_team,
                                "cotes": cotes, "TRJ": calculer_trj(cotes)
                            })

        if not matchs_bookie: st.warning("Aucun match trouvé.")
        else:
            st.success(f"✅ {len(matchs_bookie)} matchs analysés.")
            matchs_tries = sorted(matchs_bookie, key=lambda x: x["TRJ"], reverse=True)[:15]
            
            if len(matchs_tries) < 3: st.error("Pas assez de matchs trouvés.")
            else:
                combinaisons = list(itertools.combinations(matchs_tries, 3))
                meilleure_combo, meilleur_taux = None, 0
                for combo in combinaisons:
                    taux = calculer_taux_conversion_combine(combo[0], combo[1], combo[2])
                    if taux > meilleur_taux: meilleur_taux, meilleure_combo = taux, combo
                
                st.subheader("🏆 Meilleure combinaison")
                st.metric(label="Taux de conversion global estimé", value=f"{meilleur_taux * 100:.2f} %".replace(".", ","))
                
                lignes_tableau = []
                for match in meilleure_combo:
                    lignes_tableau.append({"Compétition": match["Championnat"], "Date": match["Date"], "Équipe 1": match["Home"], "Nul": "NUL", "Équipe 2": match["Away"], "Victoire": match["cotes"][0], "Cote Nul": match["cotes"][1], "Défaite": match["cotes"][2]})
                st.dataframe(pd.DataFrame(lignes_tableau), use_container_width=True, hide_index=True)


# ==========================================
# PAGE 2 : LE NOUVEAU SYSTÈME (MULTI-BOOKMAKERS CROSS-OPTIMIZATION)
# ==========================================
elif page == "🧠 Page 2 : Répartition Multi-Bookmakers":
    st.title("Conversion de Freebets (Cross-Bookmakers)")
    
    # --- UI : Saisie des soldes de Freebets ---
    st.markdown("##### Freebets disponibles")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        use_winamax = st.checkbox("Winamax", value=True)
        solde_winamax = st.number_input("Montant (€)", value=100.0, step=10.0, key="w_s") if use_winamax else 0
    with col2:
        use_betclic = st.checkbox("Betclic", value=False)
        solde_betclic = st.number_input("Montant (€)", value=100.0, step=10.0, key="b_s") if use_betclic else 0
    with col3:
        use_unibet = st.checkbox("Unibet", value=True)
        solde_unibet = st.number_input("Montant (€)", value=100.0, step=10.0, key="u_s") if use_unibet else 0

    budgets_actifs = {}
    if use_winamax and solde_winamax > 0: budgets_actifs["Winamax"] = solde_winamax
    if use_betclic and solde_betclic > 0: budgets_actifs["Betclic"] = solde_betclic
    if use_unibet and solde_unibet > 0: budgets_actifs["Unibet"] = solde_unibet

    st.markdown("##### Méthode de conversion")
    nb_matchs = st.radio("Nombre de matchs à combiner", [2, 3], horizontal=True, format_func=lambda x: f"{x} matchs ({3**x} combinaisons)")

    if st.button("Calculer la conversion optimale", type="primary"):
        if len(budgets_actifs) < 1:
            st.error("Sélectionne au moins un bookmaker avec un solde supérieur à 0.")
        else:
            with st.spinner("Construction des matrices mathématiques et optimisation..."):
                
                # 1. Préparation des données (on regroupe les cotes de tous les bookies par match)
                dict_matchs = {}
                for sport, match in raw_data:
                    if filtre_nations and sport != "soccer_uefa_nations_league": continue
                    
                    try:
                        dt = pd.to_datetime(match.get('commence_time', ''))
                        if filtre_weekend:
                            aujourd_hui = datetime.datetime.now(datetime.timezone.utc)
                            jours_avant_vendredi = (4 - aujourd_hui.weekday()) % 7
                            debut_weekend = aujourd_hui.replace(hour=0, minute=0, second=0, microsecond=0) if aujourd_hui.weekday() >= 4 else (aujourd_hui + datetime.timedelta(days=jours_avant_vendredi)).replace(hour=0, minute=0, second=0, microsecond=0)
                            fin_weekend = debut_weekend + datetime.timedelta(days=2, hours=23, minutes=59)
                            if not (debut_weekend <= dt <= fin_weekend): continue 
                    except: pass

                    match_id = f"{match['home_team']} - {match['away_team']}"
                    cotes_bookies = {}
                    
                    for b in match.get("bookmakers", []):
                        b_key = b["key"].lower()
                        bookie_name = None
                        if "winamax" in b_key and "Winamax" in budgets_actifs: bookie_name = "Winamax"
                        elif "betclic" in b_key and "Betclic" in budgets_actifs: bookie_name = "Betclic"
                        elif "unibet" in b_key and "Unibet" in budgets_actifs: bookie_name = "Unibet"
                        
                        if bookie_name:
                            h2h = next((m for m in b["markets"] if m["key"] == "h2h"), None)
                            if h2h and len(h2h["outcomes"]) == 3:
                                c1 = next((o["price"] for o in h2h["outcomes"] if o["name"] == match['home_team']), None)
                                c2 = next((o["price"] for o in h2h["outcomes"] if o["name"] == match['away_team']), None)
                                cN = next((o["price"] for o in h2h["outcomes"] if o["name"] == "Draw"), None)
                                if c1 and c2 and cN: cotes_bookies[bookie_name] = [c1, cN, c2]

                    # Ne garder le match QUE s'il est dispo sur TOUS les bookmakers sélectionnés
                    if len(cotes_bookies) == len(budgets_actifs):
                        # Calcul TRJ moyen pour trier les meilleurs matchs
                        trj_moyen = np.mean([calculer_trj(cotes_bookies[b]) for b in cotes_bookies])
                        dict_matchs[match_id] = {
                            "Home": match['home_team'], "Away": match['away_team'],
                            "Date": dt.strftime('%d/%m %H:%M') if type(dt) != str else "N/A",
                            "cotes": cotes_bookies, "TRJ_moyen": trj_moyen
                        }

                # 2. Tri et Sélection des meilleurs matchs
                matchs_valides = sorted(list(dict_matchs.values()), key=lambda x: x["TRJ_moyen"], reverse=True)
                
                if len(matchs_valides) < nb_matchs:
                    st.error(f"Pas assez de matchs disponibles simultanément sur les bookmakers choisis.")
                else:
                    top_matchs = matchs_valides[:12] # On prend le Top 12 pour que l'algorithme aille vite
                    combos = list(itertools.combinations(top_matchs, nb_matchs))
                    
                    meilleur_profit = 0
                    meilleure_allocation = {}
                    meilleur_combo = None
                    meilleure_matrice = {}

                    # 3. L'algorithme d'optimisation
                    for combo in combos:
                        outcomes_indices = list(itertools.product([0, 1, 2], repeat=nb_matchs))
                        odds_matrix = {}
                        
                        for b_name in budgets_actifs.keys():
                            combined_odds = []
                            for out in outcomes_indices:
                                cote_comb = 1
                                for idx_match, idx_issue in enumerate(out):
                                    cote_comb *= combo[idx_match]["cotes"][b_name][idx_issue]
                                combined_odds.append(cote_comb)
                            odds_matrix[b_name] = combined_odds
                            
                        profit, allocations = optimize_allocation(odds_matrix, budgets_actifs)
                        
                        if profit > meilleur_profit:
                            meilleur_profit = profit
                            meilleure_allocation = allocations
                            meilleur_combo = combo
                            meilleure_matrice = odds_matrix

                    # 4. Affichage des résultats
                    total_utilise = sum(budgets_actifs.values())
                    taux_conversion = (meilleur_profit / total_utilise) * 100
                    
                    nb_tickets = sum(1 for allocs in meilleure_allocation.values() for mise in allocs if mise >= 0.10)

                    st.markdown("---")
                    c1, c2 = st.columns(2)
                    c1.success(f"**{meilleur_profit:.2f} €**\n\nCash après conversion")
                    c2.info(f"**{taux_conversion:.2f} %**\n\nTaux de conversion garanti")
                    
                    c3, c4 = st.columns(2)
                    c3.metric("Tickets à placer", nb_tickets)
                    c4.metric("Freebets utilisés", f"{total_utilise:.2f} €")

                    st.markdown("### 📋 Détail des tickets à placer")
                    
                    outcomes_indices = list(itertools.product([0, 1, 2], repeat=nb_matchs))
                    
                    def nom_issue(match, idx):
                        if idx == 0: return match["Home"]
                        elif idx == 1: return "Match Nul"
                        else: return match["Away"]

                    for b_name in budgets_actifs.keys():
                        mises = meilleure_allocation[b_name]
                        lignes_tickets = []
                        for i, mise in enumerate(mises):
                            if mise >= 0.10: # On n'affiche que les tickets avec une mise > 10 centimes
                                issues_ticket = " x ".join([f"{nom_issue(meilleur_combo[m_idx], out)} ({meilleur_combo[m_idx]['cotes'][b_name][out]:.2f})" for m_idx, out in enumerate(outcomes_indices[i])])
                                gain = mise * (meilleure_matrice[b_name][i] - 1)
                                lignes_tickets.append({
                                    "COMBINÉ": issues_ticket,
                                    "COTE": f"{meilleure_matrice[b_name][i]:.2f}",
                                    "MISE": f"{mise:.2f} €",
                                    "GAIN NET": f"{gain:.2f} €"
                                })
                        
                        if lignes_tickets:
                            with st.expander(f"🔴 Tickets à placer sur {b_name}", expanded=True):
                                st.dataframe(pd.DataFrame(lignes_tickets), use_container_width=True, hide_index=True)
