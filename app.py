import streamlit as st
import httpx
import itertools
import pandas as pd
import datetime
import numpy as np
from scipy.optimize import linprog

# --- CONFIGURATION API ET JSONBIN ---
try:
    api_keys_str = st.secrets["ODDS_API_KEYS"]
    API_KEYS = [k.strip() for k in api_keys_str.split(",")]
except:
    API_KEYS = ["CLE_SECOURS_1"] 

JSONBIN_ID = "6abe5d99ffd5d1605342b244"
JSONBIN_KEY = "$2a$10$WjOt79lOb8qEpwu5tkp5oucKNEuD7ajfjMcQ0h6m6NiWzjaIaxQDi"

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
    "Betclic (FR)": "betclic_fr",
    "Unibet (FR)": "unibet_fr",
    "Winamax (FR)": "winamax_fr",
    "Bet365 (Local)": "bet365_maison"
}

# --- FONCTIONS UTILITAIRES ---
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
        # 1. Extraction The-Odds-API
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
                    if cle_index >= len(API_KEYS): api_error = "Erreur quotas API."
                else:
                    succes = True 

        # 2. Extraction JSONBin
        try:
            url_bin = f"https://api.jsonbin.io/v3/b/{JSONBIN_ID}/latest"
            resp_bin = client.get(url_bin, headers={"X-Master-Key": JSONBIN_KEY})
            if resp_bin.status_code == 200:
                bet365_data = resp_bin.json().get('record', [])
                for item in bet365_data:
                    try:
                        parts = item["Match"].split(" - ")
                        if len(parts) == 2:
                            home, away = parts[0].strip(), parts[1].strip()
                            match_api_format = {
                                "home_team": home, "away_team": away,
                                "commence_time": "Scraping Local", 
                                "bookmakers": [{
                                    "key": "bet365_maison",
                                    "markets": [{"key": "h2h", "outcomes": [
                                        {"name": home, "price": item["1"]},
                                        {"name": "Draw", "price": item["N"]},
                                        {"name": away, "price": item["2"]}
                                    ]}]
                                }]
                            }
                            tous_les_matchs.append(("soccer_uefa_nations_league", match_api_format))
                    except: pass
        except: pass

    return tous_les_matchs, api_error

def optimize_allocation(odds_matrix, budgets):
    bookies = list(budgets.keys())
    B, O = len(bookies), len(odds_matrix[bookies[0]])
    c = np.zeros(B * O + 1)
    c[-1] = -1
    A_ub, b_ub = np.zeros((O, B * O + 1)), np.zeros(O)

    for i in range(O):
        for k, b_name in enumerate(bookies):
            A_ub[i, k * O + i] = -(odds_matrix[b_name][i] - 1)
        A_ub[i, -1] = 1

    A_budget, b_budget = np.zeros((B, B * O + 1)), np.zeros(B)
    for k, b_name in enumerate(bookies):
        A_budget[k, k * O : (k + 1) * O] = 1
        b_budget[k] = budgets[b_name]

    A_ub_total = np.vstack((A_ub, A_budget))
    b_ub_total = np.concatenate((b_ub, b_budget))
    bounds = [(0, None)] * (B * O) + [(0, None)]

    res = linprog(c, A_ub=A_ub_total, b_ub=b_ub_total, bounds=bounds, method='highs')
    if not res.success: return 0, {}

    return res.x[-1], {b_name: res.x[k * O : (k + 1) * O] for k, b_name in enumerate(bookies)}

# --- INTERFACE UTILISATEUR ---
st.set_page_config(page_title="Optimiseur Freebets", page_icon="⚽", layout="wide")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Choisis ton module :", ["🔍 Page 1 : Mono-Bookmaker", "🧠 Page 2 : Répartition Multi-Bookmakers"])

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Rafraîchir toutes les cotes API"):
    fetch_all_odds.clear()
    if 'resultats_optimisation' in st.session_state:
        del st.session_state['resultats_optimisation']
    st.sidebar.success("Cache vidé !")

raw_data, api_error = fetch_all_odds()

# ==========================================
# PAGE 1 : MONO-BOOKMAKER
# ==========================================
if page == "🔍 Page 1 : Mono-Bookmaker":
    st.title("⚽ Optimiseur de Freebets (Simple)")
    nom_bookmaker = st.selectbox("Choisis ton bookmaker :", list(BOOKMAKERS.keys()))
    bookmaker_key = BOOKMAKERS[nom_bookmaker]

    if st.button(f"🔍 Chercher sur {nom_bookmaker}"):
        matchs_bookie = []
        with st.spinner("Analyse en cours..."):
            if api_error: st.error(api_error)
            for sport, match in raw_data:
                data_bookie = next((b for b in match.get("bookmakers", []) if bookmaker_key == b["key"].lower()), None)
                if data_bookie:
                    h2h = next((m for m in data_bookie["markets"] if m["key"] == "h2h"), None)
                    if h2h and len(h2h["outcomes"]) == 3:
                        h, a = match['home_team'], match['away_team']
                        c1 = next((o["price"] for o in h2h["outcomes"] if o["name"] == h), None)
                        c2 = next((o["price"] for o in h2h["outcomes"] if o["name"] == a), None)
                        cN = next((o["price"] for o in h2h["outcomes"] if o["name"] == "Draw"), None)
                        
                        if c1 and cN and c2:
                            cotes = [c1, cN, c2]
                            dt_str = match.get('commence_time', '')
                            try:
                                dt_str = pd.to_datetime(dt_str).tz_convert('Europe/Paris').strftime('%d/%m/%Y %H:%M') if "Scraping" not in dt_str else dt_str
                            except: pass
                            matchs_bookie.append({"Championnat": CHAMPIONNATS_FR.get(sport, sport), "Date": dt_str, "Home": h, "Away": a, "cotes": cotes, "TRJ": calculer_trj(cotes)})

        if matchs_bookie:
            st.success(f"✅ {len(matchs_bookie)} matchs analysés.")
            matchs_tries = sorted(matchs_bookie, key=lambda x: x["TRJ"], reverse=True)[:15]
            if len(matchs_tries) >= 3:
                meilleur_taux, meilleure_combo = 0, None
                for combo in itertools.combinations(matchs_tries, 3):
                    taux = calculer_taux_conversion_combine(*combo)
                    if taux > meilleur_taux: meilleur_taux, meilleure_combo = taux, combo
                
                st.subheader("🏆 Meilleure combinaison")
                st.metric("Taux de conversion global estimé", f"{meilleur_taux * 100:.2f} %".replace(".", ","))
                lignes = [{"Compétition": m["Championnat"], "Date": m["Date"], "Équipe 1": m["Home"], "Nul": "NUL", "Équipe 2": m["Away"], "Victoire": m["cotes"][0], "Cote Nul": m["cotes"][1], "Défaite": m["cotes"][2]} for m in meilleure_combo]
                st.dataframe(pd.DataFrame(lignes), use_container_width=True, hide_index=True)
            else: st.error("Pas assez de matchs.")
        else: st.warning("Aucun match trouvé.")

# ==========================================
# PAGE 2 : MULTI-BOOKMAKERS
# ==========================================
elif page == "🧠 Page 2 : Répartition Multi-Bookmakers":
    st.title("Conversion de Freebets (Cross-Bookmakers)")
    
    st.markdown("##### Freebets disponibles")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        use_winamax = st.checkbox("Winamax", value=True)
        solde_winamax = st.number_input("Montant (€)", value=100.0, step=10.0, key="ws") if use_winamax else 0
    with col2:
        use_betclic = st.checkbox("Betclic", value=False)
        solde_betclic = st.number_input("Montant (€)", value=100.0, step=10.0, key="bs") if use_betclic else 0
    with col3:
        use_unibet = st.checkbox("Unibet", value=False)
        solde_unibet = st.number_input("Montant (€)", value=100.0, step=10.0, key="us") if use_unibet else 0
    with col4:
        use_bet365 = st.checkbox("Bet365 (Local)", value=True)
        solde_bet365 = st.number_input("Montant (€)", value=100.0, step=10.0, key="b3s") if use_bet365 else 0

    budgets_actifs = {k: v for k, v in zip(["Winamax", "Betclic", "Unibet", "Bet365"], [solde_winamax, solde_betclic, solde_unibet, solde_bet365]) if v > 0}
    nb_matchs = st.radio("Nombre de matchs à combiner", [2, 3], horizontal=True, format_func=lambda x: f"{x} matchs")

    if st.button("Calculer la conversion optimale", type="primary"):
        if not budgets_actifs: st.error("Sélectionne au moins un bookmaker.")
        else:
            with st.spinner("Optimisation mathématique en cours..."):
                dict_matchs = {}
                for sport, match in raw_data:
                    dt_str = match.get('commence_time', '')
                    try: dt_str = pd.to_datetime(dt_str).tz_convert('Europe/Paris').strftime('%d/%m %H:%M') if "Scraping" not in dt_str else "N/A"
                    except: dt_str = "N/A"

                    cotes_bookies, h, a = {}, match['home_team'], match['away_team']
                    for b in match.get("bookmakers", []):
                        b_key = b["key"].lower()
                        b_name = "Winamax" if b_key == "winamax_fr" and "Winamax" in budgets_actifs else \
                                 "Betclic" if b_key == "betclic_fr" and "Betclic" in budgets_actifs else \
                                 "Unibet" if b_key == "unibet_fr" and "Unibet" in budgets_actifs else \
                                 "Bet365" if b_key == "bet365_maison" and "Bet365" in budgets_actifs else None
                        
                        if b_name:
                            h2h = next((m for m in b["markets"] if m["key"] == "h2h"), None)
                            if h2h and len(h2h["outcomes"]) == 3:
                                c1 = next((o["price"] for o in h2h["outcomes"] if o["name"] == h), None)
                                c2 = next((o["price"] for o in h2h["outcomes"] if o["name"] == a), None)
                                cN = next((o["price"] for o in h2h["outcomes"] if o["name"] == "Draw"), None)
                                if c1 and c2 and cN: cotes_bookies[b_name] = [c1, cN, c2]

                    if len(cotes_bookies) == len(budgets_actifs):
                        dict_matchs[f"{h} - {a}"] = {"Home": h, "Away": a, "Date": dt_str, "Championnat": CHAMPIONNATS_FR.get(sport, sport), "cotes": cotes_bookies, "TRJ_moyen": np.mean([calculer_trj(c) for c in cotes_bookies.values()])}

                matchs_valides = sorted(dict_matchs.values(), key=lambda x: x["TRJ_moyen"], reverse=True)
                if len(matchs_valides) < nb_matchs: 
                    st.error("Pas assez de matchs disponibles sur tous les bookmakers sélectionnés simultanément.")
                else:
                    meilleur_profit, meilleure_allocation, meilleur_combo, meilleure_matrice = 0, {}, None, {}
                    for combo in itertools.combinations(matchs_valides[:12], nb_matchs):
                        odds_matrix = {b: [np.prod([combo[m_idx]["cotes"][b][out] for m_idx, out in enumerate(outcomes)]) for outcomes in itertools.product([0, 1, 2], repeat=nb_matchs)] for b in budgets_actifs.keys()}
                        profit, allocations = optimize_allocation(odds_matrix, budgets_actifs)
                        if profit > meilleur_profit: 
                            meilleur_profit, meilleure_allocation, meilleur_combo, meilleure_matrice = profit, allocations, combo, odds_matrix

                    st.session_state['resultats_optimisation'] = {
                        'profit': meilleur_profit,
                        'allocations': meilleure_allocation,
                        'combo': meilleur_combo,
                        'matrice': meilleure_matrice,
                        'budgets': budgets_actifs,
                        'total_utilise': sum(budgets_actifs.values())
                    }

    # --- AFFICHAGE DES RÉSULTATS (PERSISTANT) ---
    if 'resultats_optimisation' in st.session_state:
        res = st.session_state['resultats_optimisation']
        
        st.markdown("---")
        c1, c2, c3, c4 = st.columns(4)
        c1.success(f"**{res['profit']:.2f} €**\n\nCash net")
        c2.info(f"**{(res['profit'] / res['total_utilise']) * 100:.2f} %**\n\nConversion")
        
        nb_tickets = sum(1 for allocs in res['allocations'].values() for mise in allocs if mise >= 0.10)
        c3.metric("Tickets", nb_tickets)
        c4.metric("Dépense", f"{res['total_utilise']:.2f} €")

        st.markdown("### 📊 Récapitulatif des cotes (Légende)")
        cols = st.columns(nb_matchs)
        
        # Liste des couleurs attribuées à chaque match
        COULEURS_MATCHS = ["🔵", "🟢", "🟠"]
        
        for i, match in enumerate(res['combo']):
            with cols[i]:
                # On ajoute la pastille de couleur devant le nom du match dans le récapitulatif
                st.markdown(f"**{COULEURS_MATCHS[i]} Match {i+1}**\n\n**{match['Home']} - {match['Away']}**")
                st.dataframe(pd.DataFrame([{"Bookmaker": b, "1": f"{match['cotes'][b][0]:.2f}", "N": f"{match['cotes'][b][1]:.2f}", "2": f"{match['cotes'][b][2]:.2f}"} for b in res['budgets'].keys()]), use_container_width=True, hide_index=True)

        st.markdown("### 📋 Détail des tickets à placer")
        outcomes_indices = list(itertools.product([0, 1, 2], repeat=nb_matchs))
        
        # Fonction pour créer le nom de l'issue avec la pastille de couleur du match correspondant
        def nom_issue_couleur(match, issue_idx, match_idx):
            couleur = COULEURS_MATCHS[match_idx]
            resultat_texte = match["Home"] if issue_idx == 0 else "Nul" if issue_idx == 1 else match["Away"]
            return f"{couleur} {resultat_texte}"

        for b_name, mises in res['allocations'].items():
            tickets = []
            for i, mise in enumerate(mises):
                if mise >= 0.10:
                    # On construit le combiné avec les pastilles de couleur
                    combine = "  x  ".join([f"{nom_issue_couleur(res['combo'][m_idx], out, m_idx)} ({res['combo'][m_idx]['cotes'][b_name][out]:.2f})" for m_idx, out in enumerate(outcomes_indices[i])])
                    cote = res['matrice'][b_name][i]
                    gain_net = mise * (cote - 1)
                    
                    tickets.append({
                        "✅ Fait": False,
                        "COMBINÉ": combine, 
                        "COTE": f"{cote:.2f}", 
                        "MISE": f"{mise:.2f} €", 
                        "GAIN NET": f"{gain_net:.2f} €"
                    })
                    
            if tickets:
                with st.expander(f"🔴 Tickets sur {b_name}", expanded=True):
                    df_tickets = pd.DataFrame(tickets)
                    
                    st.data_editor(
                        df_tickets,
                        column_config={
                            "✅ Fait": st.column_config.CheckboxColumn(
                                "✅ Fait",
                                help="Cochez une fois le ticket placé sur le bookmaker",
                                default=False,
                            )
                        },
                        disabled=["COMBINÉ", "COTE", "MISE", "GAIN NET"],
                        hide_index=True,
                        use_container_width=True,
                        key=f"editor_{b_name}"
                    )
