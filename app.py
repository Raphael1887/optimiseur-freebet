import streamlit as st
import httpx
import itertools
import pandas as pd
import datetime
import numpy as np
from scipy.optimize import linprog
from thefuzz import fuzz

# --- CONFIGURATION API ET JSONBIN ---
try:
    api_keys_str = st.secrets["ODDS_API_KEYS"]
    API_KEYS = [k.strip() for k in api_keys_str.split(",")]
except:
    API_KEYS = ["CLE_SECOURS_1"] 

JSONBIN_ID = "6abe7d9cac6210605a09801d"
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
    "PMU Sport": "pmu_fr",
    "Bet365 (Local)": "bet365_maison"
}

# --- FONCTIONS UTILISATEURS ---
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

        # 2. Extraction JSONBin (Bet365 Local)
        try:
            url_bin = f"https://api.jsonbin.io/v3/b/{JSONBIN_ID}/latest"
            resp_bin = client.get(url_bin, headers={"X-Master-Key": JSONBIN_KEY})
            if resp_bin.status_code == 200:
                bet365_data = resp_bin.json().get('record', [])
                matchs_b365_structures = []
                for item in bet365_data:
                    try:
                        parts = item["Match"].split("-")
                        if len(parts) == 2:
                            home, away = parts[0].strip(), parts[1].strip()
                            match_api_format = {
                                "home_team": home,
                                "away_team": away,
                                "commence_time": "Scraping Local",
                                "bookmakers": [{
                                    "key": "bet365_maison",
                                    "markets": [{
                                        "key": "h2h",
                                        "outcomes": [
                                            {"name": home, "price": item["1"]},
                                            {"name": "Draw", "price": item["N"]},
                                            {"name": away, "price": item["2"]}
                                        ]
                                    }]
                                }]
                            }
                            matchs_b365_structures.append(("soccer_epl", match_api_format))
                    except: pass
                tous_les_matchs.extend(matchs_b365_structures)
        except Exception as e:
            print(f"Erreur chargement JSONBin : {e}")

    return tous_les_matchs, api_error

# 🚨 NOUVEAU MOTEUR MATHÉMATIQUE (Gère la déduction du Cash)
def optimize_allocation(odds_matrix, budgets):
    bookies = list(budgets.keys())
    B, O = len(bookies), len(odds_matrix[bookies[0]])
    c = np.zeros(B * O + 1)
    c[-1] = -1
    A_ub = np.zeros((O, B * O + 1))
    b_ub = np.zeros(O)

    for i in range(O):
        for k, b_name in enumerate(bookies):
            is_cash = "[CASH]" in b_name
            for j in range(O):
                idx = k * O + j
                if j == i:
                    # Si c'est l'issue gagnante, le bénéfice est (Cote - 1)
                    A_ub[i, idx] = -(odds_matrix[b_name][i] - 1)
                else:
                    # Si c'est une issue perdante :
                    # Un Freebet perdant coûte 0. Du Cash perdant te coûte ta mise (-1).
                    if is_cash:
                        A_ub[i, idx] = 1 
                    else:
                        A_ub[i, idx] = 0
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

    return res.x[-1], {b_name: res.x[k * O : (k + 1) * O] for k, b_name in enumerate(bookies)}

# --- INTERFACE UTILISATEUR ---
st.set_page_config(page_title="Optimiseur Freebets", page_icon="⚽", layout="wide")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Choisis ton module :", [
    "🔍 Page 1 : Mono-Bookmaker", 
    "🧠 Page 2 : Répartition Multi-Bookmakers",
    "✍️ Page 3 : Saisie Manuelle"
])

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Rafraîchir toutes les cotes API"):
    fetch_all_odds.clear()
    for key in ['resultats_optimisation', 'resultats_optimisation_p3']:
        if key in st.session_state: del st.session_state[key]
    st.sidebar.success("Cache vidé !")

raw_data, api_error = fetch_all_odds()
COULEURS_MATCHS = ["🔵", "🟢", "🟠"]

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
                        try:
                            c1 = next((o["price"] for o in h2h["outcomes"] if o["name"].strip().lower() == h.strip().lower()), h2h["outcomes"][0]["price"])
                            cN = next((o["price"] for o in h2h["outcomes"] if o["name"].strip().lower() in ["draw", "nul"]), h2h["outcomes"][1]["price"])
                            c2 = next((o["price"] for o in h2h["outcomes"] if o["name"].strip().lower() == a.strip().lower()), h2h["outcomes"][2]["price"])
                            cotes = [c1, cN, c2]
                            dt_str = match.get('commence_time', '')
                            try: dt_str = pd.to_datetime(dt_str).tz_convert('Europe/Paris').strftime('%d/%m/%Y %H:%M') if "Scraping" not in dt_str else dt_str
                            except: pass
                            matchs_bookie.append({"Championnat": CHAMPIONNATS_FR.get(sport, "Global / Local"), "Date": dt_str, "Home": h, "Away": a, "cotes": cotes, "TRJ": calculer_trj(cotes)})
                        except: pass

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
    st.title("Conversion de Freebets (Mode Avancé)")
    
    st.subheader("🎁 1. Tes Freebets à convertir")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        use_winamax = st.checkbox("Winamax", value=False)
        solde_winamax = st.number_input("Montant (€)", value=100.0, step=10.0, key="ws") if use_winamax else 0
    with col2:
        use_betclic = st.checkbox("Betclic", value=True)
        solde_betclic = st.number_input("Montant (€)", value=100.0, step=10.0, key="bs") if use_betclic else 0
    with col3:
        use_unibet = st.checkbox("Unibet", value=False)
        solde_unibet = st.number_input("Montant (€)", value=100.0, step=10.0, key="us") if use_unibet else 0
    with col4:
        use_pmu = st.checkbox("PMU Sport", value=False)
        solde_pmu = st.number_input("Montant (€)", value=100.0, step=10.0, key="ps") if use_pmu else 0
    with col5:
        use_b365 = st.checkbox("Bet365 (Local)", value=False)
        solde_b365 = st.number_input("Montant (€)", value=100.0, step=10.0, key="b3s") if use_b365 else 0

    budgets_freebets = {k: v for k, v in zip(["Winamax", "Betclic", "Unibet", "PMU Sport", "Bet365 (Local)"], 
                                           [solde_winamax, solde_betclic, solde_unibet, solde_pmu, solde_b365]) if v > 0}
    
    st.markdown("---")
    st.subheader("🛡️ 2. Mode Safe (Couverture en Cash)")
    st.info("Sélectionne le bookmaker où se trouve ton argent réel. L'algorithme déduira automatiquement cette somme du profit final pour te donner ton VRAI bénéfice net.")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        cash_bookie = st.selectbox("Bookmaker de couverture :", ["Aucun (Freebets uniquement)"] + list(BOOKMAKERS.keys()), index=5)
    with col_c2:
        if cash_bookie != "Aucun (Freebets uniquement)":
            cash_solde = st.number_input("Bankroll Cash disponible (€)", value=500.0, step=50.0, help="Ceci est un plafond, l'algorithme n'utilisera que le minimum syndical.")
        else:
            cash_solde = 0
            
    budgets_cash = {f"{cash_bookie} [CASH]": cash_solde} if cash_bookie != "Aucun (Freebets uniquement)" and cash_solde > 0 else {}
    budgets_actifs = {**budgets_freebets, **budgets_cash}

    st.markdown("---")
    nb_matchs = st.radio("Nombre de matchs à combiner", [2, 3], horizontal=True, format_func=lambda x: f"{x} matchs")

    col_btn, col_opt = st.columns([1, 2])
    with col_btn:
        calc_btn = st.button("Calculer la conversion", type="primary")
    with col_opt:
        meilleur_taux_opt = st.checkbox("✅ Meilleur taux possible", value=False, help="Cherche le pourcentage le plus élevé quitte à ignorer un des Freebets.")

    if calc_btn:
        if not budgets_freebets: st.error("Sélectionne au moins un bookmaker de Freebets avec solde > 0.")
        else:
            with st.spinner("Fusion des cotes et sécurisation du portefeuille Cash..."):
                tous_les_matchs_bruts = []

                for sport, match in raw_data:
                    dt_str = match.get('commence_time', '')
                    try: dt_str = pd.to_datetime(dt_str).tz_convert('Europe/Paris').strftime('%d/%m %H:%M') if "Scraping" not in dt_str else "N/A"
                    except: dt_str = "N/A"

                    h, a = match['home_team'], match['away_team']
                    
                    # On liste tous les bookmakers dont on a besoin (Freebets + Cash)
                    bookies_needed = set(budgets_freebets.keys())
                    if cash_bookie != "Aucun (Freebets uniquement)": bookies_needed.add(cash_bookie)
                    
                    for b in match.get("bookmakers", []):
                        b_key = b["key"].lower()
                        b_name = "Winamax" if b_key == "winamax_fr" else \
                                 "Betclic" if b_key == "betclic_fr" else \
                                 "Unibet" if b_key == "unibet_fr" else \
                                 "PMU Sport" if b_key == "pmu_fr" else \
                                 "Bet365 (Local)" if b_key == "bet365_maison" else None
                        
                        if b_name and b_name in bookies_needed:
                            h2h = next((m for m in b["markets"] if m["key"] == "h2h"), None)
                            if h2h and len(h2h["outcomes"]) == 3:
                                try:
                                    c1 = next(o["price"] for o in h2h["outcomes"] if o["name"].strip().lower() == h.strip().lower())
                                    cN = next(o["price"] for o in h2h["outcomes"] if o["name"].strip().lower() in ["draw", "nul"])
                                    c2 = next(o["price"] for o in h2h["outcomes"] if o["name"].strip().lower() == a.strip().lower())
                                    
                                    tous_les_matchs_bruts.append({
                                        "home": h.strip().lower(), "away": a.strip().lower(),
                                        "original_home": h, "original_away": a,
                                        "bookmaker": b_name, "cotes": [c1, cN, c2],
                                        "champ": CHAMPIONNATS_FR.get(sport, "Global / Local"), "date": dt_str
                                    })
                                except: pass

                matchs_fusionnes = []
                for m in tous_les_matchs_bruts:
                    trouve = False
                    for mf in matchs_fusionnes:
                        if fuzz.ratio(m["home"], mf["home"]) > 55 and fuzz.ratio(m["away"], mf["away"]) > 55:
                            mf["cotes"][m["bookmaker"]] = m["cotes"]
                            trouve = True
                            break
                    if not trouve:
                        matchs_fusionnes.append({
                            "Home": m["original_home"], "Away": m["original_away"],
                            "Date": m["date"], "Championnat": m["champ"],
                            "home": m["home"], "away": m["away"],
                            "cotes": {m["bookmaker"]: m["cotes"]}
                        })

                # Filtrage souple pour laisser l'algorithme croiser Freebets et Cash
                matchs_valides = [m for m in matchs_fusionnes if len(m["cotes"]) >= 1]
                matchs_valides = sorted(matchs_valides, key=lambda x: np.mean([calculer_trj(c) for c in x["cotes"].values()]), reverse=True)
                
                if len(matchs_valides) < nb_matchs: 
                    st.error("⚠ Pas assez de matchs disponibles.")
                else:
                    meilleur_profit, meilleur_taux_val = 0, 0
                    meilleure_allocation, meilleur_combo, meilleure_matrice, meilleur_budget = {}, None, {}, {}
                    
                    if meilleur_taux_opt:
                        fb_keys = list(budgets_freebets.keys())
                        cash_keys = list(budgets_cash.keys())
                        sous_ensembles = []
                        for r in range(1, len(fb_keys)+1):
                            for s in itertools.combinations(fb_keys, r):
                                sous_ensembles.append(list(s) + cash_keys)
                    else:
                        sous_ensembles = [list(budgets_actifs.keys())]

                    for combo in itertools.combinations(matchs_valides[:15], nb_matchs):
                        for subset in sous_ensembles:
                            current_budgets = {k: budgets_actifs[k] for k in subset}
                            
                            # Astuce : On retire le tag "[CASH]" pour aller chercher la bonne cote dans le dictionnaire
                            odds_matrix = {b: [np.prod([combo[m_idx]["cotes"].get(b.replace(" [CASH]", ""), [1.01, 1.01, 1.01])[out] for m_idx, out in enumerate(outcomes)]) for outcomes in itertools.product([0, 1, 2], repeat=nb_matchs)] for b in current_budgets.keys()}
                            
                            profit, allocations = optimize_allocation(odds_matrix, current_budgets)
                            
                            if profit > 0:
                                fb_used = sum(sum(allocs) for b, allocs in allocations.items() if "[CASH]" not in b)
                                taux = profit / fb_used if fb_used > 0 else 0
                                
                                if meilleur_taux_opt:
                                    if taux > meilleur_taux_val:
                                        meilleur_taux_val, meilleur_profit = taux, profit
                                        meilleure_allocation, meilleur_combo, meilleure_matrice, meilleur_budget = allocations, combo, odds_matrix, current_budgets
                                else:
                                    if profit > meilleur_profit:
                                        meilleur_profit, meilleur_taux_val = profit, taux
                                        meilleure_allocation, meilleur_combo, meilleure_matrice, meilleur_budget = allocations, combo, odds_matrix, current_budgets

                    if meilleur_combo is not None:
                        st.session_state['resultats_optimisation'] = {
                            'profit': meilleur_profit, 'allocations': meilleure_allocation,
                            'combo': meilleur_combo, 'matrice': meilleure_matrice, 'budgets': meilleur_budget
                        }
                    else:
                        st.error("❌ Aucune conversion rentable trouvée.")

    # AFFICHAGE DES RÉSULTATS
    if 'resultats_optimisation' in st.session_state:
        res = st.session_state['resultats_optimisation']
        st.markdown("---")
        
        # Calculs réels pour l'affichage
        total_fb_mises = sum(sum(m for m in allocs if m >= 0.10) for b, allocs in res['allocations'].items() if "[CASH]" not in b)
        total_cash_immobilise = sum(sum(m for m in allocs if m >= 0.10) for b, allocs in res['allocations'].items() if "[CASH]" in b)
        taux_reel = (res['profit'] / total_fb_mises * 100) if total_fb_mises > 0 else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.success(f"**{res['profit']:.2f} €**\n\nBénéfice Net Cash")
        c2.info(f"**{taux_reel:.2f} %**\n\nTaux Conversion")
        c3.metric("Freebets Utilisés", f"{total_fb_mises:.2f} €")
        c4.metric("Cash Immobilisé", f"{total_cash_immobilise:.2f} €")

        st.markdown("### 📊 Récapitulatif des cotes (Mode Croisé)")
        cols = st.columns(nb_matchs)
        for i, match in enumerate(res['combo']):
            with cols[i]:
                st.markdown(f"**{COULEURS_MATCHS[i]} Match {i+1}**\n\n**{match['Home']} - {match['Away']}**")
                lignes_recap = []
                for b in set([k.replace(" [CASH]", "") for k in res['budgets'].keys()]):
                    cotes_b = match['cotes'].get(b, ["N/A", "N/A", "N/A"])
                    c1_val = f"{cotes_b[0]:.2f}" if isinstance(cotes_b[0], float) else cotes_b[0]
                    cN_val = f"{cotes_b[1]:.2f}" if isinstance(cotes_b[1], float) else cotes_b[1]
                    c2_val = f"{cotes_b[2]:.2f}" if isinstance(cotes_b[2], float) else cotes_b[2]
                    lignes_recap.append({"Bookmaker": b, "1": c1_val, "N": cN_val, "2": c2_val})
                st.dataframe(pd.DataFrame(lignes_recap), use_container_width=True, hide_index=True)

        st.markdown("### 📋 Détail des tickets à placer")
        outcomes_indices = list(itertools.product([0, 1, 2], repeat=nb_matchs))
        nom_i = lambda m, i, idx: f"{COULEURS_MATCHS[idx]} {m['Home'] if i == 0 else 'Nul' if i == 1 else m['Away']}"

        for b_name_brut, mises in res['allocations'].items():
            b_name = b_name_brut.replace(" [CASH]", "")
            is_cash = "[CASH]" in b_name_brut
            label_type = "💶 CASH" if is_cash else "🎁 FREEBET"
            
            tickets = []
            for i, mise in enumerate(mises):
                if mise >= 0.10:
                    cotes_comb_str = []
                    for m_idx, out in enumerate(outcomes_indices[i]):
                        cotes_match = res['combo'][m_idx]['cotes'].get(b_name)
                        if cotes_match: cotes_comb_str.append(f"{nom_i(res['combo'][m_idx], out, m_idx)} ({cotes_match[out]:.2f})")
                        else: cotes_comb_str.append(f"{nom_i(res['combo'][m_idx], out, m_idx)} (N/A)")
                    
                    combine_str = "  x  ".join(cotes_comb_str)
                    cote = res['matrice'][b_name_brut][i]
                    
                    tickets.append({
                        "✅ Fait": False, "COMBINÉ": combine_str, "COTE": f"{cote:.2f}", 
                        "MISE": f"{mise:.2f} €", "TYPE": label_type
                    })
            if tickets:
                with st.expander(f"🔴 Tickets sur {b_name} ({label_type})", expanded=True):
                    st.data_editor(pd.DataFrame(tickets), column_config={"✅ Fait": st.column_config.CheckboxColumn("✅ Fait", default=False)}, disabled=["COMBINÉ", "COTE", "MISE", "TYPE"], hide_index=True, use_container_width=True, key=f"ed_{b_name_brut}")

# ==========================================
# PAGE 3 : SAISIE MANUELLE
# ==========================================
elif page == "✍️ Page 3 : Saisie Manuelle":
    st.title("Conversion (Saisie Manuelle)")
    st.info("💡 Idéal pour les matchs introuvables sur l'API, les boosts de cotes, ou en déplacement.")
    
    st.subheader("🎁 1. Tes Freebets à convertir")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        use_w_m = st.checkbox("Winamax", value=False, key="um_w")
        solde_w_m = st.number_input("Montant (€)", value=100.0, step=10.0, key="sm_w") if use_w_m else 0
    with col2:
        use_b_m = st.checkbox("Betclic", value=True, key="um_b")
        solde_b_m = st.number_input("Montant (€)", value=100.0, step=10.0, key="sm_b") if use_b_m else 0
    with col3:
        use_u_m = st.checkbox("Unibet", value=False, key="um_u")
        solde_u_m = st.number_input("Montant (€)", value=100.0, step=10.0, key="sm_u") if use_u_m else 0
    with col4:
        use_p_m = st.checkbox("PMU Sport", value=False, key="um_p")
        solde_p_m = st.number_input("Montant (€)", value=100.0, step=10.0, key="sm_p") if use_p_m else 0
    with col5:
        use_b3_m = st.checkbox("Bet365", value=False, key="um_b3")
        solde_b3_m = st.number_input("Montant (€)", value=100.0, step=10.0, key="sm_b3") if use_b3_m else 0

    budgets_freebets_m = {k: v for k, v in zip(["Winamax", "Betclic", "Unibet", "PMU Sport", "Bet365"], 
                                            [solde_w_m, solde_b_m, solde_u_m, solde_p_m, solde_b3_m]) if v > 0}
                                            
    st.markdown("---")
    st.subheader("🛡️ 2. Mode Safe (Couverture en Cash)")
    col_c1_m, col_c2_m = st.columns(2)
    with col_c1_m:
        cash_bookie_m = st.selectbox("Bookmaker de couverture :", ["Aucun (Freebets uniquement)"] + list(BOOKMAKERS.keys()), index=5, key="cash_b_m")
    with col_c2_m:
        if cash_bookie_m != "Aucun (Freebets uniquement)":
            cash_solde_m = st.number_input("Bankroll Cash disponible (€)", value=500.0, step=50.0, key="cash_s_m")
        else:
            cash_solde_m = 0
            
    budgets_cash_m = {f"{cash_bookie_m} [CASH]": cash_solde_m} if cash_bookie_m != "Aucun (Freebets uniquement)" and cash_solde_m > 0 else {}
    budgets_manuels = {**budgets_freebets_m, **budgets_cash_m}

    st.markdown("---")
    nb_matchs_manuels = st.radio("Nombre de matchs à saisir", [2, 3], horizontal=True, format_func=lambda x: f"{x} matchs")
    
    if len(budgets_freebets_m) == 0: st.warning("Veuillez sélectionner au moins un Freebet.")
    else:
        matchs_saisis = []
        
        bookies_needed_m = set(budgets_freebets_m.keys())
        if cash_bookie_m != "Aucun (Freebets uniquement)": bookies_needed_m.add(cash_bookie_m)
                    
        for i in range(nb_matchs_manuels):
            with st.expander(f"{COULEURS_MATCHS[i]} Configurer le Match {i+1}", expanded=True):
                c_eq1, c_eq2 = st.columns(2)
                home = c_eq1.text_input("Équipe 1", f"Équipe A", key=f"h_m_{i}")
                away = c_eq2.text_input("Équipe 2", f"Équipe B", key=f"a_m_{i}")
                
                cotes_bookies_m = {}
                st.markdown("---")
                for b_name in bookies_needed_m:
                    st.markdown(f"**Cotes sur {b_name}**")
                    c1, c2, c3 = st.columns(3)
                    v1 = c1.number_input("Victoire 1", value=2.00, min_value=1.01, step=0.01, format="%.2f", key=f"c1_{b_name}_{i}")
                    vN = c2.number_input("Nul", value=3.00, min_value=1.01, step=0.01, format="%.2f", key=f"cN_{b_name}_{i}")
                    v2 = c3.number_input("Victoire 2", value=3.00, min_value=1.01, step=0.01, format="%.2f", key=f"c2_{b_name}_{i}")
                    cotes_bookies_m[b_name] = [v1, vN, v2]
                
                matchs_saisis.append({"Home": home, "Away": away, "Date": "Manuel", "Championnat": "Manuel", "cotes": cotes_bookies_m})

        col_btn_m, col_opt_m = st.columns([1, 2])
        with col_btn_m:
            calc_btn_m = st.button("Calculer la conversion", type="primary")
        with col_opt_m:
            meilleur_taux_opt_m = st.checkbox("✅ Meilleur taux possible", value=False, key="mt_m")

        if calc_btn_m:
            with st.spinner("Optimisation en cours..."):
                meilleur_profit_m, meilleur_taux_val_m = 0, 0
                meilleure_allocation_m, meilleure_matrice_m, meilleur_budget_m = {}, {}, {}
                
                if meilleur_taux_opt_m:
                    fb_keys_m = list(budgets_freebets_m.keys())
                    cash_keys_m = list(budgets_cash_m.keys())
                    sous_ensembles_m = []
                    for r in range(1, len(fb_keys_m)+1):
                        for s in itertools.combinations(fb_keys_m, r):
                            sous_ensembles_m.append(list(s) + cash_keys_m)
                else:
                    sous_ensembles_m = [list(budgets_manuels.keys())]

                for subset in sous_ensembles_m:
                    current_budgets_m = {k: budgets_manuels[k] for k in subset}
                    odds_matrix_m = {b: [np.prod([matchs_saisis[m_idx]["cotes"][b.replace(" [CASH]", "")][out] for m_idx, out in enumerate(outcomes)]) for outcomes in itertools.product([0, 1, 2], repeat=nb_matchs_manuels)] for b in current_budgets_m.keys()}
                    
                    profit_m, allocations_m = optimize_allocation(odds_matrix_m, current_budgets_m)
                    
                    if profit_m > 0:
                        fb_used_m = sum(sum(allocs) for b, allocs in allocations_m.items() if "[CASH]" not in b)
                        taux_m = profit_m / fb_used_m if fb_used_m > 0 else 0
                        
                        if meilleur_taux_opt_m:
                            if taux_m > meilleur_taux_val_m:
                                meilleur_taux_val_m, meilleur_profit_m = taux_m, profit_m
                                meilleure_allocation_m, meilleure_matrice_m, meilleur_budget_m = allocations_m, odds_matrix_m, current_budgets_m
                        else:
                            if profit_m > meilleur_profit_m:
                                meilleur_profit_m, meilleur_taux_val_m = profit_m, taux_m
                                meilleure_allocation_m, meilleure_matrice_m, meilleur_budget_m = allocations_m, odds_matrix_m, current_budgets_m
                
                if meilleur_profit_m > 0:
                    st.session_state['resultats_optimisation_p3'] = {
                        'profit': meilleur_profit_m, 'allocations': meilleure_allocation_m, 'combo': matchs_saisis, 
                        'matrice': meilleure_matrice_m, 'budgets': meilleur_budget_m
                    }
                else:
                    st.error("❌ Impossible de trouver une conversion rentable.")

    if 'resultats_optimisation_p3' in st.session_state:
        res_m = st.session_state['resultats_optimisation_p3']
        st.markdown("---")
        
        total_fb_mises_m = sum(sum(m for m in allocs if m >= 0.10) for b, allocs in res_m['allocations'].items() if "[CASH]" not in b)
        total_cash_immobilise_m = sum(sum(m for m in allocs if m >= 0.10) for b, allocs in res_m['allocations'].items() if "[CASH]" in b)
        taux_reel_m = (res_m['profit'] / total_fb_mises_m * 100) if total_fb_mises_m > 0 else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.success(f"**{res_m['profit']:.2f} €**\n\nBénéfice Net Cash")
        c2.info(f"**{taux_reel_m:.2f} %**\n\nTaux Conversion")
        c3.metric("Freebets Utilisés", f"{total_fb_mises_m:.2f} €")
        c4.metric("Cash Immobilisé", f"{total_cash_immobilise_m:.2f} €")

        outcomes_indices_m = list(itertools.product([0, 1, 2], repeat=nb_matchs_manuels))
        nom_i_m = lambda m, i, idx: f"{COULEURS_MATCHS[idx]} {m['Home'] if i == 0 else 'Nul' if i == 1 else m['Away']}"

        for b_name_brut, mises in res_m['allocations'].items():
            b_name = b_name_brut.replace(" [CASH]", "")
            is_cash = "[CASH]" in b_name_brut
            label_type = "💶 CASH" if is_cash else "🎁 FREEBET"
            
            tickets_m = []
            for i, mise in enumerate(mises):
                if mise >= 0.10:
                    tickets_m.append({
                        "✅ Fait": False,
                        "COMBINÉ": "  x  ".join([f"{nom_i_m(res_m['combo'][m_idx], out, m_idx)} ({res_m['combo'][m_idx]['cotes'][b_name][out]:.2f})" for m_idx, out in enumerate(outcomes_indices_m[i])]), 
                        "COTE": f"{res_m['matrice'][b_name_brut][i]:.2f}", "MISE": f"{mise:.2f} €", "TYPE": label_type
                    })
            if tickets_m:
                with st.expander(f"🔴 Tickets sur {b_name} ({label_type})", expanded=True):
                    st.data_editor(pd.DataFrame(tickets_m), column_config={"✅ Fait": st.column_config.CheckboxColumn("✅ Fait", default=False)}, disabled=["COMBINÉ", "COTE", "MISE", "TYPE"], hide_index=True, use_container_width=True, key=f"ed_m_{b_name_brut}")
