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

# 🚨 MOTEUR MATHÉMATIQUE (Gère la déduction du Cash ET LE VERROUILLAGE DES MISES)
def optimize_allocation(odds_matrix, budgets, locked_mises=None):
    if locked_mises is None: locked_mises = {}
    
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
                    A_ub[i, idx] = -(odds_matrix[b_name][i] - 1)
                else:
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
    
    bounds = []
    for k, b_name in enumerate(bookies):
        for j in range(O):
            if b_name in locked_mises and j in locked_mises[b_name]:
                val = locked_mises[b_name][j]
                bounds.append((val, val)) 
            else:
                bounds.append((0, None))
    bounds.append((0, None))

    res = linprog(c, A_ub=A_ub_total, b_ub=b_ub_total, bounds=bounds, method='highs')
    if not res.success: return 0, {}

    return res.x[-1], {b_name: res.x[k * O : (k + 1) * O] for k, b_name in enumerate(bookies)}

# 🔄 CALLBACK ANTI-CHUTE 
def on_ticket_change(page_key, b_name_brut):
    ed_key = f"ed_{page_key}_{b_name_brut}"
    edits = st.session_state[ed_key]["edited_rows"]
    res_key = f'resultats_optimisation_{page_key}'
    if res_key not in st.session_state: return
    res = st.session_state[res_key]
    
    need_recalc = False
    for row_idx_str, changes in edits.items():
        row_idx = int(row_idx_str)
        true_idx = res['tickets'][b_name_brut][row_idx]["id"]
        
        if "COTE" in changes:
            res['matrice'][b_name_brut][true_idx] = changes["COTE"]
            res['tickets'][b_name_brut][row_idx]["COTE"] = changes["COTE"]
            need_recalc = True
            
        if "✅ Fait" in changes:
            res['tickets'][b_name_brut][row_idx]["✅ Fait"] = changes["✅ Fait"]
            need_recalc = True 
    
    if need_recalc:
        locked_mises = {}
        for bk, t_list in res['tickets'].items():
            locked_mises[bk] = {}
            for t in t_list:
                if t["✅ Fait"]:
                    locked_mises[bk][t["id"]] = t["MISE"] 
                    
        profit, allocations = optimize_allocation(res['matrice'], res['budgets'], locked_mises)
        
        if profit > 0:
            res['profit'] = profit
            res['allocations'] = allocations
            for bk, t_list in res['tickets'].items():
                for t in t_list:
                    if not t["✅ Fait"]: 
                        t["MISE"] = allocations[bk][t["id"]]
            st.session_state[res_key] = res
        else:
            st.toast("❌ Recalcul impossible : Le cash ou les freebets restants ne suffisent pas à compenser cette chute de cote.", icon="⚠️")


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
    for key in ['resultats_optimisation_p2', 'resultats_optimisation_p3']:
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
                            matchs_bookie.append({"Championnat": CHAMPIONNATS_FR.get(sport, "Global / Local"), "Date": match.get('commence_time', ''), "Home": h, "Away": a, "cotes": [c1, cN, c2], "TRJ": calculer_trj([c1, cN, c2])})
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
                st.metric("Taux estimé", f"{meilleur_taux * 100:.2f} %".replace(".", ","))
                lignes = [{"Match": f"{m['Home']} - {m['Away']}", "1": m["cotes"][0], "N": m["cotes"][1], "2": m["cotes"][2]} for m in meilleure_combo]
                st.dataframe(pd.DataFrame(lignes), use_container_width=True, hide_index=True)
            else: st.error("Pas assez de matchs.")
        else: st.warning("Aucun match trouvé.")

# ==========================================
# PAGE 2 : MULTI-BOOKMAKERS
# ==========================================
elif page == "🧠 Page 2 : Répartition Multi-Bookmakers":
    st.title("Conversion de Freebets (Mode Avancé)")
    
    st.subheader("🎁 1. Tes Freebets à convertir")
    c1, c2, c3, c4, c5 = st.columns(5)
    budgets_freebets = {}
    if c1.checkbox("Winamax", value=False): budgets_freebets["Winamax"] = c1.number_input("Montant (€)", value=100.0, step=10.0, key="ws")
    if c2.checkbox("Betclic", value=True): budgets_freebets["Betclic"] = c2.number_input("Montant (€)", value=100.0, step=10.0, key="bs")
    if c3.checkbox("Unibet", value=False): budgets_freebets["Unibet"] = c3.number_input("Montant (€)", value=100.0, step=10.0, key="us")
    if c4.checkbox("PMU Sport", value=False): budgets_freebets["PMU Sport"] = c4.number_input("Montant (€)", value=100.0, step=10.0, key="ps")
    if c5.checkbox("Bet365 (Local)", value=False): budgets_freebets["Bet365 (Local)"] = c5.number_input("Montant (€)", value=100.0, step=10.0, key="b3s")
    
    st.markdown("---")
    st.subheader("🛡️ 2. Mode Safe (Couverture en Cash)")
    col_c1, col_c2 = st.columns(2)
    cash_bookie = col_c1.selectbox("Bookmaker de couverture :", ["Aucun (Freebets uniquement)"] + list(BOOKMAKERS.keys()), index=5)
    cash_solde = col_c2.number_input("Bankroll Cash disponible (€)", value=500.0, step=50.0) if cash_bookie != "Aucun (Freebets uniquement)" else 0
    budgets_cash = {f"{cash_bookie} [CASH]": cash_solde} if cash_bookie != "Aucun (Freebets uniquement)" and cash_solde > 0 else {}
    budgets_actifs = {**budgets_freebets, **budgets_cash}

    st.markdown("---")
    nb_matchs = st.radio("Nombre de matchs à combiner", [2, 3], horizontal=True)

    col_btn, col_opt = st.columns([1, 2])
    meilleur_taux_opt = col_opt.checkbox("✅ Meilleur taux possible", value=False)
    
    if col_btn.button("Calculer la conversion", type="primary"):
        if not budgets_freebets: st.error("Sélectionne au moins un bookmaker de Freebets avec solde > 0.")
        else:
            with st.spinner("Fusion des cotes et sécurisation..."):
                tous_les_matchs_bruts = []
                bookies_needed = set(budgets_freebets.keys())
                if cash_bookie != "Aucun (Freebets uniquement)": bookies_needed.add(cash_bookie)
                
                for sport, match in raw_data:
                    h, a = match['home_team'], match['away_team']
                    for b in match.get("bookmakers", []):
                        b_name = next((name for name, key in BOOKMAKERS.items() if key == b["key"].lower()), None)
                        if b_name and b_name in bookies_needed:
                            h2h = next((m for m in b["markets"] if m["key"] == "h2h"), None)
                            if h2h and len(h2h["outcomes"]) == 3:
                                try:
                                    c1 = next(o["price"] for o in h2h["outcomes"] if o["name"].strip().lower() == h.strip().lower())
                                    cN = next(o["price"] for o in h2h["outcomes"] if o["name"].strip().lower() in ["draw", "nul"])
                                    c2 = next(o["price"] for o in h2h["outcomes"] if o["name"].strip().lower() == a.strip().lower())
                                    tous_les_matchs_bruts.append({"home": h.strip().lower(), "away": a.strip().lower(), "original_home": h, "original_away": a, "bookmaker": b_name, "cotes": [c1, cN, c2]})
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
                            "home": m["home"], "away": m["away"], 
                            "cotes": {m["bookmaker"]: m["cotes"]}
                        })

                matchs_valides = sorted([m for m in matchs_fusionnes if len(m["cotes"]) >= 1], key=lambda x: np.mean([calculer_trj(c) for c in x["cotes"].values()]), reverse=True)
                
                if len(matchs_valides) < nb_matchs: st.error("⚠ Pas assez de matchs disponibles.")
                else:
                    meilleur_profit, meilleur_taux_val = 0, 0
                    meilleure_allocation, meilleur_combo, meilleure_matrice, meilleur_budget = {}, None, {}, {}
                    
                    # LOGIQUE DE LISSAGE (Détecte le meilleur budget automatiquement)
                    sous_ensembles = []
                    if meilleur_taux_opt:
                        fb_keys = list(budgets_freebets.keys())
                        cash_keys = list(budgets_cash.keys())
                        for r in range(1, len(fb_keys)+1):
                            for s in itertools.combinations(fb_keys, r):
                                # Combinaison standard
                                b_orig = {k: budgets_actifs[k] for k in list(s) + cash_keys}
                                if b_orig not in sous_ensembles: sous_ensembles.append(b_orig)
                                # Combinaison lissée (aligne les gros budgets sur le plus petit pour optimiser le %)
                                if r > 1:
                                    min_fb = min(budgets_actifs[k] for k in s)
                                    b_lisse = {k: min_fb for k in s}
                                    for ck in cash_keys: b_lisse[ck] = budgets_actifs[ck]
                                    if b_lisse not in sous_ensembles: sous_ensembles.append(b_lisse)
                    else: 
                        sous_ensembles = [budgets_actifs]

                    for combo in itertools.combinations(matchs_valides[:15], nb_matchs):
                        for current_budgets in sous_ensembles:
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
                        tickets_dict = {}
                        outcomes_indices = list(itertools.product([0, 1, 2], repeat=nb_matchs))
                        nom_i = lambda m, i, idx: f"{COULEURS_MATCHS[idx]} {m['Home'] if i == 0 else 'Nul' if i == 1 else m['Away']}"
                        
                        for b_name_brut, mises in meilleure_allocation.items():
                            tickets_dict[b_name_brut] = []
                            is_cash = "[CASH]" in b_name_brut
                            
                            for i, mise in enumerate(mises):
                                if mise >= 0.10:
                                    cotes_comb_str = []
                                    for m_idx, out in enumerate(outcomes_indices[i]):
                                        cotes_match = meilleur_combo[m_idx]['cotes'].get(b_name_brut.replace(" [CASH]", ""))
                                        if cotes_match: cotes_comb_str.append(f"{nom_i(meilleur_combo[m_idx], out, m_idx)}")
                                        else: cotes_comb_str.append(f"N/A")
                                    
                                    tickets_dict[b_name_brut].append({
                                        "id": i, "✅ Fait": False, "COMBINÉ": " x ".join(cotes_comb_str),
                                        "COTE": float(meilleure_matrice[b_name_brut][i]), "MISE": float(mise),
                                        "TYPE": "💶 CASH" if is_cash else "🎁 FREEBET"
                                    })
                        st.session_state['resultats_optimisation_p2'] = {'profit': meilleur_profit, 'allocations': meilleure_allocation, 'combo': meilleur_combo, 'matrice': meilleure_matrice, 'budgets': meilleur_budget, 'tickets': tickets_dict}
                    else: st.error("❌ Aucune conversion rentable trouvée.")

    # AFFICHAGE DES RÉSULTATS (PAGE 2)
    if 'resultats_optimisation_p2' in st.session_state:
        res = st.session_state['resultats_optimisation_p2']
        st.markdown("---")
        
        total_fb_mises = sum(sum(m for m in allocs if m >= 0.10) for b, allocs in res['allocations'].items() if "[CASH]" not in b)
        total_cash_immo = sum(sum(m for m in allocs if m >= 0.10) for b, allocs in res['allocations'].items() if "[CASH]" in b)
        
        c1, c2, c3, c4 = st.columns(4)
        c1.success(f"**{res['profit']:.2f} €**\n\nBénéfice Net Cash")
        c2.info(f"**{(res['profit'] / total_fb_mises * 100) if total_fb_mises > 0 else 0:.2f} %**\n\nTaux Conversion")
        c3.metric("Freebets Utilisés", f"{total_fb_mises:.2f} €")
        c4.metric("Cash Immobilisé", f"{total_cash_immo:.2f} €")

        st.markdown("### 📋 Détail des tickets (Modifie la COTE en direct si elle chute)")

        for b_name_brut, t_list in res['tickets'].items():
            if not t_list: continue
            is_cash = "[CASH]" in b_name_brut
            
            with st.expander(f"🔴 Tickets sur {b_name_brut.replace(' [CASH]', '')} ({'💶 CASH' if is_cash else '🎁 FREEBET'})", expanded=True):
                st.data_editor(
                    pd.DataFrame(t_list),
                    column_config={
                        "id": None, "✅ Fait": st.column_config.CheckboxColumn("✅ Fait"),
                        "COTE": st.column_config.NumberColumn("COTE", format="%.2f", min_value=1.01),
                        "MISE": st.column_config.NumberColumn("MISE", format="%.2f €", disabled=True),
                        "COMBINÉ": st.column_config.TextColumn("COMBINÉ", disabled=True),
                        "TYPE": st.column_config.TextColumn("TYPE", disabled=True),
                    },
                    hide_index=True, use_container_width=True,
                    key=f"ed_p2_{b_name_brut}", on_change=on_ticket_change, args=("p2", b_name_brut)
                )

# ==========================================
# PAGE 3 : SAISIE MANUELLE
# ==========================================
elif page == "✍️ Page 3 : Saisie Manuelle":
    st.title("Conversion (Saisie Manuelle)")
    st.info("💡 Idéal pour les matchs introuvables sur l'API, les boosts de cotes, ou en déplacement.")
    
    st.subheader("🎁 1. Tes Freebets à convertir")
    c1, c2, c3, c4, c5 = st.columns(5)
    budgets_fb_m = {}
    if c1.checkbox("Winamax", value=False, key="uw"): budgets_fb_m["Winamax"] = c1.number_input("Montant (€)", value=100.0, step=10.0, key="mw")
    if c2.checkbox("Betclic", value=True, key="ub"): budgets_fb_m["Betclic"] = c2.number_input("Montant (€)", value=100.0, step=10.0, key="mb")
    if c3.checkbox("Unibet", value=False, key="uu"): budgets_fb_m["Unibet"] = c3.number_input("Montant (€)", value=100.0, step=10.0, key="mu")
    if c4.checkbox("PMU Sport", value=False, key="up"): budgets_fb_m["PMU Sport"] = c4.number_input("Montant (€)", value=100.0, step=10.0, key="mp")
    if c5.checkbox("Bet365", value=False, key="ub3"): budgets_fb_m["Bet365 (Local)"] = c5.number_input("Montant (€)", value=100.0, step=10.0, key="mb3")

    st.markdown("---")
    st.subheader("🛡️ 2. Mode Safe (Couverture en Cash)")
    col_c1, col_c2 = st.columns(2)
    cash_b_m = col_c1.selectbox("Bookmaker de couverture :", ["Aucun (Freebets uniquement)"] + list(BOOKMAKERS.keys()), index=5, key="cb")
    cash_s_m = col_c2.number_input("Bankroll Cash disponible (€)", value=500.0, step=50.0, key="cs") if cash_b_m != "Aucun (Freebets uniquement)" else 0
    budgets_cash_m = {f"{cash_b_m} [CASH]": cash_s_m} if cash_b_m != "Aucun (Freebets uniquement)" and cash_s_m > 0 else {}
    budgets_actifs_m = {**budgets_fb_m, **budgets_cash_m}

    st.markdown("---")
    nb_matchs_m = st.radio("Nombre de matchs à saisir", [2, 3], horizontal=True, key="nbm")
    
    if len(budgets_fb_m) == 0: st.warning("Veuillez sélectionner au moins un Freebet.")
    else:
        matchs_saisis = []
        bookies_needed_m = set(budgets_fb_m.keys())
        if cash_b_m != "Aucun (Freebets uniquement)": bookies_needed_m.add(cash_b_m)
                    
        for i in range(nb_matchs_m):
            with st.expander(f"{COULEURS_MATCHS[i]} Configurer le Match {i+1}", expanded=True):
                c_eq1, c_eq2 = st.columns(2)
                home = c_eq1.text_input("Équipe 1", f"Équipe A", key=f"h_m_{i}")
                away = c_eq2.text_input("Équipe 2", f"Équipe B", key=f"a_m_{i}")
                
                cotes_bookies_m = {}
                for b_name in bookies_needed_m:
                    st.markdown(f"**Cotes sur {b_name}**")
                    c1, c2, c3 = st.columns(3)
                    v1 = c1.number_input("Victoire 1", value=2.00, step=0.01, format="%.2f", key=f"c1_{b_name}_{i}")
                    vN = c2.number_input("Nul", value=3.00, step=0.01, format="%.2f", key=f"cN_{b_name}_{i}")
                    v2 = c3.number_input("Victoire 2", value=3.00, step=0.01, format="%.2f", key=f"c2_{b_name}_{i}")
                    cotes_bookies_m[b_name] = [v1, vN, v2]
                matchs_saisis.append({"Home": home, "Away": away, "cotes": cotes_bookies_m})

        col_btn_m, col_opt_m = st.columns([1, 2])
        meilleur_taux_opt_m = col_opt_m.checkbox("✅ Meilleur taux possible", value=False, key="optm")
        
        if col_btn_m.button("Calculer la conversion", type="primary"):
            with st.spinner("Optimisation en cours..."):
                meilleur_profit_m, meilleur_taux_val_m = 0, 0
                meilleure_alloc_m, meilleure_matrice_m, meilleur_budget_m = {}, {}, {}
                sous_ensembles_m = []
                
                if meilleur_taux_opt_m:
                    fb_keys_m = list(budgets_fb_m.keys())
                    cash_keys_m = list(budgets_cash_m.keys())
                    for r in range(1, len(fb_keys_m)+1):
                        for s in itertools.combinations(fb_keys_m, r):
                            b_orig = {k: budgets_actifs_m[k] for k in list(s) + cash_keys_m}
                            if b_orig not in sous_ensembles_m: sous_ensembles_m.append(b_orig)
                            if r > 1:
                                min_fb = min(budgets_actifs_m[k] for k in s)
                                b_lisse = {k: min_fb for k in s}
                                for ck in cash_keys_m: b_lisse[ck] = budgets_actifs_m[ck]
                                if b_lisse not in sous_ensembles_m: sous_ensembles_m.append(b_lisse)
                else: 
                    sous_ensembles_m = [budgets_actifs_m]

                for current_budgets in sous_ensembles_m:
                    odds_matrix = {b: [np.prod([matchs_saisis[m_idx]["cotes"][b.replace(" [CASH]", "")][out] for m_idx, out in enumerate(outcomes)]) for outcomes in itertools.product([0, 1, 2], repeat=nb_matchs_m)] for b in current_budgets.keys()}
                    profit, allocations = optimize_allocation(odds_matrix, current_budgets)
                    
                    if profit > 0:
                        fb_used = sum(sum(allocs) for b, allocs in allocations.items() if "[CASH]" not in b)
                        taux = profit / fb_used if fb_used > 0 else 0
                        
                        if meilleur_taux_opt_m:
                            if taux > meilleur_taux_val_m:
                                meilleur_taux_val_m, meilleur_profit_m = taux, profit
                                meilleure_alloc_m, meilleure_matrice_m, meilleur_budget_m = allocations, odds_matrix, current_budgets
                        else:
                            if profit > meilleur_profit_m:
                                meilleur_profit_m, meilleur_taux_val_m = profit, taux
                                meilleure_alloc_m, meilleure_matrice_m, meilleur_budget_m = allocations, odds_matrix, current_budgets
                
                if meilleur_profit_m > 0:
                    tickets_dict_m = {}
                    outcomes_indices = list(itertools.product([0, 1, 2], repeat=nb_matchs_m))
                    nom_i = lambda m, i, idx: f"{COULEURS_MATCHS[idx]} {m['Home'] if i == 0 else 'Nul' if i == 1 else m['Away']}"
                    
                    for b_name_brut, mises in meilleure_alloc_m.items():
                        tickets_dict_m[b_name_brut] = []
                        for i, mise in enumerate(mises):
                            if mise >= 0.10:
                                cotes_comb_str = [f"{nom_i(matchs_saisis[m_idx], out, m_idx)}" for m_idx, out in enumerate(outcomes_indices[i])]
                                tickets_dict_m[b_name_brut].append({
                                    "id": i, "✅ Fait": False, "COMBINÉ": " x ".join(cotes_comb_str),
                                    "COTE": float(meilleure_matrice_m[b_name_brut][i]), "MISE": float(mise),
                                    "TYPE": "💶 CASH" if "[CASH]" in b_name_brut else "🎁 FREEBET"
                                })
                    st.session_state['resultats_optimisation_p3'] = {'profit': meilleur_profit_m, 'allocations': meilleure_alloc_m, 'matrice': meilleure_matrice_m, 'budgets': meilleur_budget_m, 'tickets': tickets_dict_m}
                else: st.error("❌ Impossible de trouver une conversion rentable.")

    # AFFICHAGE DES RÉSULTATS (PAGE 3)
    if 'resultats_optimisation_p3' in st.session_state:
        res = st.session_state['resultats_optimisation_p3']
        st.markdown("---")
        
        total_fb_mises = sum(sum(m for m in allocs if m >= 0.10) for b, allocs in res['allocations'].items() if "[CASH]" not in b)
        total_cash_immo = sum(sum(m for m in allocs if m >= 0.10) for b, allocs in res['allocations'].items() if "[CASH]" in b)
        
        c1, c2, c3, c4 = st.columns(4)
        c1.success(f"**{res['profit']:.2f} €**\n\nBénéfice Net Cash")
        c2.info(f"**{(res['profit'] / total_fb_mises * 100) if total_fb_mises > 0 else 0:.2f} %**\n\nTaux Conversion")
        c3.metric("Freebets Utilisés", f"{total_fb_mises:.2f} €")
        c4.metric("Cash Immobilisé", f"{total_cash_immo:.2f} €")

        st.markdown("### 📋 Détail des tickets (Modifie la COTE en direct si elle chute)")

        for b_name_brut, t_list in res['tickets'].items():
            if not t_list: continue
            
            with st.expander(f"🔴 Tickets sur {b_name_brut.replace(' [CASH]', '')} ({'💶 CASH' if '[CASH]' in b_name_brut else '🎁 FREEBET'})", expanded=True):
                st.data_editor(
                    pd.DataFrame(t_list),
                    column_config={
                        "id": None, "✅ Fait": st.column_config.CheckboxColumn("✅ Fait"),
                        "COTE": st.column_config.NumberColumn("COTE", format="%.2f", min_value=1.01),
                        "MISE": st.column_config.NumberColumn("MISE", format="%.2f €", disabled=True),
                        "COMBINÉ": st.column_config.TextColumn("COMBINÉ", disabled=True), "TYPE": st.column_config.TextColumn("TYPE", disabled=True),
                    },
                    hide_index=True, use_container_width=True,
                    key=f"ed_p3_{b_name_brut}", on_change=on_ticket_change, args=("p3", b_name_brut)
                )
