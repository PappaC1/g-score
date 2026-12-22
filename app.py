import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Football Banker Predictor", page_icon="⚽", layout="wide")

ODDS_BASE = "https://api.the-odds-api.com/v4"
MAX_GOALS = 8

st.title("⚽ Football Banker & Correct Score Predictor")
st.caption("Personal-use match analysis using bookmaker odds or your own uploaded fixtures.")

with st.sidebar:
    st.header("Data source")
    source = st.radio("Choose input", ["The Odds API", "Upload my own CSV"])
    st.divider()
    st.caption("Predictions are estimates, not guarantees. Never stake money you cannot afford to lose.")

def poisson_probs(lam, max_goals=MAX_GOALS):
    vals = np.array([
        math.exp(-lam) * (lam ** k) / math.factorial(k)
        for k in range(max_goals + 1)
    ], dtype=float)
    # Put the small omitted tail into the last bucket.
    vals[-1] += max(0.0, 1.0 - vals.sum())
    return vals

def outcome_probs(home_lam, away_lam):
    hp = poisson_probs(home_lam)
    ap = poisson_probs(away_lam)
    matrix = np.outer(hp, ap)
    home = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    away = float(np.triu(matrix, 1).sum())
    total = home + draw + away
    return np.array([home, draw, away]) / total

def infer_expected_goals(p_home, p_draw, p_away):
    """Fit two Poisson scoring rates to the de-vigged 1X2 market probabilities."""
    target = np.array([p_home, p_draw, p_away])
    candidates = np.arange(0.25, 4.01, 0.05)
    best = (1.35, 1.05)
    best_error = float("inf")
    for h in candidates:
        for a in candidates:
            predicted = outcome_probs(float(h), float(a))
            error = float(np.square(predicted - target).sum())
            if error < best_error:
                best_error = error
                best = (float(h), float(a))
    return best

def analyse_match(home, away, odds_h, odds_d, odds_a):
    odds = np.array([odds_h, odds_d, odds_a], dtype=float)
    if np.any(~np.isfinite(odds)) or np.any(odds <= 1.0):
        raise ValueError(f"Invalid decimal odds for {home} vs {away}. All odds must be greater than 1.00.")
    raw = 1.0 / odds
    probs = raw / raw.sum()  # remove overround / bookmaker margin
    ph, pd_, pa = map(float, probs)
    lam_h, lam_a = infer_expected_goals(ph, pd_, pa)

    hp = poisson_probs(lam_h)
    ap = poisson_probs(lam_a)
    score_matrix = np.outer(hp, ap)
    score_options = []
    for h in range(MAX_GOALS + 1):
        for a in range(MAX_GOALS + 1):
            score_options.append((float(score_matrix[h, a]), h, a))
    score_options.sort(reverse=True)

    banker_idx = int(np.argmax(probs))
    banker = ["Home", "Draw", "Away"][banker_idx]
    banker_team = [home, "Draw", away][banker_idx]
    return {
        "Home team": home,
        "Away team": away,
        "Home win %": round(ph * 100, 1),
        "Draw %": round(pd_ * 100, 1),
        "Away win %": round(pa * 100, 1),
        "Banker": banker_team,
        "Banker probability %": round(float(probs[banker_idx]) * 100, 1),
        "Top score": f"{score_options[0][1]}–{score_options[0][2]}",
        "Second score": f"{score_options[1][1]}–{score_options[1][2]}",
        "Over 2.5 %": round(float(sum(score_matrix[h, a] for h in range(MAX_GOALS+1) for a in range(MAX_GOALS+1) if h+a >= 3)) * 100, 1),
        "BTTS Yes %": round(float(sum(score_matrix[h, a] for h in range(1, MAX_GOALS+1) for a in range(1, MAX_GOALS+1))) * 100, 1),
        "Expected home goals": round(lam_h, 2),
        "Expected away goals": round(lam_a, 2),
        "_score_matrix": score_matrix,
    }

def odds_api_sports(api_key):
    response = requests.get(
        f"{ODDS_BASE}/sports/",
        params={"apiKey": api_key},
        timeout=25,
    )
    response.raise_for_status()
    return response.json()

def odds_api_matches(api_key, sport_key, regions):
    response = requests.get(
        f"{ODDS_BASE}/sports/{sport_key}/odds/",
        params={
            "apiKey": api_key,
            "regions": regions,
            "markets": "h2h",
            "oddsFormat": "decimal",
            "dateFormat": "iso",
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json(), response.headers

def convert_odds_event(event):
    home = event.get("home_team", "")
    away = event.get("away_team", "")
    collected = {home: [], away: []}
    draws = []
    for bookmaker in event.get("bookmakers", []):
        for market in bookmaker.get("markets", []):
            if market.get("key") != "h2h":
                continue
            for outcome in market.get("outcomes", []):
                name = outcome.get("name")
                price = outcome.get("price")
                if name == home:
                    collected[home].append(float(price))
                elif name == away:
                    collected[away].append(float(price))
                elif str(name).lower() == "draw":
                    draws.append(float(price))
    if not collected[home] or not collected[away] or not draws:
        return None
    return {
        "Home team": home,
        "Away team": away,
        "Home odds": float(np.mean(collected[home])),
        "Draw odds": float(np.mean(draws)),
        "Away odds": float(np.mean(collected[away])),
        "Kick-off": event.get("commence_time", ""),
        "Competition": event.get("sport_title", ""),
    }

def score_uploaded_rows(df):
    required = ["home_team", "away_team", "home_odds", "draw_odds", "away_odds"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    results = []
    for _, row in df.iterrows():
        results.append(analyse_match(
            str(row["home_team"]), str(row["away_team"]),
            float(row["home_odds"]), float(row["draw_odds"]), float(row["away_odds"])
        ))
    return pd.DataFrame(results)

def display_results(results):
    if results.empty:
        st.info("No analysable matches were found. Check that each match has home, draw and away odds.")
        return
    results = results.sort_values("Banker probability %", ascending=False).reset_index(drop=True)
    results.insert(0, "Rank", np.arange(1, len(results) + 1))
    st.subheader("Predictions ranked by Banker probability")
    visible = results.drop(columns=["_score_matrix"], errors="ignore")
    st.dataframe(visible, use_container_width=True, hide_index=True)
    st.download_button(
        "Download predictions as CSV",
        data=visible.to_csv(index=False).encode("utf-8"),
        file_name=f"football_predictions_{date.today().isoformat()}.csv",
        mime="text/csv",
    )
    st.subheader("Strongest Banker shortlist")
    cols = st.columns(3)
    for idx, (_, row) in enumerate(results.head(3).iterrows()):
        with cols[idx]:
            st.metric(
                f"#{int(row['Rank'])} Banker",
                str(row["Banker"]),
                f"{row['Banker probability %']}% market probability",
            )
            st.write(f"{row['Home team']} vs {row['Away team']}")
            st.write(f"Score: **{row['Top score']}**")
            st.write(f"Alternative: {row['Second score']}")

if source == "The Odds API":
    st.markdown("Enter your API key in the box below. You can obtain one from [The Odds API](https://the-odds-api.com/).")
    api_key = st.text_input("The Odds API key", type="password", help="Your key is used only for this app session. Do not publish it in GitHub.")
    if api_key:
        try:
            with st.spinner("Loading available football competitions..."):
                sports = odds_api_sports(api_key)
            soccer = [s for s in sports if s.get("group", "").lower() == "soccer" and s.get("active", True)]
            if not soccer:
                st.warning("The API returned no currently active soccer competitions. Try uploading a CSV instead.")
            else:
                labels = {f"{s.get('title', s['key'])} ({s['key']})": s["key"] for s in soccer}
                chosen_label = st.selectbox("Competition", list(labels.keys()))
                region = st.selectbox("Bookmaker region", ["uk", "eu", "au", "uk,eu", "eu,au"])
                if st.button("Fetch fixtures and analyse", type="primary"):
                    with st.spinner("Fetching odds and calculating predictions..."):
                        events, headers = odds_api_matches(api_key, labels[chosen_label], region)
                    rows = [r for r in (convert_odds_event(e) for e in events) if r]
                    if rows:
                        raw_df = pd.DataFrame(rows)
                        analysed = []
                        for _, r in raw_df.iterrows():
                            result = analyse_match(r["Home team"], r["Away team"], r["Home odds"], r["Draw odds"], r["Away odds"])
                            result["Kick-off"] = r["Kick-off"]
                            result["Competition"] = r["Competition"]
                            analysed.append(result)
                        st.caption(f"Competition: {chosen_label} · Bookmaker regions: {region} · Matches returned: {len(analysed)}")
                        st.caption("Odds are averaged across bookmakers returned by the API. Coverage varies by competition and region.")
                        display_results(pd.DataFrame(analysed))
                    else:
                        st.warning("No matches with complete home/draw/away odds were returned for this competition and region.")
        except requests.HTTPError as exc:
            st.error(f"Odds API request failed: {exc}. Check your API key, plan and request quota.")
        except requests.RequestException as exc:
            st.error(f"Could not connect to the odds service: {exc}")
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
    else:
        st.info("Add an API key to load available competitions, or choose CSV upload in the sidebar.")
else:
    st.markdown("Upload a CSV containing team names and decimal odds. This mode works without an API key.")
    sample = pd.DataFrame([
        {"home_team": "Braga", "away_team": "Viseu", "home_odds": 1.45, "draw_odds": 4.2, "away_odds": 6.5},
        {"home_team": "Sporting", "away_team": "Estoril", "home_odds": 1.25, "draw_odds": 5.8, "away_odds": 11.0},
    ])
    st.download_button("Download sample CSV template", sample.to_csv(index=False).encode("utf-8"), "fixtures_template.csv", "text/csv")
    uploaded = st.file_uploader("Choose your fixtures CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.write("Uploaded fixtures", df)
            predictions = score_uploaded_rows(df)
            display_results(predictions)
        except Exception as exc:
            st.error(f"Could not analyse this file: {exc}")

with st.expander("How the predictions work"):
    st.write("""
    1. Decimal odds are converted into implied probabilities.
    2. The probabilities are normalised to remove the bookmaker overround.
    3. A pair of Poisson expected-goal rates is fitted to the 1X2 probabilities.
    4. The app ranks scorelines by their modelled probability.
    5. The Banker is the most likely of home win, draw or away win according to the de-vigged market probabilities.

    This is a market-based baseline model. It does not yet account for injuries, confirmed line-ups,
    travel, weather, tactical matchups or team-specific recent form. Correct-score estimates are
    particularly uncertain. Treat all outputs as information, not betting guarantees.
    """)
