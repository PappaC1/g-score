
import math
import re
from datetime import date

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Football Banker Predictor", page_icon="⚽", layout="wide")

ODDS_BASE = "https://api.the-odds-api.com/v4"
MAX_GOALS = 8

st.title("⚽ Football Banker & Correct Score Predictor")
st.caption("Personal-use match analysis using worldwide bookmaker odds, Punters' Challenge quick-paste, or CSV.")

with st.sidebar:
    st.header("Data source")
    source = st.radio(
        "Choose input",
        [
            "The Odds API (Worldwide)",
            "Hollywoodbets Quick-Paste (SA Odds)",
            "Upload my own CSV",
        ],
    )
    st.divider()
    st.caption("Predictions are estimates, not guarantees. Never stake money you cannot afford to lose.")


def poisson_probs(lam, max_goals=MAX_GOALS):
    vals = np.array([
        math.exp(-lam) * (lam ** k) / math.factorial(k)
        for k in range(max_goals + 1)
    ], dtype=float)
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


def analyse_match(home, away, odds_h, odds_d, odds_a, competition="", kickoff=""):
    odds = np.array([odds_h, odds_d, odds_a], dtype=float)
    if np.any(~np.isfinite(odds)) or np.any(odds <= 1.0):
        raise ValueError(f"Invalid decimal odds for {home} vs {away}. All odds must be greater than 1.00.")
    raw = 1.0 / odds
    probs = raw / raw.sum()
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
    banker_team = [home, "Draw", away][banker_idx]
    row = {
        "Competition": competition,
        "Kick-off": kickoff,
        "Home team": home,
        "Away team": away,
        "Home win %": round(ph * 100, 1),
        "Draw %": round(pd_ * 100, 1),
        "Away win %": round(pa * 100, 1),
        "Banker": banker_team,
        "Banker probability %": round(float(probs[banker_idx]) * 100, 1),
        "Top score": f"{score_options[0][1]}–{score_options[0][2]}",
        "Second score": f"{score_options[1][1]}–{score_options[1][2]}",
        "Over 2.5 %": round(float(sum(score_matrix[h, a] for h in range(MAX_GOALS + 1) for a in range(MAX_GOALS + 1) if h + a >= 3)) * 100, 1),
        "BTTS Yes %": round(float(sum(score_matrix[h, a] for h in range(1, MAX_GOALS + 1) for a in range(1, MAX_GOALS + 1))) * 100, 1),
        "Expected home goals": round(lam_h, 2),
        "Expected away goals": round(lam_a, 2),
        "_score_matrix": score_matrix,
    }
    if not competition:
        row.pop("Competition")
    if not kickoff:
        row.pop("Kick-off")
    return row


@st.cache_data(ttl=1800)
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
        "Kick-off": event.get("commence_time", "").replace("T", " ").replace("Z", " UTC"),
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


def parse_hollywood_lines(raw_text, odds_type):
    """
    Accepts lines like:
    PORTO B (2.70) vs SPORTING B (0.90) | 2.30
    or:
    BRAGA, VISEU, 0.35, 3.80, 5.60
    """
    parsed = []
    for line in raw_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue

        # Format 1: Comma-separated -> Home, Away, HomeOdds, DrawOdds, AwayOdds
        if "," in line and " vs " not in line.lower():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                h_team, a_team = parts[0], parts[1]
                oh, od, oa = float(parts[2]), float(parts[3]), float(parts[4])
                if odds_type.startswith("South African"):
                    oh, od, oa = oh + 1.0, od + 1.0, oa + 1.0
                parsed.append((h_team, a_team, oh, od, oa))
                continue

        # Format 2: "TEAM A (2.70) vs TEAM B (0.90) | 2.30" (Draw optional; estimated if omitted)
        m = re.match(
            r"^(.*?)\s*\(([\d.]+)\)\s*vs\.?\s*(.*?)\s*\(([\d.]+)\)(?:\s*[|/,-]\s*([\d.]+))?$",
            line,
            re.IGNORECASE,
        )
        if m:
            h_team = m.group(1).strip()
            oh = float(m.group(2))
            a_team = m.group(3).strip()
            oa = float(m.group(4))
            od_raw = float(m.group(5)) if m.group(5) else None

            if odds_type.startswith("South African"):
                oh += 1.0
                oa += 1.0
                od = (od_raw + 1.0) if od_raw is not None else round(max(3.10, (oh + oa) * 0.58), 2)
            else:
                od = od_raw if od_raw is not None else round(max(3.10, (oh + oa) * 0.58), 2)

            parsed.append((h_team, a_team, oh, od, oa))
    return parsed


def display_results(results):
    if results.empty:
        st.info("No analysable matches were found. Check that each match has home, draw and away odds.")
        return
    results = results.sort_values("Banker probability %", ascending=False).reset_index(drop=True)
    results.insert(0, "Rank", np.arange(1, len(results) + 1))
    st.subheader(f"Predictions ranked by Banker probability ({len(results)} matches)")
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
            if "Competition" in row and row["Competition"]:
                st.caption(str(row["Competition"]))
            st.write(f"{row['Home team']} vs {row['Away team']}")
            st.write(f"Score: **{row['Top score']}**")
            st.write(f"Alternative: {row['Second score']}")


# =========================================================
# 1. THE ODDS API (WORLDWIDE MULTI-LEAGUE SCANNER)
# =========================================================
if source == "The Odds API (Worldwide)":
    st.markdown("Enter your API key in the box below. You can obtain one from [The Odds API](https://the-odds-api.com/).")
    api_key = st.text_input(
        "The Odds API key",
        type="password",
