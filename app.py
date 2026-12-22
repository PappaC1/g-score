import math
import re
from datetime import date

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Football Banker Predictor", page_icon="⚽", layout="wide")

ODDS_BASE = "https://api.the-odds-api" + ".com/v4"
MAX_GOALS = 8

st.title("⚽ Football Banker & Punters' Challenge Predictor")
st.caption("Match analysis using fixture screenshots, Punters' Challenge quick-paste, worldwide odds, or CSV.")

with st.sidebar:
    st.header("Data source")
    source = st.radio(
        "Choose input",
        [
            "Upload Fixture Screenshot",
            "Hollywoodbets Quick-Paste (SA Odds)",
            "The Odds API (Worldwide)",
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

    p_h1 = float(sum(score_matrix[h, a] for h in range(MAX_GOALS + 1) for a in range(MAX_GOALS + 1) if h - a == 1))
    p_h2 = float(sum(score_matrix[h, a] for h in range(MAX_GOALS + 1) for a in range(MAX_GOALS + 1) if h - a == 2))
    p_h3 = float(sum(score_matrix[h, a] for h in range(MAX_GOALS + 1) for a in range(MAX_GOALS + 1) if h - a >= 3))
    p_a1 = float(sum(score_matrix[h, a] for h in range(MAX_GOALS + 1) for a in range(MAX_GOALS + 1) if a - h == 1))
    p_a2 = float(sum(score_matrix[h, a] for h in range(MAX_GOALS + 1) for a in range(MAX_GOALS + 1) if a - h == 2))
    p_a3 = float(sum(score_matrix[h, a] for h in range(MAX_GOALS + 1) for a in range(MAX_GOALS + 1) if a - h >= 3))

    pc_boxes = {
        f"{home} by 1": p_h1,
        f"{home} by 2": p_h2,
        f"{home} by 3+": p_h3,
        "Draw": pd_,
        f"{away} by 1": p_a1,
        f"{away} by 2": p_a2,
        f"{away} by 3+": p_a3,
    }
    best_pc_box = max(pc_boxes, key=pc_boxes.get)
    best_pc_prob = round(pc_boxes[best_pc_box] * 100, 1)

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
        "Punters' Pick": f"{best_pc_box} ({best_pc_prob}%)",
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

@st.cache_resource
def get_ocr_reader():
    import easyocr
    return easyocr.Reader(["en"], gpu=False)

def extract_fixtures_from_image(uploaded_file):
    from PIL import Image
    img = Image.open(uploaded_file).convert("RGB")
    reader = get_ocr_reader()
    lines = reader.readtext(np.array(img), detail=0)
    joined_text = " ".join(ln.strip() for ln in lines if ln.strip())

    pattern = re.compile(
        r"([A-Z0-9][A-Z0-9\s.&'-]{1,35}?)\s*\((\d+\.\d{2})\)\s*vs\.?\s*([A-Z0-9][A-Z0-9\s.&'-]{1,35}?)\s*\((\d+\.\d{2})\)",
        re.IGNORECASE,
    )

    matches = []
    noise_words = (
        "Portugal", "England", "Italy", "Spain", "Germany", "France", "South Africa",
        "Segunda Liga", "Primeira Liga", "EFL Trophy", "LEAGUE ONE", "Super Cup",
        "Tue,", "Wed,", "Thu,", "Fri,", "Sat,", "Sun,", "Dec,", "Jan,",
        "Play Quick Pick", "Favourites", "Quick Pick"
    )

    found = list(pattern.finditer(joined_text))
    for i, m in enumerate(found):
        h_team = m.group(1).strip()
        oh = float(m.group(2))
        a_team = m.group(3).strip()
        oa = float(m.group(4))

        for nw in noise_words:
            if nw.lower() in h_team.lower():
                h_team = re.split(re.escape(nw), h_team, flags=re.IGNORECASE)[-1].strip()

        start_pos = m.end()
        end_pos = found[i + 1].start() if i + 1 < len(found) else len(joined_text)
        between_text = joined_text[start_pos:end_pos]
        draw_match = re.search(r"\bDraw\s+(\d+\.\d{2})\b", between_text, re.IGNORECASE)

        if draw_match:
            sa_draw = float(draw_match.group(1))
        else:
            dec_h = oh + 1.0
            dec_a = oa + 1.0
            est_dec_draw = round(max(3.10, (dec_h + dec_a) * 0.58), 2)
            sa_draw = round(est_dec_draw - 1.0, 2)

        matches.append((h_team, a_team, oh, sa_draw, oa))

    return matches, "\n".join(lines)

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
    parsed = []
    for line in raw_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue

        if "," in line and " vs " not in line.lower():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                h_team, a_team = parts[0], parts[1]
                oh, od, oa = float(parts[2]), float(parts[3]), float(parts[4])
                if odds_type.startswith("South African"):
                    oh, od, oa = oh + 1.0, od + 1.0, oa + 1.0
                parsed.append((h_team, a_team, oh, od, oa))
                continue

        m = re.match(
