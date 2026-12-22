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

        if " vs " in line.lower() and "(" in line and ")" in line:
            left_part, right_part = re.split(r"\bvs\.?\b", line, maxsplit=1, flags=re.IGNORECASE)
            h_match = re.search(r"^(.*?)\(([\d.]+)\)", left_part.strip())
            a_match = re.search(r"^(.*?)\(([\d.]+)\)(.*)$", right_part.strip())
            if h_match and a_match:
                h_team = h_match.group(1).strip()
                oh = float(h_match.group(2))
                a_team = a_match.group(1).strip()
                oa = float(a_match.group(2))
                tail = a_match.group(3)
                d_match = re.search(r"([\d.]+)", tail)
                od_raw = float(d_match.group(1)) if d_match else None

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
            st.write(f"Punters' Pick: **{row['Punters\' Pick']}**")
            st.write(f"Score: **{row['Top score']}** (Alt: {row['Second score']})")

if source == "Upload Fixture Screenshot":
    st.markdown("Upload a screenshot of your **Hollywoodbets Punters' Challenge** fixture list (collapsed list or expanded match card with Draw odds).")
    img_odds_type = st.radio(
        "Odds format shown in screenshot",
        ["South African Fractional (e.g. 0.35, 2.75)", "European Decimal (e.g. 1.35, 3.75)"],
        horizontal=True,
        key="img_odds_fmt",
    )
    uploaded_img = st.file_uploader("Upload fixture screenshot (PNG, JPG, WEBP)", type=["png", "jpg", "jpeg", "webp"])

    if uploaded_img is not None:
        st.image(uploaded_img, caption="Uploaded fixture screenshot", use_container_width=True)
        with st.spinner("Reading teams and odds from screenshot (first run downloads OCR model ~30s)..."):
            try:
                detected, debug_text = extract_fixtures_from_image(uploaded_img)
                formatted_lines = [
                    f"{h} ({oh:.2f}) vs {a} ({oa:.2f}) | {od:.2f}"
                    for (h, a, oh, od, oa) in detected
                ]

                editable_text = st.text_area(
                    "Review or edit detected fixtures (Format: Home (HomeOdds) vs Away (AwayOdds) | DrawOdds):",
                    value="\n".join(formatted_lines) if formatted_lines else debug_text,
                    height=200,
                )

                if st.button("Analyse Screenshot Fixtures", type="primary"):
                    parsed_matches = parse_hollywood_lines(editable_text, img_odds_type)
                    if not parsed_matches:
                        st.warning("Adjust the lines above to: TEAM A (0.35) vs TEAM B (5.60) | 3.80 and click Analyse again.")
                    else:
                        analysed = [
                            analyse_match(h, a, oh, od, oa)
                            for (h, a, oh, od, oa) in parsed_matches
                        ]
                        display_results(pd.DataFrame(analysed))
            except Exception as exc:
                st.error(f"Could not read image: {exc}")

elif source == "Hollywoodbets Quick-Paste (SA Odds)":
    st.markdown(
        "Paste fixtures directly from Hollywoodbets Punters' Challenge (including EFL Trophy, "
        "Portugal Segunda Liga, or any worldwide match)."
    )
    odds_format = st.radio(
        "Odds format entered",
        ["South African Fractional (e.g. 0.35, 2.75)", "European Decimal (e.g. 1.35, 3.75)"],
        horizontal=True,
    )

    sample_paste = (
        "PORTO B (2.75) vs SPORTING B (0.85) | 2.50\n"
        "BRAGA (0.40) vs VISEU (5.40) | 3.60\n"
        "WYCOMBE (0.33) vs ARSENAL RESERVE (5.60) | 3.90\n"
        "BARNET (4.00) vs LEICESTER (0.55) | 3.00\n"
        "NOTTS COUNTY (0.80) vs BLACKPOOL (2.90) | 2.50\n"
        "MANSFIELD (1.00) vs LEYTON ORIENT LONDON (2.40) | 2.30\n"
        "INTER MILAN (0.70) vs LAZIO (3.10) | 2.60\n"
        "SPORTING (0.16) vs ESTORIL (12.00) | 5.20"
    )

    raw_fixtures = st.text_area(
        "Paste fixtures (Format: Home (HomeOdds) vs Away (AwayOdds) | DrawOdds — DrawOdds is optional)",
        value=sample_paste,
        height=230,
    )

    if st.button("Analyse Punters' Challenge fixtures", type="primary"):
        try:
            parsed_matches = parse_hollywood_lines(raw_fixtures, odds_format)
            if not parsed_matches:
                st.warning("Could not read any fixtures. Use format: TEAM A (0.70) vs TEAM B (3.10) | 2.60")
            else:
                analysed = [
                    analyse_match(h, a, oh, od, oa)
                    for (h, a, oh, od, oa) in parsed_matches
                ]
                display_results(pd.DataFrame(analysed))
        except Exception as exc:
            st.error(f"Could not analyse fixtures: {exc}")

elif source == "The Odds API (Worldwide)":
    api_site = "https://the-odds-api" + ".com"
    st.markdown(f"Enter your API key in the box below. You can obtain one from [The Odds API]({api_site}).")
    api_key = st.text_input(
        "The Odds API key",
        type="password",
        help="Your key is used only for this app session. Do not publish it in GitHub.",
    )
    if api_key:
        try:
            with st.spinner("Loading all worldwide football competitions..."):
                sports = odds_api_sports(api_key)
            soccer = [s for s in sports if s.get("group", "").lower() == "soccer" and s.get("active", True)]
            soccer = sorted(soccer, key=lambda x: x.get("title", x["key"]))

            if not soccer:
                st.warning("The API returned no currently active soccer competitions. Try Screenshot Upload or Quick-Paste instead.")
            else:
                st.success(f"🌍 {len(soccer)} active soccer competitions available worldwide.")

                countries = sorted({
                    s["key"].split("_")[1].capitalize()
                    for s in soccer
                    if len(s["key"].split("_")) >= 3
                })

                col_f1, col_f2 = st.columns(2)
                with col_f1:
                    country_filter = st.multiselect(
                        "Filter by Country / Region (optional)",
                        countries,
                        placeholder="All countries worldwide",
                    )
                filtered_soccer = [
                    s for s in soccer
                    if not country_filter
                    or (len(s["key"].split("_")) >= 3 and s["key"].split("_")[1].capitalize() in country_filter)
                ]

                labels = {f"{s.get('title', s['key'])} ({s['key']})": s["key"] for s in filtered_soccer}

                with col_f2:
                    scan_mode = st.radio(
                        "Selection mode",
                        ["Multi-League Worldwide Scan (Combine leagues)", "Single Competition"],
                        horizontal=True,
                    )

                if scan_mode.startswith("Multi-League"):
                    default_picks = [
                        lbl for lbl in labels.keys()
                        if any(k in lbl for k in [
                            "Primeira Liga", "League One", "EPL", "Championship",
                            "Serie A", "La Liga", "Bundesliga", "Champions League"
                        ])
                    ][:6]
                    chosen_labels = st.multiselect(
                        "Select competitions to scan together (1 API credit per league)",
                        list(labels.keys()),
                        default=default_picks,
                    )
                else:
                    single_choice = st.selectbox("Competition", list(labels.keys()))
                    chosen_labels = [single_choice] if single_choice else []

                region = st.selectbox("Bookmaker region", ["uk,eu", "uk", "eu", "au", "us", "uk,eu,au"])

                if st.button("Fetch worldwide fixtures and analyse", type="primary"):
                    if not chosen_labels:
                        st.warning("Please select at least one competition.")
                    else:
                        analysed = []
                        empty_leagues = []
                        progress = st.progress(0)
                        last_headers = {}

                        for idx, lbl in enumerate(chosen_labels):
                            s_key = labels[lbl]
                            events, last_headers = odds_api_matches(api_key, s_key, region)
                            rows = [r for r in (convert_odds_event(e) for e in events) if r]
                            if not rows:
                                empty_leagues.append(lbl)
                            for r in rows:
                                result = analyse_match(
                                    r["Home team"],
                                    r["Away team"],
                                    r["Home odds"],
                                    r["Draw odds"],
                                    r["Away odds"],
                                    competition=r["Competition"],
                                    kickoff=r["Kick-off"],
                                )
                                analysed.append(result)
                            progress.progress((idx + 1) / len(chosen_labels))

                        rem = last_headers.get("x-requests-remaining")
                        quota_note = f" · API credits remaining: {rem}" if rem else ""
                        st.caption(
                            f"Leagues scanned: {len(chosen_labels)} · Regions: {region} · "
                            f"Matches returned: {len(analysed)}{quota_note}"
                        )
                        if empty_leagues:
                            st.info(
                                "No open 1X2 odds right now for: "
                                + ", ".join(empty_leagues)
                                + ". (Cup games & lower divisions can be uploaded via Screenshot or Quick-Paste.)"
                            )
                        if analysed:
                            display_results(pd.DataFrame(analysed))
                        else:
                            st.warning("No matches with complete home/draw/away odds were returned.")
        except requests.HTTPError as exc:
            st.error(f"Odds API request failed: {exc}. Check your API key, plan and request quota.")
        except requests.RequestException as exc:
            st.error(f"Could not connect to the odds service: {exc}")
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
    else:
        st.info("Add an API key to load all worldwide competitions, or use Upload Fixture Screenshot / Quick-Paste in the sidebar.")

else:
    st.markdown("Upload a CSV containing team names and decimal odds. This mode works without an API key.")
    sample = pd.DataFrame([
        {"home_team": "Braga", "away_team": "Viseu", "home_odds": 1.40, "draw_odds": 4.60, "away_odds": 6.40},
        {"home_team": "Sporting", "away_team": "Estoril", "home_odds": 1.16, "draw_odds": 6.20, "away_odds": 13.00},
    ])
    st.download_button(
        "Download sample CSV template",
        sample.to_csv(index=False).encode("utf-8"),
        "fixtures_template.csv",
        "text/csv",
    )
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
    st.write(
        "1. Decimal odds (or South African fractional odds + 1.00) are converted into implied probabilities.\n"
        "2. The probabilities are normalised to remove the bookmaker overround.\n"
        "3. A pair of Poisson expected-goal rates is fitted to the 1X2 probabilities.\n"
        "4. The app ranks scorelines and Punters' Challenge winning margins (by 1, by 2, by 3+, or Draw) by probability.\n"
        "5. The Banker is the most likely of home win, draw or away win according to the de-vigged market probabilities."
    )
