import streamlit as st
from data.ann_prediction import predict_ann_score
from genetic_algorithm import genetic_algorithm
import pandas as pd
import numpy as np
import random
import os
import joblib
from player_prediction import (
    predict_player_based_score,
    predict_match_winner
)
def fuzzy_match_pressure(required_rate, wickets_lost, overs_remaining):

    def low(x, a, b):
        return max(0, min(1, (b - x) / (b - a)))

    def high(x, a, b):
        return max(0, min(1, (x - a) / (b - a)))

    rr_high = high(required_rate, 8, 14)
    wickets_high = high(wickets_lost, 3, 8)
    overs_low = low(overs_remaining, 3, 12)

    high_pressure = max(
        min(rr_high, wickets_high),
        min(rr_high, overs_low)
    )

    low_pressure = min(
        low(required_rate, 6, 10),
        low(wickets_lost, 2, 7),
        high(overs_remaining, 5, 15)
    )

    medium_pressure = max(0, 1 - abs(high_pressure - low_pressure))

    total = low_pressure + medium_pressure + high_pressure

    if total == 0:
        return "Medium Pressure", 50

    score = (
        low_pressure * 20 +
        medium_pressure * 50 +
        high_pressure * 90
    ) / total

    if score < 35:
        return "Low Pressure", round(score, 2)
    elif score < 65:
        return "Medium Pressure", round(score, 2)
    else:
        return "High Pressure", round(score, 2)

# =====================================
# PAGE SETTINGS
# =====================================

st.set_page_config(
    page_title="IPL Smart Predictor Pro",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# TEAM INFORMATION
# =====================================

TEAM_COLORS = {
    "Chennai Super Kings": "#F9CD05",
    "Mumbai Indians": "#004BA0",
    "Royal Challengers Bengaluru": "#D71920",
    "Kolkata Knight Riders": "#3A225D",
    "Rajasthan Royals": "#EA1A85",
    "Sunrisers Hyderabad": "#F26522",
    "Delhi Capitals": "#17479E",
    "Punjab Kings": "#ED1B24",
    "Lucknow Super Giants": "#00AEEF",
    "Gujarat Titans": "#1B2133"
}

TEAM_SHORT = {
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR",
    "Rajasthan Royals": "RR",
    "Sunrisers Hyderabad": "SRH",
    "Delhi Capitals": "DC",
    "Punjab Kings": "PBKS",
    "Lucknow Super Giants": "LSG",
    "Gujarat Titans": "GT"
}


def team_badge(team):
    color = TEAM_COLORS.get(team, "#333333")
    short = TEAM_SHORT.get(team, team[:3].upper())

    st.markdown(
        f"""
        <div style="
            background:{color};
            color:white;
            border-radius:50%;
            width:75px;
            height:75px;
            display:flex;
            align-items:center;
            justify-content:center;
            font-weight:bold;
            font-size:22px;
            margin:auto;
            border:3px solid white;
            box-shadow:0 4px 12px rgba(0,0,0,0.3);
        ">
            {short}
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================
# PROFESSIONAL CSS DESIGN
# =====================================

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #07111f, #101d35);
    color: #ffffff;
}

/* HEADINGS */
h1, h2, h3, h4 {
    color: #FFD700 !important;
}

/* NORMAL TEXT */
.stApp p,
.stApp label,
.stMarkdown,
.stCaption,
.stMarkdownContainer {
    color: #ffffff !important;
}

/* NUMBER INPUT - FIX */
div[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
    caret-color: #000000 !important;
}

/* TEXT INPUT */
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea {
    background-color: #ffffff !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    opacity: 1 !important;
}

/* DATE INPUT */
div[data-testid="stDateInput"] input {
    background-color: #ffffff !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* SELECT BOX */
div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
}

div[data-baseweb="select"] span,
div[data-baseweb="select"] input {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* DROPDOWN OPTIONS */
div[data-baseweb="popover"] li {
    background-color: #ffffff !important;
    color: #000000 !important;
}

/* INPUT PLACEHOLDER */
input::placeholder,
textarea::placeholder {
    color: #555555 !important;
    -webkit-text-fill-color: #555555 !important;
    opacity: 1 !important;
}

/* METRIC BOXES */
div[data-testid="stMetric"] {
    background: #FFD54F !important;
    padding: 20px !important;
    border-radius: 15px !important;
    border: 2px solid #F9A825 !important;
}

div[data-testid="stMetric"] * {
    color: #000000 !important;
    font-weight: bold !important;
}

/* SCORE CARD */
.score-card {
    background: linear-gradient(135deg, #102b50, #174b75);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    border: 2px solid #3b82f6;
    box-shadow: 0 5px 18px rgba(0,0,0,0.35);
    margin: 15px 0;
}

.score-card h1 {
    font-size: 55px;
    color: #FFD700 !important;
}

.score-card h2 {
    color: #ffffff !important;
}

.score-card p {
    color: #ffffff !important;
}

/* BUTTON */
.stButton > button {
    background: linear-gradient(90deg, #1261a0, #168aad) !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    border: none !important;
    font-weight: bold !important;
    padding: 10px 20px !important;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #168aad, #34a0a4) !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #091629 !important;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* SUCCESS MESSAGE */
div[data-testid="stAlert"][kind="success"] {
    background-color: #14532d !important;
    border: 1px solid #22c55e !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"][kind="success"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* WARNING MESSAGE */
div[data-testid="stAlert"][kind="warning"] {
    background-color: #713f12 !important;
}

div[data-testid="stAlert"][kind="warning"] * {
    color: #ffffff !important;
}

/* ERROR AND INFO MESSAGES */
div[data-testid="stAlert"] {
    color: #ffffff !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #ffffff !important;
}

/* PROGRESS BAR */
.stProgress > div > div {
    background-color: #22c55e !important;
}

/* ANIMATION */
.score-card {
    animation: scoreAppear 0.8s ease-out;
}

@keyframes scoreAppear {
    from {
        opacity: 0;
        transform: translateY(18px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
/* FIX STREAMLIT WHITE ALERT BOXES */
div[data-testid="stAlert"],
div[data-testid="stAlert"] > div,
div[role="alert"],
div[role="status"] {
    background: #172b4d !important;
    color: #ffffff !important;
    border: 1px solid #FFD700 !important;
    border-radius: 12px !important;
}

div[data-testid="stAlert"] *,
div[role="alert"] *,
div[role="status"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* FIX NUMBER INPUT BOXES */
div[data-testid="stNumberInput"] {
    background: transparent !important;
}

div[data-testid="stNumberInput"] input {
    background: #ffffff !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    opacity: 1 !important;
    font-size: 18px !important;
    font-weight: bold !important;
}

/* FIX INPUT CONTAINERS */
div[data-baseweb="input"] {
    background: #ffffff !important;
}

div[data-baseweb="input"] input {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* FIX STREAMLIT STATUS CONTAINERS */
[data-testid="stNotificationContent"] {
    background: #172b4d !important;
    color: white !important;
}

[data-testid="stNotificationContent"] * {
    color: white !important;
}

/* KEEP DARK PAGE BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #07111f, #101d35) !important;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# HELPER FUNCTIONS
# =====================================

def load_csv(path):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception as error:
            st.warning(f"Unable to read {path}: {error}")
            return pd.DataFrame()
    return pd.DataFrame()


def show_score_card(title, score, subtitle=""):
    st.markdown(
        f"""
        <div class="score-card">
            <h2>{title}</h2>
            <h1>{score}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def calculate_points_table(teams, results):
    table = []

    for team in teams:
        played = 0
        won = 0
        lost = 0
        points = 0
        runs_for = 0
        runs_against = 0
        overs_for = 0.0
        overs_against = 0.0

        for result in results:

            if team == result["Team1"]:
                played += 1
                runs_for += result["Runs1"]
                runs_against += result["Runs2"]
                overs_for += result["Overs1"]
                overs_against += result["Overs2"]

            elif team == result["Team2"]:
                played += 1
                runs_for += result["Runs2"]
                runs_against += result["Runs1"]
                overs_for += result["Overs2"]
                overs_against += result["Overs1"]

            else:
                continue

            if result["Winner"] == team:
                won += 1
                points += 2
            elif result["Winner"] == "Tie":
                points += 1
            elif result["Winner"] == "No Result":
                points += 1
            else:
                lost += 1

        if overs_for > 0 and overs_against > 0:
            nrr = (runs_for / overs_for) - (runs_against / overs_against)
        else:
            nrr = 0.0

        table.append({
            "Team": team,
            "Played": played,
            "Won": won,
            "Lost": lost,
            "Points": points,
            "NRR": round(nrr, 3)
        })

    return pd.DataFrame(table)


# =====================================
# LOAD HISTORICAL DATA
# =====================================

player_df = load_csv("data/player_performance.csv")
player_df.columns = player_df.columns.str.strip()

if "Player" not in player_df.columns and "Unnamed: 0" in player_df.columns:
    player_df = player_df.rename(columns={"Unnamed: 0": "Player"})
match_df = load_csv("data/match_scores.csv")

# =====================================
# SESSION STATE
# =====================================

if "match_results" not in st.session_state:
    st.session_state.match_results = []

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# =====================================
# SIDEBAR NAVIGATION
# =====================================

st.sidebar.title("🏏 IPL SMART PRO")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "2026 IPL Season Simulator",
        "IPL 2026 Points Table",
        "Match Analysis",
        "AI Score Prediction",
        "IPL Drama Meter",
        "Funny Commentary",
        "What If Next Over?",
        "Fan Emotion Detector",
       "Player Superhero Rating",
    "AI Best Playing XI Selector",
    "Player vs Player Comparison"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    '<div style="background-color:#172554; padding:18px; '
    'border-radius:12px; border:2px solid #FFD700; '
    'color:white; text-align:center;">'
    '<h3 style="color:#FFD700;">IPL Smart Predictor Pro</h3>'
    '<p style="color:white; font-size:14px; font-weight:bold;">'
    'Season Simulator | Score Prediction | Match Analytics | Fan Features'
    '</p></div>',
    unsafe_allow_html=True
)


# =====================================
# HOME PAGE
# =====================================

if page == "Home":

    st.title("🏏 IPL SMART PREDICTOR PRO")

    st.markdown(
        "### Welcome to your intelligent IPL analytics and match prediction centre!"
    )

    st.markdown("---")

    st.subheader("🔥 Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("IPL Teams", "10")

    with col2:
        st.metric("Season", "2026")

    with col3:
        st.metric(
            "Player Records",
            len(player_df)
        )

    with col4:
        st.metric(
            "Match Records",
            len(match_df)
        )

    st.markdown("---")

    st.subheader("🏆 IPL Teams")

    teams = [
        "Chennai Super Kings",
        "Mumbai Indians",
        "Royal Challengers Bengaluru",
        "Kolkata Knight Riders",
        "Rajasthan Royals",
        "Sunrisers Hyderabad",
        "Delhi Capitals",
        "Punjab Kings",
        "Lucknow Super Giants",
        "Gujarat Titans"
    ]

    for start in range(0, len(teams), 5):

        team_columns = st.columns(5)

        for index, team in enumerate(teams[start:start + 5]):

            with team_columns[index]:
                team_badge(team)
                st.markdown(
                    f"<p style='text-align:center;font-weight:bold'>{team}</p>",
                    unsafe_allow_html=True
                )

    st.markdown("---")

    st.subheader("🚀 Main Features")

    feature_columns = st.columns(3)

    with feature_columns[0]:
        st.markdown("### 🏏 Match Simulator")
        st.write("Select IPL fixtures, teams, playing XI and toss.")

    with feature_columns[1]:
        st.markdown("### 🤖 Score Prediction")
        st.write("Estimate the final score using match conditions.")

    with feature_columns[2]:
        st.markdown("### 🏆 Points Table")
        st.write("Record match results and calculate team standings.")

    st.markdown("---")

    st.subheader("📊 Historical Data")

    if not match_df.empty:
        st.success("Historical match data loaded successfully.")
    else:
        st.warning("Historical match data is not available.")

    if not player_df.empty:
        st.success("Player performance data loaded successfully.")
    else:
        st.warning("Player performance data is not available.")

    st.success("Your IPL analytics centre is ready!")

    

# =====================================
# 2026 IPL SEASON SIMULATOR
# =====================================

elif page == "2026 IPL Season Simulator":

    st.title("🏏 IPL 2026 Match Centre")
    st.caption("Select a fixture, choose the playing XI, complete the toss and predict the final score.")

    teams_file = "ipl_2026_data/teams.csv"
    squads_file = "ipl_2026_data/squads.csv"
    fixtures_file = "ipl_2026_data/fixtures.csv"

    if not all(os.path.exists(f) for f in [teams_file, squads_file, fixtures_file]):
        st.error("IPL 2026 data files are missing. Check the ipl_2026_data folder.")
    else:
        teams_df = pd.read_csv(teams_file)
        squads_df = pd.read_csv(squads_file)
        fixtures_df = pd.read_csv(fixtures_file)

        required_fixture_cols = ["Match", "Date", "HomeTeam", "AwayTeam", "Venue"]
        required_squad_cols = ["Team", "Player", "Role", "Overseas"]

        if not all(c in fixtures_df.columns for c in required_fixture_cols):
            st.error("Your fixtures.csv must contain: Match, Date, HomeTeam, AwayTeam, Venue.")
        elif not all(c in squads_df.columns for c in required_squad_cols):
            st.error("Your squads.csv must contain: Team, Player, Role, Overseas.")
        else:
            fixtures_df = fixtures_df.dropna(subset=["HomeTeam", "AwayTeam"])
            fixtures_df["Match"] = fixtures_df["Match"].astype(str)

            match_options = fixtures_df["Match"].tolist()

            if not match_options:
                st.warning("No matches found in fixtures.csv.")
            else:
                selected_match = st.selectbox(
                    "Select IPL 2026 Match",
                    match_options,
                    key="sim_selected_match"
                )

                match_row = fixtures_df[
                    fixtures_df["Match"] == selected_match
                ].iloc[0]

                team1 = str(match_row["HomeTeam"])
                team2 = str(match_row["AwayTeam"])

                st.subheader(f"{team1} vs {team2}")

                info1, info2, info3 = st.columns(3)
                info1.info(f"📅 Date: {match_row['Date']}")
                info2.info(f"🏟️ Venue: {match_row['Venue']}")
                info3.info(f"🏆 Match: {selected_match}")

                st.divider()

                # PLAYING XI SELECTION

                st.subheader("👥 Select Playing XI")

                team1_players = squads_df[
                    squads_df["Team"].astype(str) == team1
                ]["Player"].dropna().astype(str).unique().tolist()

                team2_players = squads_df[
                    squads_df["Team"].astype(str) == team2
                ]["Player"].dropna().astype(str).unique().tolist()

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(f"### 🔵 {team1}")
                    xi1 = st.multiselect(
                        f"Choose 11 players for {team1}",
                        team1_players,
                        max_selections=11,
                        key=f"xi1_{selected_match}"
                    )
                    st.caption(f"Selected: {len(xi1)}/11")

                with col2:
                    st.markdown(f"### 🟠 {team2}")
                    xi2 = st.multiselect(
                        f"Choose 11 players for {team2}",
                        team2_players,
                        max_selections=11,
                        key=f"xi2_{selected_match}"
                    )
                    st.caption(f"Selected: {len(xi2)}/11")

                st.divider()

                # TOSS

                st.subheader("🪙 Toss Centre")

                toss_mode = st.radio(
                    "Toss method",
                    ["Automatic Toss", "Manual Toss"],
                    horizontal=True,
                    key=f"toss_mode_{selected_match}"
                )

                if toss_mode == "Automatic Toss":
                    if st.button("🪙 Conduct Toss", key=f"auto_toss_{selected_match}"):
                        st.session_state[f"toss_winner_{selected_match}"] = random.choice(
                            [team1, team2]
                        )
                        st.session_state[f"toss_decision_{selected_match}"] = random.choice(
                            ["Bat", "Bowl"]
                        )

                else:
                    manual_winner = st.selectbox(
                        "Toss won by",
                        [team1, team2],
                        key=f"manual_winner_{selected_match}"
                    )
                    manual_decision = st.radio(
                        "Choose to",
                        ["Bat", "Bowl"],
                        horizontal=True,
                        key=f"manual_decision_{selected_match}"
                    )

                    if st.button("Confirm Toss", key=f"confirm_toss_{selected_match}"):
                        st.session_state[f"toss_winner_{selected_match}"] = manual_winner
                        st.session_state[f"toss_decision_{selected_match}"] = manual_decision

                toss_winner = st.session_state.get(f"toss_winner_{selected_match}")
                toss_decision = st.session_state.get(f"toss_decision_{selected_match}")

                if toss_winner and toss_decision:
                    st.success(f"🏆 {toss_winner} won the toss and elected to {toss_decision} first.")
                else:
                    st.info("Complete the toss to continue.")

                st.divider()

                # LIVE MATCH SCORE

                st.subheader("📊 Live Match Score Input")

                if len(xi1) == 11 and len(xi2) == 11 and toss_winner:
                    batting_team = toss_winner if toss_decision == "Bat" else (
                        team2 if toss_winner == team1 else team1
                    )
                    bowling_team = team2 if batting_team == team1 else team1

                    st.write(f"**Batting:** {batting_team}")
                    st.write(f"**Bowling:** {bowling_team}")

                    c1, c2, c3, c4 = st.columns(4)

                    with c1:
                        current_runs = st.number_input(
                            "Current Runs",
                            min_value=0,
                            max_value=400,
                            value=0,
                            key=f"runs_{selected_match}"
                        )

                    with c2:
                        completed_overs = st.number_input(
                            "Completed Overs",
                            min_value=0,
                            max_value=20,
                            value=0,
                            key=f"overs_{selected_match}"
                        )

                    with c3:
                        balls_in_over = st.number_input(
                            "Extra Balls",
                            min_value=0,
                            max_value=5,
                            value=0,
                            key=f"balls_{selected_match}"
                        )

                    with c4:
                        wickets_lost = st.number_input(
                            "Wickets Lost",
                            min_value=0,
                            max_value=10,
                            value=0,
                            key=f"wickets_{selected_match}"
                        )
                        st.subheader("Latest Ball Information")

                    last_ball_runs = st.selectbox(
                        "Runs scored on latest ball",
                        [0, 1, 2, 3, 4, 6],
                        key=f"last_runs_{selected_match}"
                    )

                    last_ball_wicket = st.checkbox(
                        "Wicket on latest ball?",
                        key=f"last_wicket_{selected_match}"
                    )

                    st.session_state["fan_current_runs"] = current_runs
                    st.session_state["fan_completed_overs"] = completed_overs
                    st.session_state["fan_wickets"] = wickets_lost
                    st.session_state["fan_last_runs"] = last_ball_runs
                    st.session_state["fan_last_wicket"] = last_ball_wicket

                    if completed_overs == 20 and balls_in_over > 0:
                        st.error("A 20-over innings cannot have extra balls.")
                        valid_score = False
                    else:
                        valid_score = True

                    total_balls = int(completed_overs) * 6 + int(balls_in_over)
                    remaining_balls = max(0, 120 - total_balls)
                    remaining_wickets = max(0, 10 - int(wickets_lost))

                    st.markdown("### 🏟️ Live Scoreboard")

                    sc1, sc2, sc3 = st.columns(3)

                    sc1.metric("Current Score", f"{int(current_runs)}/{int(wickets_lost)}")
                    sc2.metric(
                        "Overs",
                        f"{int(completed_overs)}.{int(balls_in_over)}"
                    )
                    sc3.metric("Balls Remaining", remaining_balls)

                    progress = min(total_balls / 120, 1.0)
                    st.progress(progress, text="Innings Progress")

                    st.write(f"**Wickets remaining:** {remaining_wickets}")

                    if total_balls > 0:
                        current_run_rate = current_runs / (total_balls / 6)
                    else:
                        current_run_rate = 0.0

                    st.metric("Current Run Rate", f"{current_run_rate:.2f}")

                    # SCORE PREDICTION

                    st.divider()
                    st.subheader("🤖 Final Score Prediction")

                    if st.button("🚀 Predict 20 Over Score", key=f"predict_{selected_match}"):

                        if not valid_score:
                            st.error("Correct the overs input before prediction.")
                        elif remaining_balls == 0:
                            predicted_score = int(current_runs)
                        elif remaining_wickets == 0:
                            predicted_score = int(current_runs)
                        else:
                            if total_balls == 0:
                                estimated_rate = 8.0
                            else:
                                estimated_rate = current_run_rate

                            estimated_rate = max(3.0, min(estimated_rate, 15.0))

                            wicket_factor = 1.0
                            if remaining_wickets <= 2:
                                wicket_factor = 0.65
                            elif remaining_wickets <= 4:
                                wicket_factor = 0.78
                            elif remaining_wickets <= 6:
                                wicket_factor = 0.90

                            projected_runs = (
                                estimated_rate
                                * (remaining_balls / 6)
                                * wicket_factor
                            )

                            predicted_score = int(current_runs + projected_runs)

                        st.session_state[f"prediction_{selected_match}"] = predicted_score

                    if f"prediction_{selected_match}" in st.session_state:
                        predicted_score = st.session_state[f"prediction_{selected_match}"]

                        st.markdown(
                            f'<div class="score-card">'
                            f'<h2>Predicted Final Score</h2>'
                            f'<h1>{predicted_score}</h1>'
                            f'<p>{batting_team}</p>'
                            f'<p>Estimated score, not a guaranteed result.</p>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                        st.info(
                            "This is a run-rate and wickets-based estimate. "
                            "It is not a trained prediction from live player data."
                        )

                    # =========================================
                    # PLAYER-BASED SCORE PREDICTION
                    # =========================================

                    st.divider()
                    st.subheader("🏏 Player-Based Score Prediction")

                    batting_xi = xi1 if batting_team == team1 else xi2
                    opposition_xi = xi2 if batting_team == team1 else xi1

                    dismissed_players = st.multiselect(
                        "Select dismissed players",
                        batting_xi,
                        max_selections=10,
                        key=f"dismissed_{selected_match}"
                    )

                    remaining_batters = [
                        p for p in batting_xi
                        if p not in dismissed_players
                    ]

                    if len(remaining_batters) >= 2:

                        pcol1, pcol2 = st.columns(2)

                        with pcol1:
                            striker = st.selectbox(
                                "Striker",
                                remaining_batters,
                                key=f"striker_{selected_match}"
                            )

                        non_striker_options = [
                            p for p in remaining_batters
                            if p != striker
                        ]

                        with pcol2:
                            non_striker = st.selectbox(
                                "Non-striker",
                                non_striker_options,
                                key=f"non_striker_{selected_match}"
                            )

                        opposition_bowlers = st.multiselect(
                            "Select opposition bowling attack",
                            opposition_xi,
                            key=f"opposition_bowlers_{selected_match}"
                        )

                        if st.button(
                            "🤖 Predict Using Playing XI",
                            key=f"player_predict_{selected_match}"
                        ):

                            if len(dismissed_players) != int(wickets_lost):
                                st.error(
                                    "Number of dismissed players must match wickets lost."
                                )

                            elif not opposition_bowlers:
                                st.warning(
                                    "Select at least one opposition bowler."
                                )

                            elif not valid_score:
                                st.error("Correct the overs input first.")

                            else:
                                player_result = predict_player_based_score(
                                    playing_xi=batting_xi,
                                    striker=striker,
                                    non_striker=non_striker,
                                    dismissed_players=dismissed_players,
                                    opposition_bowlers=opposition_bowlers,
                                    current_runs=int(current_runs),
                                    balls_bowled=int(total_balls),
                                    wickets_lost=int(wickets_lost)
                                )

                                st.session_state[
                                    f"player_result_{selected_match}"
                                ] = player_result

                    else:
                        st.warning(
                            "At least two available batters are needed."
                        )

                    if f"player_result_{selected_match}" in st.session_state:

                        result = st.session_state[
                            f"player_result_{selected_match}"
                        ]

                        st.markdown("### 📊 Player Prediction Results")

                        r1, r2, r3 = st.columns(3)

                        r1.metric(
                            "Predicted Final Score",
                            result["Predicted Final Score"]
                        )

                        r2.metric(
                            "Batters Available",
                            result["Batters Available"]
                        )

                        r3.metric(
                            "Average Historical Strike Rate",
                             result["Batting Strength"]
                        )

                        st.write(
                            "Opposition Bowling Economy:",
                            result["Bowling Economy"]
                        )

                        st.caption(
                            "Historical-statistics-based estimate, "
                            "not a guaranteed prediction."
                        )
                        # =====================================
                    # SECOND INNINGS - WINNER PREDICTION
                    # =====================================

                    st.divider()
                    st.subheader("🏆 Second Innings - Match Winner Prediction")

                    chasing_team = bowling_team
                    defending_team = batting_team

                    st.write(f"**Chasing Team:** {chasing_team}")
                    st.write(f"**Defending Team:** {defending_team}")

                    target = st.number_input(
                        "Actual First Innings Score (Target - 1)",
                        min_value=0,
                        max_value=500,
                        value=predicted_score if f"prediction_{selected_match}" in st.session_state else 180,
                        key=f"first_innings_actual_{selected_match}"
                    )

                    chase_runs = st.number_input(
                        "Chasing Team Current Runs",
                        min_value=0,
                        max_value=500,
                        value=0,
                        key=f"chase_runs_{selected_match}"
                    )

                    chase_overs = st.number_input(
                        "Chasing Team Completed Overs",
                        min_value=0,
                        max_value=20,
                        value=0,
                        key=f"chase_overs_{selected_match}"
                    )

                    chase_balls = st.number_input(
                        "Balls Completed in Current Over",
                        min_value=0,
                        max_value=5,
                        value=0,
                        key=f"chase_balls_{selected_match}"
                    )

                    chase_wickets = st.number_input(
                        "Chasing Team Wickets Lost",
                        min_value=0,
                        max_value=10,
                        value=0,
                        key=f"chase_wickets_{selected_match}"
                    )

                    defending_xi = xi1 if defending_team == team1 else xi2
                    chasing_xi = xi2 if chasing_team == team2 else xi1

                    defending_bowlers = st.multiselect(
                        "Select Defending Team Bowlers",
                        defending_xi,
                        key=f"defending_bowlers_{selected_match}"
                    )
                    # =====================================
                    # FUZZY LOGIC - MATCH PRESSURE ANALYSIS
                    # =====================================

                    st.divider()
                    st.subheader("🧠 Fuzzy Logic - Match Pressure Analysis")

                    balls_bowled_chase = int(chase_overs) * 6 + int(chase_balls)
                    remaining_balls = max(0, 120 - balls_bowled_chase)
                    remaining_overs = remaining_balls / 6

                    runs_needed = max(0, int(target) + 1 - int(chase_runs))

                    required_rate = (
                        runs_needed / remaining_overs
                        if remaining_overs > 0 else 0
                    )

                    pressure, pressure_score = fuzzy_match_pressure(
                        required_rate,
                        int(chase_wickets),
                        remaining_overs
                    )

                    st.metric("Match Pressure", pressure)
                    st.metric("Pressure Score", f"{pressure_score}/100")
                    st.write(f"Required Run Rate: {required_rate:.2f}")


                    if st.button(
                        "🔮 Predict Match Winner",
                        key=f"winner_predict_{selected_match}"
                    ):

                        balls_bowled_chase = int(chase_overs) * 6 + int(chase_balls)

                        if len(chasing_xi) != 11 or len(defending_xi) != 11:
                            st.error("Both playing XIs must contain 11 players.")

                        elif not defending_bowlers:
                            st.error("Select defending team bowlers.")

                        elif balls_bowled_chase > 120:
                            st.error("Invalid overs.")

                        elif chase_wickets >= 10 or balls_bowled_chase >= 120:
                            st.error("The chase is completed. Enter the actual result below.")

                        else:
                            winner_result = predict_match_winner(
                                target=int(target) + 1,
                                current_runs=int(chase_runs),
                                balls_bowled=balls_bowled_chase,
                                wickets_lost=int(chase_wickets),
                                chasing_xi=chasing_xi,
                                defending_bowlers=defending_bowlers
                            )

                            probability = winner_result["Chasing Win Probability"]

                            predicted_winner = (
                                chasing_team if probability >= 50
                                else defending_team
                            )

                            st.session_state[
                                f"winner_prediction_{selected_match}"
                            ] = {
                                "Winner": predicted_winner,
                                "Chasing Probability": probability,
                                "Defending Probability": 100 - probability
                            }

                    saved_winner = st.session_state.get(
                        f"winner_prediction_{selected_match}"
                    )

                    if saved_winner:
                        st.success(
                            f"🤖 Predicted Winner: {saved_winner['Winner']}"
                        )

                        wc1, wc2 = st.columns(2)

                        wc1.metric(
                            "Chasing Win Probability",
                            f"{saved_winner['Chasing Probability']:.1f}%"
                        )

                        wc2.metric(
                            "Defending Win Probability",
                            f"{saved_winner['Defending Probability']:.1f}%"
                        )

                    # =====================================
                    # SAVE ACTUAL RESULT TO POINTS TABLE
                    # =====================================

                    st.divider()
                    st.subheader("📋 Confirm Actual Match Result")

                    actual_winner = st.selectbox(
                        "Select Actual Winner",
                        [team1, team2, "Tie", "No Result"],
                        key=f"actual_winner_{selected_match}"
                    )

                    if st.button(
                        "✅ Confirm Result and Update Points Table",
                        key=f"save_result_{selected_match}"
                    ):

                        if "match_results" not in st.session_state:
                            st.session_state.match_results = []

                        if any(
                            r["Match"] == str(selected_match)
                            for r in st.session_state.match_results
                        ):
                            st.error("This match is already recorded.")

                        elif actual_winner in [team1, team2] and (
                            (actual_winner == team1 and target + 1 <= 0) or
                            (actual_winner == team2 and target + 1 <= 0)
                        ):
                            st.error("Enter a valid first innings score.")

                        else:
                            first_balls = 120
                            second_balls = min(
                                120,
                                int(chase_overs) * 6 + int(chase_balls)
                            )

                            st.session_state.match_results.append({
                                "Match": str(selected_match),
                                "Team1": team1,
                                "Team2": team2,
                                "Runs1": int(target),
                                "Runs2": int(chase_runs),
                                "Overs1": first_balls / 6,
                                "Overs2": second_balls / 6,
                                "Winner": actual_winner
                            })

                            st.success(
                                "Actual result saved! Open IPL 2026 Points Table to see updated standings."
                            )
                    
                    # PLAYING XI DISPLAY

                    with st.expander("View Selected Playing XI"):
                        xcol1, xcol2 = st.columns(2)

                        with xcol1:
                            st.markdown(f"**{team1}**")
                            for i, player in enumerate(xi1, start=1):
                                st.write(f"{i}. {player}")

                        with xcol2:
                            st.markdown(f"**{team2}**")
                            for i, player in enumerate(xi2, start=1):
                                st.write(f"{i}. {player}")

                else:
                    st.warning(
                        "Select exactly 11 players for both teams and complete the toss."
                    )
                    # =====================================
# AI BEST PLAYING XI SELECTOR
# =====================================

elif page == "AI Best Playing XI Selector":

    st.title("🧬 AI Best Playing XI Selector")
    st.caption("Genetic Algorithm selects an optimized IPL Playing XI.")

    teams = [
        "Chennai Super Kings",
        "Mumbai Indians",
        "Royal Challengers Bengaluru",
        "Kolkata Knight Riders",
        "Rajasthan Royals",
        "Sunrisers Hyderabad",
        "Delhi Capitals",
        "Punjab Kings",
        "Lucknow Super Giants",
        "Gujarat Titans"
    ]

    selected_team = st.selectbox(
        "Select IPL Team",
        teams,
        key="ga_selected_team"
    )

    # GENERATE PLAYING XI

    if st.button("🧬 Generate Best Playing XI", key="ga_generate"):

        try:
            with st.spinner("Optimizing Playing XI..."):
                best_xi, fitness = genetic_algorithm(selected_team)

            st.session_state["ga_best_xi"] = best_xi.copy()
            st.session_state["ga_fitness"] = fitness
            st.session_state["ga_team"] = selected_team

            st.session_state.pop("ga_opponent_xi", None)
            st.session_state.pop("ga_opponent_fitness", None)
            st.session_state.pop("ga_opponent_team", None)

        except Exception as error:
            st.error("Unable to generate Playing XI.")
            st.code(str(error))

    # DISPLAY GENERATED XI

    if (
        "ga_best_xi" in st.session_state
        and st.session_state.get("ga_team") == selected_team
    ):

        best_xi = st.session_state["ga_best_xi"]
        fitness = st.session_state["ga_fitness"]

        st.success("Optimized Playing XI generated!")

        st.metric("Team Fitness Score", round(fitness, 2))

        st.subheader("🏏 Selected Playing XI")

        display_xi = best_xi[
            ["Player", "Role", "Overseas"]
        ].reset_index(drop=True)

        display_xi.index += 1

        st.dataframe(
            display_xi,
            use_container_width=True
        )

        role_counts = best_xi["Role"].value_counts()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Players", len(best_xi))
        c2.metric("Batters", role_counts.get("Batter", 0))
        c3.metric("Bowlers", role_counts.get("Bowler", 0))
        c4.metric("All-rounders", role_counts.get("All-Rounder", 0))

        overseas_count = (best_xi["Overseas"] == "Yes").sum()

        st.info(f"Overseas Players: {overseas_count}/4")

        # PLAYER PERFORMANCE ANALYSIS

        st.divider()
        st.subheader("📊 Player Performance Analysis")

        analysis_xi = best_xi.copy()

        for column in ["Runs", "Strike_Rate", "Wickets", "Economy"]:

            if column not in analysis_xi.columns:
                analysis_xi[column] = 0

            analysis_xi[column] = pd.to_numeric(
                analysis_xi[column],
                errors="coerce"
            ).fillna(0)

        analysis_xi["Performance Score"] = (
            (analysis_xi["Runs"] / 10).clip(upper=40)
            + (analysis_xi["Strike_Rate"] / 10).clip(upper=20)
            + (analysis_xi["Wickets"] * 5).clip(upper=25)
            + ((10 - analysis_xi["Economy"]).clip(lower=0) * 1.5).clip(upper=15)
        ).round(2)

        st.dataframe(
            analysis_xi[
                [
                    "Player",
                    "Role",
                    "Runs",
                    "Strike_Rate",
                    "Wickets",
                    "Economy",
                    "Performance Score"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Batting Runs",
            round(analysis_xi["Runs"].sum(), 2)
        )

        col2.metric(
            "Total Bowling Wickets",
            int(analysis_xi["Wickets"].sum())
        )

        col3.metric(
            "Average Performance Score",
            round(analysis_xi["Performance Score"].mean(), 2)
        )

        st.subheader("🏆 Individual Player Performance")

        st.bar_chart(
            analysis_xi.set_index("Player")["Performance Score"]
        )

        # AI TEAM STRENGTH COMPARISON

        st.divider()
        st.subheader("⚔️ AI Team Strength Comparison")

        comparison_team = st.selectbox(
            "Select Opponent Team",
            [team for team in teams if team != selected_team],
            key="ga_comparison_team"
        )

        if st.button("⚔️ Compare Team Strength", key="ga_compare"):

            try:
                with st.spinner("Analyzing both teams..."):

                    opponent_xi, opponent_fitness = genetic_algorithm(
                        comparison_team
                    )

                st.session_state["ga_opponent_xi"] = opponent_xi.copy()
                st.session_state["ga_opponent_fitness"] = opponent_fitness
                st.session_state["ga_opponent_team"] = comparison_team

            except Exception as error:
                st.error("Team comparison failed.")
                st.code(str(error))

        # DISPLAY COMPARISON

        if (
            st.session_state.get("ga_opponent_team") == comparison_team
            and "ga_opponent_xi" in st.session_state
        ):

            opponent_xi = st.session_state["ga_opponent_xi"]
            opponent_fitness = st.session_state["ga_opponent_fitness"]

            def calculate_team_strength(xi):

                runs = pd.to_numeric(
                    xi.get("Runs", pd.Series(0, index=xi.index)),
                    errors="coerce"
                ).fillna(0)

                strike_rate = pd.to_numeric(
                    xi.get("Strike_Rate", pd.Series(0, index=xi.index)),
                    errors="coerce"
                ).fillna(0)

                wickets = pd.to_numeric(
                    xi.get("Wickets", pd.Series(0, index=xi.index)),
                    errors="coerce"
                ).fillna(0)

                economy = pd.to_numeric(
                    xi.get("Economy", pd.Series(0, index=xi.index)),
                    errors="coerce"
                ).fillna(0)

                batting = runs.sum() + strike_rate.sum()

                bowling = (
                    wickets.sum() * 10
                    + (10 - economy.mean()) * 10
                )

                return batting, bowling

            batting1, bowling1 = calculate_team_strength(best_xi)
            batting2, bowling2 = calculate_team_strength(opponent_xi)

            st.subheader("📊 Team Comparison")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown(f"### {selected_team}")
                st.metric("GA Fitness", round(fitness, 2))
                st.metric("Batting Strength", round(batting1, 2))
                st.metric("Bowling Strength", round(bowling1, 2))

            with col2:
                st.markdown(f"### {comparison_team}")
                st.metric("GA Fitness", round(opponent_fitness, 2))
                st.metric("Batting Strength", round(batting2, 2))
                st.metric("Bowling Strength", round(bowling2, 2))

            st.subheader("📈 Strength Comparison")

            st.bar_chart(
                pd.DataFrame(
                    {
                        selected_team: [batting1, bowling1],
                        comparison_team: [batting2, bowling2]
                    },
                    index=["Batting", "Bowling"]
                )
            )

            if fitness > opponent_fitness:
                st.success(f"🏆 {selected_team} has the higher GA fitness score!")

            elif opponent_fitness > fitness:
                st.success(f"🏆 {comparison_team} has the higher GA fitness score!")

            else:
                st.info("Both teams have equal GA fitness scores.")

st.caption(
            "Experimental predictions based on historical player statistics. "
            "These scores are not official IPL ratings."
        )


if page == "Player vs Player Comparison":

    st.title("🏏 Player vs Player Comparison")
    st.caption("Compare two IPL players using their performance statistics.")

    batting_file = "data/player_batting_stats.csv"
    bowling_file = "data/player_bowling_stats.csv"

    if os.path.exists(batting_file):

        batting_df = pd.read_csv(batting_file)

        players = sorted(batting_df["Batter"].dropna().unique())
      
        col1, col2 = st.columns(2)

        with col1:
            player1 = st.selectbox(
                "Select Player 1",
                players,
                key="compare_player1"
            )

        with col2:
            player2 = st.selectbox(
                "Select Player 2",
                players,
                index=1 if len(players) > 1 else 0,
                key="compare_player2"
            )

        p1 = batting_df[batting_df["Batter"] == player1].iloc[0]
        p2 = batting_df[batting_df["Batter"] == player2].iloc[0]

        st.subheader("📊 Batting Comparison")

        comparison = pd.DataFrame({
            "Statistic": ["Runs", "Strike Rate", "Matches"],
            player1: [
                p1["Runs"],
                p1["Strike_Rate"],
                p1["Matches"]
            ],
            player2: [
                p2["Runs"],
                p2["Strike_Rate"],
                p2["Matches"]
            ]
        })

        st.dataframe(comparison, use_container_width=True)

        chart_data = pd.DataFrame({
            "Player": [player1, player2],
            "Runs": [p1["Runs"], p2["Runs"]],
            "Strike Rate": [
                p1["Strike_Rate"],
                p2["Strike_Rate"]
            ]
        })

        st.bar_chart(
            chart_data.set_index("Player")
        )

    else:
        st.error("Batting statistics file not found.")

# =====================================
# IPL 2026 PROFESSIONAL POINTS TABLE
# =====================================

elif page == "IPL 2026 Points Table":

    st.title("🏆 IPL 2026 Points Table")
    st.caption("Record match results and track team standings.")

    teams_file = "ipl_2026_data/teams.csv"

    if os.path.exists(teams_file):
        teams_df = pd.read_csv(teams_file)

        if "Team" in teams_df.columns:
            all_teams = teams_df["Team"].dropna().astype(str).unique().tolist()
        else:
            all_teams = []
    else:
        all_teams = []

    if not all_teams:
        st.error("Team data not found. Check ipl_2026_data/teams.csv.")
    else:
        if "match_results" not in st.session_state:
            st.session_state.match_results = []

        st.subheader("➕ Record Match Result")

        with st.form("record_ipl_result"):
            match_name = st.text_input("Match Number / Match Name")

            col1, col2 = st.columns(2)

            with col1:
                result_team1 = st.selectbox("Team 1", all_teams)

            with col2:
                result_team2 = st.selectbox(
                    "Team 2",
                    all_teams,
                    index=1 if len(all_teams) > 1 else 0
                )

            st.markdown("### Match Scores")

            score_col1, score_col2 = st.columns(2)

            with score_col1:
                score1 = st.number_input(
                    "Team 1 Runs",
                    min_value=0,
                    max_value=500,
                    value=0
                )
                overs1_text = st.text_input(
                    "Team 1 Overs (example: 20 or 19.4)",
                    value="20"
                )

            with score_col2:
                score2 = st.number_input(
                    "Team 2 Runs",
                    min_value=0,
                    max_value=500,
                    value=0
                )
                overs2_text = st.text_input(
                    "Team 2 Overs (example: 20 or 19.4)",
                    value="20"
                )

            result_winner = st.selectbox(
                "Match Result",
                [result_team1, result_team2, "Tie", "No Result"]
            )

            submitted = st.form_submit_button("💾 Save Match Result")

        def convert_overs(value):
            try:
                value = str(value).strip()

                if "." in value:
                    whole, balls = value.split(".", 1)
                    whole = int(whole)
                    balls = int(balls)

                    if balls < 0 or balls > 5 or whole < 0:
                        return None

                    total_balls = whole * 6 + balls

                else:
                    whole = int(value)

                    if whole < 0:
                        return None

                    total_balls = whole * 6

                if total_balls <= 0 or total_balls > 120:
                    return None

                return total_balls / 6

            except:
                return None

        if submitted:
            if result_team1 == result_team2:
                st.error("Please select two different teams.")
            elif not match_name.strip():
                st.error("Enter a match number or match name.")
            elif any(
                str(r["Match"]).lower() == match_name.strip().lower()
                for r in st.session_state.match_results
            ):
                st.error("This match name is already recorded.")
            else:
                o1 = convert_overs(overs1_text)
                o2 = convert_overs(overs2_text)

                if o1 is None or o2 is None:
                    st.error("Enter valid overs. Example: 19.4 means 19 overs and 4 balls.")
                elif result_winner == result_team1 and score1 <= score2:
                    st.error("The selected winner must have a higher score.")
                elif result_winner == result_team2 and score2 <= score1:
                    st.error("The selected winner must have a higher score.")
                elif result_winner == "Tie" and score1 != score2:
                    st.error("For a tie, both teams must have the same score.")
                else:
                    st.session_state.match_results.append({
                        "Match": match_name.strip(),
                        "Team1": result_team1,
                        "Team2": result_team2,
                        "Runs1": int(score1),
                        "Runs2": int(score2),
                        "Overs1": o1,
                        "Overs2": o2,
                        "Winner": result_winner
                    })

                    st.success("Match result saved successfully!")

        # BUILD POINTS TABLE

        table_data = []

        for team in all_teams:
            played = 0
            won = 0
            lost = 0
            tied = 0
            no_result = 0
            points = 0
            runs_for = 0
            runs_against = 0
            overs_for = 0.0
            overs_against = 0.0

            for result in st.session_state.match_results:
                if team == result["Team1"]:
                    played += 1
                    runs_for += result["Runs1"]
                    runs_against += result["Runs2"]
                    overs_for += result["Overs1"]
                    overs_against += result["Overs2"]

                elif team == result["Team2"]:
                    played += 1
                    runs_for += result["Runs2"]
                    runs_against += result["Runs1"]
                    overs_for += result["Overs2"]
                    overs_against += result["Overs1"]

                else:
                    continue

                if result["Winner"] == team:
                    won += 1
                    points += 2
                elif result["Winner"] == "Tie":
                    tied += 1
                    points += 1
                elif result["Winner"] == "No Result":
                    no_result += 1
                    points += 1
                else:
                    lost += 1

            if overs_for > 0 and overs_against > 0:
                nrr = (runs_for / overs_for) - (runs_against / overs_against)
            else:
                nrr = 0.0

            table_data.append({
                "Team": team,
                "Played": played,
                "Won": won,
                "Lost": lost,
                "Tied": tied,
                "No Result": no_result,
                "Points": points,
                "Runs For": runs_for,
                "Runs Against": runs_against,
                "NRR": round(nrr, 3)
            })

        points_df = pd.DataFrame(table_data)

        points_df = points_df.sort_values(
            by=["Points", "NRR"],
            ascending=[False, False]
        ).reset_index(drop=True)

        points_df.insert(0, "Position", range(1, len(points_df) + 1))

        st.divider()
        st.subheader("📋 IPL 2026 Team Standings")

        st.dataframe(
            points_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Top four teams qualify for the playoffs. "
            "NRR is an estimate based on the overs entered. "
            "Official cricket NRR may differ, especially for all-out innings."
        )

        st.divider()

        total_matches = len(st.session_state.match_results)
        total_points = int(points_df["Points"].sum())

        a, b, c = st.columns(3)
        a.metric("Matches Recorded", total_matches)
        b.metric("Teams", len(all_teams))
        c.metric("Total Points Awarded", total_points)

        if st.session_state.match_results:
            with st.expander("View Recorded Match Results"):
                st.dataframe(
                    pd.DataFrame(st.session_state.match_results),
                    use_container_width=True,
                    hide_index=True
                )

            if st.button("↩️ Undo Last Recorded Match"):
                st.session_state.match_results.pop()
                st.rerun()

                

# =====================================
# MATCH ANALYSIS
# =====================================

elif page == "Match Analysis":

    st.title("📊 IPL Match Analysis")
    st.caption("Explore historical IPL match and player performance data.")

    match_file = "data/match_scores.csv"
    player_file = "data/player_performance.csv"

    if os.path.exists(match_file):
        match_df = pd.read_csv(match_file)

        st.subheader("Historical Match Data")
        st.write(f"Total records: {len(match_df)}")

        st.dataframe(
            match_df.head(100),
            use_container_width=True,
            hide_index=True
        )

        numeric_columns = match_df.select_dtypes(
            include=["number"]
        ).columns.tolist()

        if numeric_columns:
            selected_column = st.selectbox(
                "Select a numerical column to analyse",
                numeric_columns
            )

            st.metric(
                f"Average {selected_column}",
                round(match_df[selected_column].mean(), 2)
            )

            st.metric(
                f"Maximum {selected_column}",
                round(match_df[selected_column].max(), 2)
            )

            st.metric(
                f"Minimum {selected_column}",
                round(match_df[selected_column].min(), 2)
            )

    else:
        st.warning("Historical match data file was not found.")

    st.divider()

    if os.path.exists(player_file):
        player_df = pd.read_csv(player_file)

        st.subheader("Player Performance Data")
        st.write(f"Total player records: {len(player_df)}")

        st.dataframe(
            player_df.head(100),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Player performance data file was not found.")


# =====================================
# AI SCORE PREDICTION
# =====================================

elif page == "AI Score Prediction":

    st.title("🤖 IPL AI Score Prediction")
    st.caption("Predict cricket scores for different match formats.")

    model_file = "ipl_score_model.pkl"

    st.subheader("🏏 Enter Match Details")

    match_format = st.selectbox(
        "Select Match Format",
        [
            "5 Overs",
            "10 Overs",
            "20 Overs",
            "50 Overs",
            "Custom Number of Overs"
        ],
        key="ai_match_format"
    )

    if match_format == "5 Overs":
        total_overs = 5
    elif match_format == "10 Overs":
        total_overs = 10
    elif match_format == "20 Overs":
        total_overs = 20
    elif match_format == "50 Overs":
        total_overs = 50
    else:
        total_overs = st.number_input(
            "Total Match Overs",
            min_value=1,
            max_value=50,
            value=15,
            key="ai_custom_overs"
        )

    c1, c2 = st.columns(2)

    with c1:
        ai_runs = st.number_input(
            "Current Runs",
            min_value=0,
            max_value=1000,
            value=75,
            key="ai_runs"
        )

        ai_overs = st.number_input(
            "Completed Overs",
            min_value=0,
            max_value=int(total_overs),
            value=5,
            key="ai_overs"
        )

    with c2:
        ai_balls = st.number_input(
            "Balls Completed in Current Over",
            min_value=0,
            max_value=5,
            value=0,
            key="ai_balls"
        )

        ai_wickets = st.number_input(
            "Wickets Fallen",
            min_value=0,
            max_value=10,
            value=2,
            key="ai_wickets"
        )

    total_balls = int(total_overs) * 6

    completed_balls = int(ai_overs) * 6 + int(ai_balls)

    remaining_balls = total_balls - completed_balls

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Balls", total_balls)
    col2.metric("Completed Balls", completed_balls)
    col3.metric("Remaining Balls", max(0, remaining_balls))

    if completed_balls > 0:
        current_run_rate = ai_runs / (completed_balls / 6)
        st.metric("Current Run Rate", f"{current_run_rate:.2f}")

    if st.button("🔮 Predict Final Score", key="ai_predict_button"):

        if completed_balls <= 0:
            st.error("Complete at least one ball before prediction.")

        elif completed_balls > total_balls:
            st.error("Completed balls cannot exceed total match balls.")

        elif ai_wickets >= 10:
            st.warning("All wickets have fallen. Innings completed.")

        elif ai_runs > 6 * completed_balls:
            st.error("Please check the entered runs and overs.")

        else:

            # =====================================
            # NORMAL SCORE PREDICTION
            # =====================================

            current_run_rate = ai_runs / (completed_balls / 6)

            remaining_overs = remaining_balls / 6

            # Simple baseline projection
            normal_prediction = round(
                ai_runs + current_run_rate * remaining_overs
            )

            # Wicket-based adjustment
            wicket_factors = [
                1.05, 1.02, 0.98, 0.93, 0.87,
                0.80, 0.70, 0.58, 0.45, 0.30, 0.0
            ]

            wicket_factor = wicket_factors[int(ai_wickets)]

            adjusted_prediction = round(
                ai_runs +
                current_run_rate * remaining_overs * wicket_factor
            )

            adjusted_prediction = max(
                int(ai_runs),
                adjusted_prediction
            )

            # =====================================
            # DISPLAY NORMAL PREDICTION
            # =====================================

            st.success("Prediction completed!")

            st.subheader("📊 Normal Score Prediction")

            col1, col2 = st.columns(2)

            col1.metric(
                "Run Rate Projection",
                f"{normal_prediction} runs"
            )

            col2.metric(
                "Wicket Adjusted Projection",
                f"{adjusted_prediction} runs"
            )

            # =====================================
            # ML AND ANN - 20 OVERS ONLY
            # =====================================

            existing_score = None
            ann_score = None
            combined_score = None

            if int(total_overs) == 20:

                if os.path.exists(model_file):

                    try:
                        model = joblib.load(model_file)

                        input_data = pd.DataFrame(
                            [[
                                int(ai_runs),
                                completed_balls,
                                int(ai_wickets)
                            ]],
                            columns=[
                                "CurrentScore",
                                "BallCount",
                                "WicketsLost"
                            ]
                        )

                        old_prediction = model.predict(input_data)[0]

                        existing_score = max(
                            int(ai_runs),
                            int(round(old_prediction))
                        )

                    except Exception as error:
                        st.warning(f"ML prediction unavailable: {error}")

                ann_score = predict_ann_score(
                    current_runs=int(ai_runs),
                    overs_completed=completed_balls / 6,
                    wickets_lost=int(ai_wickets),
                    innings=1
                )

                if ann_score is not None:
                    ann_score = max(
                        int(ai_runs),
                        int(ann_score)
                    )

                # =====================================
                # COMBINED AI PREDICTION
                # =====================================

                available_predictions = [
                    score for score in [
                        existing_score,
                        ann_score
                    ] if score is not None
                ]

                if available_predictions:

                    combined_score = round(
                        sum(available_predictions) /
                        len(available_predictions)
                    )

                    st.divider()

                    st.subheader("🤖 AI Model Predictions")

                    if existing_score is not None:
                        st.metric(
                            "ML Prediction",
                            f"{existing_score} runs"
                        )

                    if ann_score is not None:
                        st.metric(
                            "ANN Prediction",
                            f"{ann_score} runs"
                        )

                    st.metric(
                        "Combined AI Prediction",
                        f"{combined_score} runs"
                    )

            else:

                st.info(
                    "ML and ANN models are trained on T20 data. "
                    "For this format, normal cricket projections are used."
                )

            # =====================================
            # PREDICTION GRAPH
            # =====================================

            chart_labels = [
                "Normal",
                "Wicket Adjusted"
            ]

            chart_scores = [
                normal_prediction,
                adjusted_prediction
            ]

            if existing_score is not None:
                chart_labels.append("ML")
                chart_scores.append(existing_score)

            if ann_score is not None:
                chart_labels.append("ANN")
                chart_scores.append(ann_score)

            if combined_score is not None:
                chart_labels.append("Combined AI")
                chart_scores.append(combined_score)

            graph_data = pd.DataFrame({
                "Prediction": chart_labels,
                "Score": chart_scores
            })

            st.subheader("📈 Prediction Comparison Graph")

            st.bar_chart(
                graph_data.set_index("Prediction")
            )

            st.caption(
                "These are experimental estimates, not guaranteed scores. "
                "Normal projections use run rate and a heuristic wicket "
                "adjustment. ML and ANN are currently used only for T20."
            )

# =====================================
# IPL DRAMA METER
# =====================================

elif page == "IPL Drama Meter":

    st.title("🔥 IPL Drama Meter")
    st.caption("Measure how exciting a match situation looks.")

    c1, c2, c3 = st.columns(3)

    with c1:
        drama_runs = st.number_input(
            "Current Runs",
            min_value=0,
            max_value=400,
            value=120,
            key="drama_runs"
        )

    with c2:
        drama_overs = st.number_input(
            "Completed Overs",
            min_value=0,
            max_value=19,
            value=15,
            key="drama_overs"
        )

    with c3:
        drama_wickets = st.number_input(
            "Wickets Lost",
            min_value=0,
            max_value=10,
            value=7,
            key="drama_wickets"
        )

    drama_balls = st.number_input(
        "Balls in Current Over",
        min_value=0,
        max_value=5,
        value=0,
        key="drama_balls"
    )

    balls_bowled = int(drama_overs) * 6 + int(drama_balls)

    if balls_bowled > 0:
        drama_rate = drama_runs / (balls_bowled / 6)
    else:
        drama_rate = 0

    balls_left = max(0, 120 - balls_bowled)
    wickets_left = max(0, 10 - int(drama_wickets))

    if st.button("Calculate Drama", key="drama_button"):

        pressure_score = 0

        if balls_left <= 30:
            pressure_score += 35
        elif balls_left <= 60:
            pressure_score += 20
        elif balls_left <= 90:
            pressure_score += 10

        if wickets_left <= 2:
            pressure_score += 35
        elif wickets_left <= 4:
            pressure_score += 25
        elif wickets_left <= 6:
            pressure_score += 15

        if drama_rate >= 10:
            pressure_score += 25
        elif drama_rate >= 8:
            pressure_score += 20
        elif drama_rate >= 6:
            pressure_score += 10

        if balls_left == 0:
            pressure_score = 0

        pressure_score = min(pressure_score, 100)

        st.metric("🔥 Drama Score", f"{pressure_score}/100")
        st.progress(pressure_score / 100)

        if pressure_score >= 75:
            st.error("EXTREME DRAMA! Every ball matters!")
        elif pressure_score >= 50:
            st.warning("HIGH PRESSURE! The match is getting exciting!")
        elif pressure_score >= 25:
            st.info("MODERATE DRAMA! The match is building up.")
        else:
            st.success("LOW DRAMA! The match situation is relatively calm.")

        st.caption(
            "This is a custom entertainment score, not an official cricket statistic."
        )


# =====================================
# FUNNY COMMENTARY
# =====================================

elif page == "Funny Commentary":

    st.title("🎤 IPL Funny Commentary")
    st.caption("Generate entertaining commentary based on a match event.")

    event = st.selectbox(
        "Select Match Event",
        [
            "Six",
            "Four",
            "Wicket",
            "Dot Ball",
            "Single",
            "Two Runs",
            "Wide Ball",
            "No Ball"
        ]
    )

    commentary = {
        "Six": [
            "That ball has booked a flight out of the stadium! 🚀",
            "The fielder is only watching the ball disappear! 😲",
            "Maximum! The crowd is going crazy! 🔥"
        ],
        "Four": [
            "Beautiful timing! The boundary rope gets no break! 🏏",
            "The ball races away like a sports car! 🚗",
            "Four runs! Perfect placement!"
        ],
        "Wicket": [
            "Gone! The stadium has changed its mood! 😱",
            "The batter has to walk back to the pavilion!",
            "What a breakthrough! The bowling team celebrates!"
        ],
        "Dot Ball": [
            "No run! The bowler wins this delivery!",
            "The scoreboard refuses to move!",
            "Pressure is building with every dot ball!"
        ],
        "Single": [
            "Quick single! Smart running!",
            "Just one run added to the scoreboard!",
            "Good rotation of strike!"
        ],
        "Two Runs": [
            "Excellent running between the wickets!",
            "Two runs! Great teamwork!",
            "The fielders have some running to do!"
        ],
        "Wide Ball": [
            "Too wide! The umpire adds an extra!",
            "The batter didn't even need to play that one!",
            "Free extra run for the batting side!"
        ],
        "No Ball": [
            "No ball! An extra delivery coming up!",
            "The batting side gets an extra opportunity!",
            "The umpire signals no ball!"
        ]
    }

    if st.button("🎙️ Generate Commentary"):
        selected_commentary = random.choice(commentary[event])
        st.success(selected_commentary)
       


# =====================================
# WHAT IF NEXT OVER?
# =====================================

elif page == "What If Next Over?":

    st.title("🔮 What If Next Over?")
    st.caption("Explore possible scoring outcomes for the next six balls.")

    what_runs = st.number_input(
        "Current Runs",
        min_value=0,
        max_value=400,
        value=100,
        key="what_runs"
    )

    what_wickets = st.number_input(
        "Wickets Lost",
        min_value=0,
        max_value=10,
        value=3,
        key="what_wickets"
    )

    what_overs = st.number_input(
        "Completed Overs",
        min_value=0,
        max_value=19,
        value=10,
        key="what_overs"
    )

    next_over_options = {
        "Defensive Over": [0, 1, 0, 1, 1, 0],
        "Normal Over": [1, 1, 2, 0, 1, 1],
        "Boundary Over": [4, 1, 6, 0, 2, 1],
        "Explosive Over": [6, 4, 6, 1, 4, 6]
    }

    selected_over = st.selectbox(
        "Choose a possible next over",
        list(next_over_options.keys())
    )

    if st.button("Calculate Next Over Result"):

        ball_runs = next_over_options[selected_over]
        next_over_runs = sum(ball_runs)
        new_score = int(what_runs) + next_over_runs

        st.subheader("Next Over Simulation")

        ball_columns = st.columns(6)

        for index, runs in enumerate(ball_runs):
            with ball_columns[index]:
                st.metric(f"Ball {index + 1}", f"{runs} run(s)")

        st.divider()

        result1, result2 = st.columns(2)

        result1.metric("Runs in Next Over", next_over_runs)
        result2.metric("New Score", f"{new_score}/{int(what_wickets)}")

        st.success(
            f"The {selected_over} scenario adds {next_over_runs} runs."
        )

        st.caption(
            "This is a hypothetical scenario. It does not predict the actual next over."
        )


# =====================================
# FAN EMOTION DETECTOR
# =====================================

elif page == "Fan Emotion Detector":

    st.title("🏏 IPL Fan Emotion Analyzer")
    st.caption("Emotion prediction based on live cricket match events.")

    current_runs = st.session_state.get("fan_current_runs", 0)
    overs = st.session_state.get("fan_completed_overs", 0)
    wickets = st.session_state.get("fan_wickets", 0)
    last_runs = st.session_state.get("fan_last_runs", 0)
    last_wicket = st.session_state.get("fan_last_wicket", False)

    st.subheader("Current Match Situation")

    c1, c2, c3 = st.columns(3)

    c1.metric("Runs", current_runs)
    c2.metric("Overs", overs)
    c3.metric("Wickets", wickets)

    excitement = 30

    if last_runs == 6:
        emotion = "EXTREME EXCITEMENT 🔥"
        message = "A SIX! The fans are celebrating!"
        excitement += 60

    elif last_runs == 4:
        emotion = "HAPPY 😃"
        message = "A beautiful boundary! Great batting!"
        excitement += 40

    elif last_wicket:
        emotion = "SHOCKED 😲"
        message = "A wicket has fallen! The match situation changes."
        excitement += 50

    elif last_runs == 0:
        emotion = "TENSION 😬"
        message = "A dot ball! The pressure is increasing."
        excitement += 10

    else:
        emotion = "INTERESTED ⚡"
        message = "The match is progressing. Every run matters!"
        excitement += 20

    if wickets >= 8:
        message += " The batting team has very few wickets remaining."

    excitement = min(excitement, 100)

    st.divider()

    st.subheader("Predicted Fan Emotion")

    st.markdown(
        f'<div class="score-card">'
        f'<h1>{emotion}</h1>'
        f'<h2>{excitement}/100 Excitement</h2>'
        f'<h3>{message}</h3>'
        f'</div>',
        unsafe_allow_html=True
    )

    st.progress(excitement / 100)

    st.caption(
        "Rule-based match-event analysis. This estimates likely fan reactions; "
        "it does not directly measure a person's emotions."
    )
# =====================================
# PLAYER SUPERHERO RATING
# =====================================

elif page == "Player Superhero Rating":

    st.title("🦸 Player Superhero Rating")
    st.caption("Give a fun rating based on available player statistics.")

    player_file = "data/player_performance.csv"

    if not os.path.exists(player_file):
        st.error("Player performance file not found.")

    else:
        player_df = pd.read_csv(player_file)
        player_df.columns = player_df.columns.str.strip()

        if "Player" not in player_df.columns and "Unnamed: 0" in player_df.columns:
            player_df = player_df.rename(
                columns={"Unnamed: 0": "Player"}
            )

        st.subheader("Available Player Data")

        st.dataframe(
            player_df.head(50),
            use_container_width=True,
            hide_index=True
        )

        player_column = None

        possible_player_columns = [
            "Player",
            "Batter",
            "Batsman",
            "Player Name",
            "Name"
        ]

        for column in possible_player_columns:
            if column in player_df.columns:
                player_column = column
                break

        if player_column is None:
            st.warning("Player-name column not found.")

        else:
            player_names = (
                player_df[player_column]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            if not player_names:
                st.warning("No player names available.")

            else:
                selected_player = st.selectbox(
                    "Select Player",
                    player_names
                )

                selected_data = player_df[
                    player_df[player_column].astype(str)
                    == selected_player
                ]

                st.subheader("Player Statistics")

                st.dataframe(
                    selected_data,
                    use_container_width=True,
                    hide_index=True
                )

                numeric_columns = selected_data.select_dtypes(
                    include=["number"]
                ).columns.tolist()

                rating_score = 0

                for column in numeric_columns:
                    value = pd.to_numeric(
                        selected_data[column],
                        errors="coerce"
                    ).fillna(0).sum()

                    column_name = column.lower()

                    if "run" in column_name:
                        rating_score += min(value / 10, 40)

                    elif "six" in column_name:
                        rating_score += min(value * 2, 20)

                    elif "four" in column_name:
                        rating_score += min(value, 20)

                    elif "wicket" in column_name:
                        rating_score += min(value * 2, 20)

                rating_score = int(min(rating_score, 100))

                if rating_score >= 80:
                    superhero = "SUPER LEGEND 🦸"

                elif rating_score >= 60:
                    superhero = "MATCH WINNER ⚡"

                elif rating_score >= 40:
                    superhero = "STAR PLAYER 🌟"

                elif rating_score >= 20:
                    superhero = "RISING PLAYER 🚀"

                else:
                    superhero = "BEGINNER HERO 🏏"

                st.markdown(
                    f'<div class="score-card">'
                    f'<h2>{selected_player}</h2>'
                    f'<h1>{rating_score}/100</h1>'
                    f'<h2>{superhero}</h2>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    "Custom entertainment rating based on available player statistics."
                )

# =====================================
# APPLICATION FOOTER
# =====================================

st.sidebar.divider()
st.sidebar.caption("🏏 IPL Smart Predictor Pro")
st.sidebar.caption("Score estimates are experimental.")
st.sidebar.caption("Historical data and entered match results may be incomplete.")
