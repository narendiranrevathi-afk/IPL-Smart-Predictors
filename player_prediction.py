import pandas as pd
import numpy as np

# Load historical player statistics
batting = pd.read_csv("data/player_batting_stats.csv")
bowling = pd.read_csv("data/player_bowling_stats.csv")


# Historical name corrections
BATTER_ALIASES = {
    "virat kohli": "V Kohli",
    "rohit sharma": "RG Sharma",
    "ms dhoni": "MS Dhoni"
}

BOWLER_ALIASES = {
    "jasprit bumrah": "JJ Bumrah",
    "rashid khan": "Rashid Khan"
}


def find_batter(name):
    key = str(name).strip().lower()

    historical_name = BATTER_ALIASES.get(key, name)

    matches = batting[
        batting["Batter"].str.lower()
        == str(historical_name).lower()
    ]

    if not matches.empty:
        return matches.iloc[0]

    return None


def find_bowler(name):
    key = str(name).strip().lower()

    historical_name = BOWLER_ALIASES.get(key, name)

    matches = bowling[
        bowling["Bowler"].str.lower()
        == str(historical_name).lower()
    ]

    if not matches.empty:
        return matches.iloc[0]

    return None
    # =========================================
# TEST PLAYER PREDICTION DATABASE
# =========================================

print("\n========== BATTER ANALYSIS ==========")

test_batters = [
    "Virat Kohli",
    "Rohit Sharma",
    "MS Dhoni"
]

for name in test_batters:
    stats = find_batter(name)

    if stats is not None:
        print(
            name,
            "| Runs:", stats["Runs"],
            "| Strike Rate:", round(stats["Strike_Rate"], 2)
        )
    else:
        print(name, "| Data unavailable")


print("\n========== BOWLER ANALYSIS ==========")

test_bowlers = [
    "Jasprit Bumrah",
    "Rashid Khan"
]

for name in test_bowlers:
    stats = find_bowler(name)

    if stats is not None:
        print(
            name,
            "| Wickets:", stats["Wickets"],
            "| Economy:", round(stats["Economy"], 2)
        )
    else:
        print(name, "| Data unavailable")
        # =========================================
# PLAYER-BASED SCORE PREDICTION
# =========================================

def predict_player_based_score(
    playing_xi,
    striker,
    non_striker,
    dismissed_players,
    opposition_bowlers,
    current_runs,
    balls_bowled,
    wickets_lost
):

    total_balls = 120
    balls_remaining = max(0, total_balls - balls_bowled)

    dismissed = set(dismissed_players)

    remaining_batters = [
        player for player in playing_xi
        if player not in dismissed
    ]

    # Get batting strike rates
    strike_rates = []

    for player in remaining_batters:
        stats = find_batter(player)

        if stats is not None:
            strike_rates.append(float(stats["Strike_Rate"]))

    batting_rate = (
        np.mean(strike_rates) / 100
        if strike_rates else 1.25
    )

    # Get opposition bowling economy
    economies = []

    for bowler in opposition_bowlers:
        stats = find_bowler(bowler)

        if stats is not None:
            economies.append(float(stats["Economy"]))

    bowling_rate = (
        np.mean(economies) / 6
        if economies else 1.35
    )

    # Combine batting and bowling strengths
    expected_run_rate = (
        batting_rate * 0.6 + bowling_rate * 0.4
    )

    # Adjust for wickets lost
    wicket_factor = max(
        0.65,
        1 - (wickets_lost * 0.035)
    )

    expected_run_rate *= wicket_factor

    # Estimate remaining runs
    remaining_runs = balls_remaining * expected_run_rate

    predicted_score = current_runs + remaining_runs

    return {
        "Current Score": current_runs,
        "Balls Remaining": balls_remaining,
        "Batters Available": len(remaining_batters),
        "Batting Strength": round(batting_rate * 100, 2),
        "Bowling Economy": round(
            np.mean(economies), 2
        ) if economies else "Unavailable",
        "Predicted Final Score": round(predicted_score)
    }


# =========================================
# TEST THE PREDICTION
# =========================================

playing_xi = [
    "Virat Kohli",
    "Rohit Sharma",
    "MS Dhoni",
    "KL Rahul",
    "Suryakumar Yadav",
    "Hardik Pandya",
    "Ravindra Jadeja",
    "Rashid Khan",
    "Jasprit Bumrah",
    "Mohammed Siraj",
    "Yuzvendra Chahal"
]

dismissed_players = [
    "MS Dhoni",
    "KL Rahul",
    "Hardik Pandya"
]

opposition_bowlers = [
    "Jasprit Bumrah",
    "Rashid Khan",
    "Yuzvendra Chahal"
]

result = predict_player_based_score(
    playing_xi=playing_xi,
    striker="Virat Kohli",
    non_striker="Rohit Sharma",
    dismissed_players=dismissed_players,
    opposition_bowlers=opposition_bowlers,
    current_runs=120,
    balls_bowled=90,
    wickets_lost=3
)

print("\n========== PLAYER-BASED SCORE PREDICTION ==========")

for key, value in result.items():
    print(key, ":", value)
    # =========================================
# SECOND INNINGS WIN PREDICTION
# =========================================

def predict_match_winner(
    target,
    current_runs,
    balls_bowled,
    wickets_lost,
    chasing_xi,
    defending_bowlers
):

    balls_remaining = max(0, 120 - balls_bowled)
    runs_needed = max(0, target - current_runs)

    if runs_needed == 0:
        return {
            "Result": "Chasing team won",
            "Chasing Win Probability": 100
        }

    if balls_remaining == 0 or wickets_lost >= 10:
        return {
            "Result": "Defending team won",
            "Chasing Win Probability": 0
        }

    required_rate = (
        runs_needed * 6 / balls_remaining
    )

    batting_strength = batting_strength_fn(chasing_xi)

    bowling_data = bowling_strength_fn(defending_bowlers)

    if bowling_data is None:
        bowling_economy = 8.5
    else:
        bowling_economy = bowling_data[0]

    batting_rate = batting_strength / 100
    bowling_rate = bowling_economy / 6

    expected_rate = (
        batting_rate * 0.6 +
        bowling_rate * 0.4
    )

    wicket_factor = max(
        0.5,
        1 - wickets_lost * 0.04
    )

    expected_rate *= wicket_factor

    projected_runs = current_runs + (
        balls_remaining * expected_rate
    )

    difference = projected_runs - target

    probability = 50 + difference * 2

    probability = max(0, min(100, probability))

    return {
        "Target": target,
        "Runs Needed": runs_needed,
        "Required Run Rate": round(required_rate, 2),
        "Projected Score": round(projected_runs),
        "Chasing Win Probability": round(probability, 2),
        "Defending Win Probability": round(100 - probability, 2)
    }


def batting_strength_fn(players):

    strike_rates = []

    for player in players:
        stats = find_batter(player)

        if stats is not None:
            strike_rates.append(float(stats["Strike_Rate"]))

    if not strike_rates:
        return 125.0

    return float(np.mean(strike_rates))


def bowling_strength_fn(players):

    economies = []
    wickets = []

    for player in players:
        stats = find_bowler(player)

        if stats is not None:
            economies.append(float(stats["Economy"]))
            wickets.append(float(stats["Wickets"]))

    if not economies:
        return None

    return (
        float(np.mean(economies)),
        float(np.mean(wickets))
    )


# TEST
print("\n========== MATCH WIN PREDICTION ==========")

win_result = predict_match_winner(
    target=180,
    current_runs=100,
    balls_bowled=90,
    wickets_lost=4,
    chasing_xi=playing_xi,
    defending_bowlers=opposition_bowlers
)

for key, value in win_result.items():
    print(key, ":", value)
