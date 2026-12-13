import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load cleaned IPL data
df = pd.read_csv("data/cleaned_deliveries.csv")

# Prepare match and innings data
df = df.sort_values(["ID", "Innings", "Overs", "BallNumber"])

# Calculate cumulative runs at each delivery
df["CurrentScore"] = df.groupby(
    ["ID", "Innings"]
)["TotalRun"].cumsum()

# Calculate balls bowled
df["BallCount"] = df.groupby(
    ["ID", "Innings"]
).cumcount() + 1

# Calculate wickets lost
df["WicketsLost"] = df.groupby(
    ["ID", "Innings"]
)["IsWicketDelivery"].cumsum()

# Create prediction dataset
df["FinalScore"] = df.groupby(
    ["ID", "Innings"]
)["TotalRun"].transform("sum")

# Keep useful columns
data = df[[
    "CurrentScore",
    "BallCount",
    "WicketsLost",
    "FinalScore"
]].copy()

# Remove invalid rows
data = data[data["BallCount"] > 0]
data = data.dropna()

# Features and target
X = data[["CurrentScore", "BallCount", "WicketsLost"]]
y = data["FinalScore"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("IPL SCORE PREDICTION MODEL")
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Example prediction
example = pd.DataFrame(
    [[120, 90, 4]],
    columns=["CurrentScore", "BallCount", "WicketsLost"]
)

predicted_score = model.predict(example)

print("\nExample Prediction")
print("Current Score: 120")
print("Balls Bowled: 90")
print("Wickets Lost: 4")
print("Predicted Final Score:", round(predicted_score[0], 2))
import joblib

joblib.dump(model, "ipl_score_model.pkl")
print("Model saved successfully!")
import pandas as pd

df = pd.read_csv("data/cleaned_deliveries.csv")

print("COLUMNS:")
print(df.columns.tolist())

print("\nFIRST 5 ROWS:")
print(df.head())
print("\n========== MATCH INFORMATION ==========")

print("Total matches:", df["ID"].nunique())

print("\nInnings available:")
print(df["Innings"].value_counts())

match_id = df["ID"].iloc[0]
match = df[df["ID"] == match_id]

print("\nSample Match ID:", match_id)

for innings in sorted(match["Innings"].dropna().unique()):
    data = match[match["Innings"] == innings]

    print("\nINNINGS:", innings)
    print("Batting Team:", data["BattingTeam"].iloc[0])
    print("Total Runs:", data["TotalRun"].sum())
    print("Batters:", data["Batter"].nunique())
    print("Bowlers:", data["Bowler"].nunique())

    print("Player Names:")
    print(data["Batter"].dropna().unique().tolist())
    print("\n========== PLAYER PERFORMANCE ANALYSIS ==========")

match_id = 501208
match = df[df["ID"] == match_id]

for innings in [1, 2]:
    data = match[match["Innings"] == innings]

    print(f"\n========== INNINGS {innings} ==========")

    batting = data.groupby("Batter").agg(
        Runs=("BatsmanRun", "sum"),
        Balls=("BallNumber", "count")
    )

    print("\nBATSMEN:")
    print(batting)

    dismissed = data["PlayerOut"].dropna().unique().tolist()
    print("\nDISMISSED PLAYERS:", dismissed)

    bowling = data.groupby("Bowler").agg(
        Runs=("TotalRun", "sum"),
        Wickets=("PlayerOut", "count")
    )

    print("\nBOWLING:")
    print(bowling)
    print("\n========== DATASET DETAILS ==========")

print("\nEXTRA TYPES:")
print(df["ExtraType"].value_counts(dropna=False))

print("\nDISMISSAL TYPES:")
print(df["Kind"].value_counts(dropna=False))

print("\nWICKET DELIVERY VALUES:")
print(df["IsWicketDelivery"].value_counts(dropna=False))

print("\nUNIQUE BATTERS:", df["Batter"].nunique())
print("UNIQUE BOWLERS:", df["Bowler"].nunique())
# =========================================
# PLAYER PERFORMANCE DATABASE
# =========================================

import numpy as np

# Batting statistics
batting = df.groupby("Batter").agg(
    Runs=("BatsmanRun", "sum"),
    Balls=("Batter", "count"),
    Matches=("ID", "nunique")
).reset_index()

# Wides are not counted as balls faced
wide = df["ExtraType"].fillna("").str.contains("wide")

batting["Balls_Faced"] = (
    df.assign(Ball_Faced=(~wide).astype(int))
      .groupby("Batter")["Ball_Faced"].sum()
      .values
)

batting["Strike_Rate"] = (
    batting["Runs"] / batting["Balls_Faced"].replace(0, np.nan) * 100
).fillna(0)

# Bowling statistics
bowling = df.groupby("Bowler").agg(
    Runs_Conceded=("TotalRun", "sum"),
    Deliveries=("Bowler", "count"),
    Matches=("ID", "nunique")
).reset_index()

# Wickets credited to the bowler
bowler_wicket_types = [
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket"
]

bowling["Wickets"] = (
    df.assign(
        Bowler_Wicket=df["Kind"].isin(bowler_wicket_types).astype(int)
    )
    .groupby("Bowler")["Bowler_Wicket"]
    .sum()
    .values
)

# Exclude byes, legbyes and penalty runs from bowler's runs
excluded = df["ExtraType"].fillna("").str.contains(
    "byes|legbyes|penalty"
)

bowling["Runs_Conceded"] = (
    df["TotalRun"] - df["TotalRun"].where(excluded, 0)
).groupby(df["Bowler"]).sum().values

# Exclude wides and no-balls from legal deliveries
illegal = df["ExtraType"].fillna("").str.contains("wide|noball")

bowling["Legal_Balls"] = (
    df.assign(Legal=(~illegal).astype(int))
      .groupby("Bowler")["Legal"].sum()
      .values
)

bowling["Overs"] = bowling["Legal_Balls"] / 6

bowling["Economy"] = (
    bowling["Runs_Conceded"] / bowling["Overs"].replace(0, np.nan)
).fillna(0)

# Save results
batting.to_csv("data/player_batting_stats.csv", index=False)
bowling.to_csv("data/player_bowling_stats.csv", index=False)

print("\nPLAYER DATABASE CREATED!")
print("\nTOP 10 BATTERS:")
print(batting.sort_values("Runs", ascending=False).head(10).to_string(index=False))

print("\nTOP 10 BOWLERS:")
print(bowling.sort_values("Wickets", ascending=False).head(10).to_string(index=False))

# =========================================
# CHECK PLAYER NAME MATCHING
# =========================================

squads = pd.read_csv("ipl_2026_data/squads.csv")

batting_stats = pd.read_csv("data/player_batting_stats.csv")
bowling_stats = pd.read_csv("data/player_bowling_stats.csv")

historical_players = set(batting_stats["Batter"].str.lower())
historical_bowlers = set(bowling_stats["Bowler"].str.lower())

squads["Player_Key"] = squads["Player"].str.strip().str.lower()

squads["Batting_Data_Available"] = (
    squads["Player_Key"].isin(historical_players)
)

squads["Bowling_Data_Available"] = (
    squads["Player_Key"].isin(historical_bowlers)
)

print("\n========== SQUAD MATCHING ==========")

print("Total squad players:", len(squads))

print(
    "Exact batting matches:",
    squads["Batting_Data_Available"].sum()
)

print(
    "Exact bowling matches:",
    squads["Bowling_Data_Available"].sum()
)

print("\nPLAYERS WITHOUT EXACT BATTING MATCH:")
print(
    squads.loc[
        ~squads["Batting_Data_Available"], "Player"
    ].head(20).to_list()
)
# =========================================
# SMART PLAYER NAME MATCHING
# =========================================

def player_key(name):
    parts = str(name).lower().strip().split()

    if len(parts) < 2:
        return ""

    return parts[0][0] + " " + parts[-1]

historical_names = batting_stats["Batter"].dropna().tolist()

historical_lookup = {}

for name in historical_names:
    key = player_key(name)
    historical_lookup.setdefault(key, []).append(name)

print("\n========== SMART NAME MATCHING ==========")

for player in squads["Player"].dropna():
    key = player_key(player)
    candidates = historical_lookup.get(key, [])

    if candidates:
        print(f"{player} --> {candidates}")