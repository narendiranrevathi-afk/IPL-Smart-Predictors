import pandas as pd
import matplotlib.pyplot as plt

# Load IPL match dataset
matches = pd.read_csv("data/Match_Info.csv")

# Display first five rows
print("IPL MATCH DATA")
print(matches.head())

# Display dataset columns
print("\nColumn Names:")
print(matches.columns.tolist())

print("\nTotal Matches:", len(matches))

# Graph 1: Total IPL Matches

plt.figure(figsize=(8, 5))

plt.bar(["IPL Matches"], [len(matches)])

plt.title("Total IPL Matches")
plt.ylabel("Number of Matches")

plt.show()

# Graph 2: Matches played by each team

team_matches = pd.concat([
    matches["team1"],
    matches["team2"]
]).value_counts()

plt.figure(figsize=(12, 6))

team_matches.plot(kind="bar")

plt.title("Matches Played by Each IPL Team")
plt.xlabel("IPL Teams")
plt.ylabel("Number of Matches")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()

# Top 10 players by total runs

deliveries = pd.read_csv("data/Ball_By_Ball_Match_Data.csv")

player_runs = deliveries.groupby("Batter")["BatsmanRun"].sum()

top_players = player_runs.sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))
top_players.plot(kind="bar")

plt.title("Top 10 IPL Run Scorers")
plt.xlabel("Players")
plt.ylabel("Total Runs")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Total runs scored by each team

team_runs = deliveries.groupby("BattingTeam")["TotalRun"].sum()

top_teams = team_runs.sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))
top_teams.plot(kind="bar")

plt.title("Top 10 IPL Teams by Total Runs")
plt.xlabel("Teams")
plt.ylabel("Total Runs")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()