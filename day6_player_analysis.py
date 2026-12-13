import pandas as pd
import matplotlib.pyplot as plt

# Load ball-by-ball data
df = pd.read_csv("data/Ball_By_Ball_Match_Data.csv")

# Calculate total runs scored by each player
runs = df.groupby("Batter")["BatsmanRun"].sum()

# Calculate boundaries
fours = df[df["BatsmanRun"] == 4].groupby("Batter").size()
sixes = df[df["BatsmanRun"] == 6].groupby("Batter").size()

# Calculate dismissals
dismissals = df[df["PlayerOut"].notna()].groupby("PlayerOut").size()

# Create player performance table
performance = pd.DataFrame({
    "Total Runs": runs,
    "Fours": fours,
    "Sixes": sixes,
    "Dismissals": dismissals
}).fillna(0)

performance = performance.sort_values(
    by="Total Runs", ascending=False
)

print("IPL PLAYER PERFORMANCE ANALYSIS")
print(performance.head(10))

# Plot top 10 players
top_players = performance.head(10)

plt.figure(figsize=(12, 6))
top_players["Total Runs"].plot(kind="bar")

plt.title("Top 10 IPL Players - Performance")
plt.xlabel("Players")
plt.ylabel("Total Runs")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Save results
performance.to_csv("data/player_performance.csv")

print("\nPlayer analysis completed!")
