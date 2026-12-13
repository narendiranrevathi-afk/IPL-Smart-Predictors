import pandas as pd

# Load IPL datasets
matches = pd.read_csv("data/Match_Info.csv")
deliveries = pd.read_csv("data/Ball_By_Ball_Match_Data.csv")
players = pd.read_csv("data/2024_players_details.csv")
teams = pd.read_csv("data/teams_info.csv")

print("================================")
print(" IPL SMART SCORE PREDICTOR")
print("================================")

print("\n1. MATCH INFORMATION")
print("Total Matches:", len(matches))

print("\n2. BALL BY BALL INFORMATION")
print("Total Deliveries:", len(deliveries))

print("\n3. PLAYER INFORMATION")
print("Total Players:", len(players))

print("\n4. TEAM INFORMATION")
print("Total Teams:", len(teams))

print("\nPROJECT DATA LOADED SUCCESSFULLY!")