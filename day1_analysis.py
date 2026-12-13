import pandas as pd

# Load datasets
matches = pd.read_csv("data/Match_Info.csv")
deliveries = pd.read_csv("data/Ball_By_Ball_Match_Data.csv")
players = pd.read_csv("data/2024_players_details.csv")
teams = pd.read_csv("data/teams_info.csv")

print("===== IPL DATA ANALYSIS =====")

# 1. Match dataset
print("\n1. MATCH DATA")
print("Rows:", len(matches))
print("Columns:", matches.columns.tolist())
print(matches.head(5))

# 2. Ball-by-ball dataset
print("\n2. BALL BY BALL DATA")
print("Rows:", len(deliveries))
print("Columns:", deliveries.columns.tolist())
print(deliveries.head(5))

# 3. Player dataset
print("\n3. PLAYER DATA")
print("Rows:", len(players))
print("Columns:", players.columns.tolist())
print(players.head(5))

# 4. Team dataset
print("\n4. TEAM DATA")
print("Rows:", len(teams))
print("Columns:", teams.columns.tolist())
print(teams.head(5))

# 5. Missing values
print("\n5. MISSING VALUES")
print("Match data:")
print(matches.isnull().sum())

print("\nDelivery data:")
print(deliveries.isnull().sum())

print("\n===== ANALYSIS COMPLETED =====")