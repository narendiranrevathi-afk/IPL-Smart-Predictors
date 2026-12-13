import pandas as pd

# Load IPL ball-by-ball dataset
deliveries = pd.read_csv("data/Ball_By_Ball_Match_Data.csv")

print("ORIGINAL DATA")
print("Total rows:", len(deliveries))

# Check missing values
print("\nMISSING VALUES")
print(deliveries.isnull().sum())

# Remove duplicate rows
deliveries = deliveries.drop_duplicates()

# Fill missing values in important columns
deliveries["BatsmanRun"] = deliveries["BatsmanRun"].fillna(0)
deliveries["ExtrasRun"] = deliveries["ExtrasRun"].fillna(0)
deliveries["TotalRun"] = deliveries["TotalRun"].fillna(0)

# Create total score for each match and innings
match_scores = deliveries.groupby(
    ["ID", "Innings"]
)["TotalRun"].sum().reset_index()

match_scores.rename(
    columns={"TotalRun": "TotalScore"},
    inplace=True
)

print("\nCLEANED DATA")
print("Total rows:", len(deliveries))

print("\nMATCH INNINGS SCORES")
print(match_scores.head(10))

# Save cleaned data
deliveries.to_csv("data/cleaned_deliveries.csv", index=False)
match_scores.to_csv("data/match_scores.csv", index=False)

print("\nDay 3 preprocessing completed!")