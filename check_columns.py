import pandas as pd

deliveries = pd.read_csv(
    "data/Ball_By_Ball_Match_Data.csv"
)

print("BALL BY BALL COLUMN NAMES:")
print(deliveries.columns.tolist())