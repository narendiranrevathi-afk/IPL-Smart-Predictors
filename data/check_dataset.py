import pandas as pd
import os

# Get the folder where this Python file is located
folder = os.path.dirname(os.path.abspath(__file__))

# Load CSV from the same folder
csv_path = os.path.join(
    folder,
    "Ball_By_Ball_Match_Data.csv"
)

df = pd.read_csv(csv_path)

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST 5 ROWS:")
print(df.head().to_string())

print("\nDATA TYPES:")
print(df.dtypes)