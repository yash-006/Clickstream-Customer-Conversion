# scripts/check_columns.py
import pandas as pd
import sys

try:
    df = pd.read_csv("data/raw/train.csv")
except FileNotFoundError:
    print("ERROR: data/raw/train.csv not found. Put train.csv into data/raw/ and try again.")
    sys.exit(1)

print("✅ Columns in data/raw/train.csv:\n", df.columns.tolist())
print("\n🔹 First 5 rows:\n", df.head().to_string())
