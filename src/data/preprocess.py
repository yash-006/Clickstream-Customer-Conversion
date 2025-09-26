# src/data/preprocess.py
import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    """Load CSV file as pandas DataFrame."""
    return pd.read_csv(path)

def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Perform basic cleaning: drop empty rows, remove duplicates."""
    df = df.dropna(how="all").reset_index(drop=True)
    df = df.drop_duplicates()
    return df

if __name__ == "__main__":
    df = load_data("data/raw/train.csv")
    df = basic_cleaning(df)
    print(df.info())
    print(df.head(5))
