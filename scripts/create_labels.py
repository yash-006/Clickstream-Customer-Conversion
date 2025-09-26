# scripts/create_labels.py
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def label_sessions(df):
    """
    Heuristic labeling:
    - converted = 1 if any row in the session has page1_main_category == 4 (sale), else 0
    - revenue = sum(price) for rows in session if converted==1 else 0
    Returns:
      session_df: one row per session with session_id, converted, revenue, and session-level aggregates
      row_df: the original dataframe with 'converted' and 'revenue' columns repeated per row
    """
    # Ensure proper dtypes
    df['session_id'] = df['session_id'].astype(str)
    # condition per row for being "sale"
    df['is_sale_row'] = df['page1_main_category'] == 4

    # session-level aggregated values
    session_agg = df.groupby('session_id').agg(
        converted = ('is_sale_row', 'max'),          # max(True/False) -> 1 if any sale
        revenue_raw = ('price', 'sum'),
        clicks = ('order', 'count')
    ).reset_index()

    # revenue heuristic: count revenue only for converted sessions, else 0
    session_agg['converted'] = session_agg['converted'].astype(int)
    session_agg['revenue'] = session_agg['revenue_raw'] * session_agg['converted']

    # Join back to rows: add converted & revenue columns per row
    row_df = df.merge(session_agg[['session_id','converted','revenue']], on='session_id', how='left')

    # drop helper column
    row_df = row_df.drop(columns=['is_sale_row'])

    return session_agg, row_df

def process_file(input_path):
    print(f"Loading {input_path} ...")
    df = pd.read_csv(input_path)
    session_df, row_df = label_sessions(df)
    return session_df, row_df

def main():
    # Train file
    train_path = RAW_DIR / "train.csv"
    if train_path.exists():
        train_sess, train_rows = process_file(train_path)
        train_sess.to_csv(OUT_DIR / "train_sessions_labeled.csv", index=False)
        train_rows.to_csv(OUT_DIR / "train_rows_labeled.csv", index=False)
        print("Saved labeled train files to", OUT_DIR)

        print("\nTrain sessions label distribution:\n", train_sess['converted'].value_counts(normalize=False))
        print("\nTrain sample session rows:\n", train_rows.head().to_string())
    else:
        print("train.csv not found at", train_path)

    # Test file
    test_path = RAW_DIR / "test.csv"
    if test_path.exists():
        test_sess, test_rows = process_file(test_path)
        test_sess.to_csv(OUT_DIR / "test_sessions_labeled.csv", index=False)
        test_rows.to_csv(OUT_DIR / "test_rows_labeled.csv", index=False)
        print("Saved labeled test files to", OUT_DIR)
        print("\nTest sessions label distribution:\n", test_sess['converted'].value_counts(normalize=False))
    else:
        print("test.csv not found at", test_path)

if __name__ == "__main__":
    main()
