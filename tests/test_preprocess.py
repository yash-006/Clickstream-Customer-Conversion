# tests/test_preprocess.py
import pandas as pd
from src.data.preprocess import basic_cleaning

def test_basic_cleaning():
    df = pd.DataFrame({"a":[1, None, None], "b":[None, None, None]})
    cleaned = basic_cleaning(df)
    assert isinstance(cleaned, pd.DataFrame)
