import pandas as pd

def load_raw(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

def save_parquet(df: pd.DataFrame, path: str):
    df.to_parquet(path, index=False)
