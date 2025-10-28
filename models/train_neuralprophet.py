import argparse, os, pandas as pd, torch
from neuralprophet import NeuralProphet

def train_per_machine(feat_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    X = pd.read_parquet(feat_path)
    for mid, g in X.groupby('machine_id'):
        m = NeuralProphet(n_lags=24, n_forecasts=1)
        m = m.fit(g[['ds','y']], freq='5min', progress=None)
        m.save(os.path.join(out_dir, f'{mid}.np'))  # torch serialized dict
        print('saved NP model', mid)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='data/features/features.parquet')
    ap.add_argument('--out', default='models/neuralprophet')
    args = ap.parse_args()
    train_per_machine(args.features, args.out)
