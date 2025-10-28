import argparse, os, joblib, pandas as pd
from prophet import Prophet

def train_per_machine(feat_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    X = pd.read_parquet(feat_path)
    for mid, g in X.groupby('machine_id'):
        m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
        # add regressors if available
        for col in [c for c in g.columns if c.startswith('throughput_lag') or c.startswith('throughput_roll')]:
            m.add_regressor(col)
        m.fit(g[['ds','y'] + [c for c in g.columns if c.startswith('throughput_')]])
        joblib.dump(m, os.path.join(out_dir, f'{mid}.joblib'))
        print('saved model', mid)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='data/features/features.parquet')
    ap.add_argument('--out', default='models/prophet')
    args = ap.parse_args()
    train_per_machine(args.features, args.out)
