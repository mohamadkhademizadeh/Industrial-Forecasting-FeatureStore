import argparse, os, joblib, pandas as pd
from datetime import timedelta

def forecast_prophet(features_path: str, models_dir: str, horizon=24, unit='h'):
    X = pd.read_parquet(features_path)
    out_rows = []
    # assume constant 5-min sampling; build future
    for mid, g in X.groupby('machine_id'):
        m = joblib.load(os.path.join(models_dir, f'{mid}.joblib'))
        last_t = g['ds'].max()
        if unit == 'h':
            steps = int(horizon*60/5)
        else:
            steps = int(horizon)
        future = pd.DataFrame({'ds': pd.date_range(last_t + timedelta(minutes=5), periods=steps, freq='5min')})
        # carry regressors using last known values
        regs = [c for c in g.columns if c.startswith('throughput_')]
        for col in regs:
            future[col] = g[col].iloc[-1]
        fc = m.predict(future)
        for t, yhat in zip(fc['ds'], fc['yhat']):
            out_rows.append(dict(machine_id=mid, timestamp=t, yhat=float(yhat)))
    return pd.DataFrame(out_rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='data/features/features.parquet')
    ap.add_argument('--models_dir', default='models/prophet')
    ap.add_argument('--horizon', type=int, default=24)
    ap.add_argument('--unit', type=str, default='h')
    ap.add_argument('--out', default='data/forecasts.csv')
    args = ap.parse_args()
    df = forecast_prophet(args.features, args.models_dir, args.horizon, args.unit)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print("Wrote", args.out, "rows:", len(df))
