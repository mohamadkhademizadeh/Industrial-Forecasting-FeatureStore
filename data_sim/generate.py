import argparse, numpy as np, pandas as pd
from datetime import datetime, timedelta

def generate(days=14, freq='5min', machines=3, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=datetime.now(), periods=int(pd.Timedelta(days=days)/pd.Timedelta(freq)), freq=freq)
    rows = []
    for m in range(1, machines+1):
        base_speed = rng.normal(60, 5)
        # signals
        throughput = base_speed + 10*np.sin(np.linspace(0, 8*np.pi, len(idx))) + rng.normal(0, 2, len(idx))
        temp = 45 + 3*np.sin(np.linspace(0, 6*np.pi, len(idx))) + rng.normal(0, 0.8, len(idx))
        vib = 1.0 + 0.2*np.sin(np.linspace(0, 4*np.pi, len(idx))) + rng.normal(0, 0.05, len(idx))
        # occasional downtime drops
        for _ in range(max(1, len(idx)//600)):
            i = rng.integers(0, len(idx)-20)
            throughput[i:i+20] -= rng.uniform(15, 25)
            vib[i:i+20] += rng.uniform(0.2, 0.5)
            temp[i:i+20] += rng.uniform(1, 3)
        df = pd.DataFrame({
            'timestamp': idx,
            'machine_id': f'M{m:02d}',
            'throughput': throughput.clip(0),
            'temp_c': temp,
            'vibration': vib
        })
        rows.append(df)
    return pd.concat(rows, ignore_index=True)

def main(args):
    df = generate(args.days, args.freq, args.machines, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with {len(df)} rows for {df['machine_id'].nunique()} machines.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=str, default='data/raw/sensors.csv')
    ap.add_argument('--days', type=int, default=14)
    ap.add_argument('--freq', type=str, default='5min')
    ap.add_argument('--machines', type=int, default=3)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    main(args)
