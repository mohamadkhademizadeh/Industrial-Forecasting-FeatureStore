import argparse, yaml
from utils.io import load_raw, save_parquet
from utils.features import build_features

def main(args):
    cfg = yaml.safe_load(open(args.config,'r'))
    df = load_raw(args.in_csv)
    X = build_features(df, target=cfg['features']['target'], lags=cfg['features']['lags'], rolls=cfg['features']['rolls'])
    save_parquet(X, args.out)
    print(f"Wrote features -> {args.out}; shape={X.shape}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--in_csv', default='data/raw/sensors.csv')
    ap.add_argument('--out', default='data/features/features.parquet')
    ap.add_argument('--config', default='configs/defaults.yaml')
    args = ap.parse_args()
    main(args)
