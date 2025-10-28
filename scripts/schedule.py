# A simple 'daily' scheduler that runs the pipeline once now.
# (Use OS cron or CI to call scripts periodically in real life.)
import os, subprocess

def run(cmd):
    print(">", cmd)
    code = subprocess.call(cmd, shell=True)
    if code != 0:
        raise SystemExit(code)

if __name__ == "__main__":
    run("python data_sim/generate.py --out data/raw/sensors.csv --days 14 --freq '5min' --machines 3")
    run("python pipelines/build_features.py --in_csv data/raw/sensors.csv --out data/features/features.parquet")
    run("python models/train_prophet.py --features data/features/features.parquet --out models/prophet")
    run("python models/forecast.py --features data/features/features.parquet --models_dir models/prophet --horizon 24 --unit h --out data/forecasts.csv")
    print("Pipeline complete. Open the dashboard: streamlit run app/streamlit_dashboard.py")
