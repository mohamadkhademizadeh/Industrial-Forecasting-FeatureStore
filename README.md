# Industrial-Forecasting-FeatureStore

End-to-end **Time Series Forecasting + Feature Store** starter for industrial signals (temp, vibration, throughput).
- Synthetic **data generator** (multi-machine)
- Lightweight **feature store** (parquet) with lag/rolling features (+ optional Feast repo scaffold)
- **Prophet** and **NeuralProphet** trainers
- **Streamlit dashboard** for live exploration & forecasts
- Simple pipelines to simulate **daily jobs** (generate → featurize → train → forecast)

> Built to showcase data engineering + ML forecasting + light MLOps in one repo.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Generate 14 days of 5-min data for 3 machines
python data_sim/generate.py --out data/raw/sensors.csv --days 14 --freq "5min" --machines 3

# 2) Build features (lags/rolling stats to parquet)
python pipelines/build_features.py --in_csv data/raw/sensors.csv --out data/features/features.parquet

# 3a) Train Prophet per machine
python models/train_prophet.py --features data/features/features.parquet --out models/prophet

# 3b) (Optional) Train NeuralProphet per machine
python models/train_neuralprophet.py --features data/features/features.parquet --out models/neuralprophet

# 4) Produce next-24h forecasts
python models/forecast.py --features data/features/features.parquet --models_dir models/prophet --horizon 24 --unit h --out data/forecasts.csv

# 5) Explore in the dashboard
streamlit run app/streamlit_dashboard.py
```

---

## Repo Layout

```
Industrial-Forecasting-FeatureStore/
├── app/
│   └── streamlit_dashboard.py       # interactive viz + forecast overlay
├── configs/
│   └── defaults.yaml                # feature + model params
├── data/
│   ├── raw/sensors.csv              # synthetic signals (generated)
│   ├── features/features.parquet    # engineered features
│   └── forecasts.csv                # outputs from forecast.py
├── features/feast_repo/             # (optional) Feast repo scaffold
│   ├── feature_store.yaml
│   ├── entities.py
│   └── feature_views.py
├── models/
│   ├── prophet/                     # saved Prophet models one per machine (joblib)
│   └── neuralprophet/               # saved NP models (serialized)
├── pipelines/
│   └── build_features.py            # featurization pipeline
├── data_sim/
│   └── generate.py                  # synthetic data generator
├── scripts/
│   └── schedule.py                  # simple "daily job" runner
├── utils/
│   ├── io.py                        # load/save helpers
│   ├── features.py                  # lags, rolling, joins
│   └── viz.py                       # plotting helpers
├── tests/
│   └── test_features.py             # sanity tests
├── docker/
│   └── docker-compose.yml           # optional (dashboard + file volumes)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Notes
- This repo **does not require Feast** to run; features are stored as parquet.
- A minimal Feast repo scaffold is included under `features/feast_repo/` if you want to migrate to Feast later.
- Forecast targets default to **throughput**; you can switch to temp/vibration easily via parameters.
