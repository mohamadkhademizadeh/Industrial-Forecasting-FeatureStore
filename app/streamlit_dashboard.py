import streamlit as st
import pandas as pd, numpy as np, yaml, os
import matplotlib.pyplot as plt

st.set_page_config(page_title="Industrial Forecasting", layout="wide")
st.title("📈 Industrial Forecasting + Feature Store")

with open('configs/defaults.yaml','r') as f:
    CFG = yaml.safe_load(f)

raw_csv = st.sidebar.text_input("Raw CSV", CFG['data']['raw_csv'])
feat_pq = st.sidebar.text_input("Features parquet", CFG['data']['features_parquet'])
forecast_csv = st.sidebar.text_input("Forecast CSV", "data/forecasts.csv")

col1, col2 = st.columns(2)

if not os.path.exists(raw_csv):
    st.warning("No raw data found. Run the generator: `python data_sim/generate.py`")
else:
    raw = pd.read_csv(raw_csv, parse_dates=['timestamp'])
    mid = st.selectbox("Machine", sorted(raw['machine_id'].unique()))
    rf = raw[raw['machine_id']==mid].sort_values('timestamp')

    with col1:
        st.subheader("Throughput (history)")
        fig, ax = plt.subplots()
        ax.plot(rf['timestamp'], rf['throughput'], label='throughput')
        ax.set_xlabel("time"); ax.set_ylabel("units/min"); ax.legend()
        st.pyplot(fig)

    if os.path.exists(forecast_csv):
        fc = pd.read_csv(forecast_csv, parse_dates=['timestamp'])
        fc = fc[fc['machine_id']==mid]
        with col2:
            st.subheader("Forecast (next)")
            fig2, ax2 = plt.subplots()
            ax2.plot(rf['timestamp'].tail(300), rf['throughput'].tail(300), label='history')
            ax2.plot(fc['timestamp'], fc['yhat'], label='forecast')
            ax2.set_xlabel("time"); ax2.set_ylabel("units/min"); ax2.legend()
            st.pyplot(fig2)
    else:
        with col2:
            st.info("No forecasts yet. Train + forecast using scripts in /models.")
