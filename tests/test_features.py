import pandas as pd
from utils.features import build_features

def test_build_features_shapes():
    # tiny mock data
    df = pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=20, freq='5min'),
        'machine_id': ['M01']*20,
        'throughput': range(20),
        'temp_c': 45,
        'vibration': 1.0,
    })
    X = build_features(df, lags=[1,2], rolls=[{'window':3,'funcs':['mean']}])
    assert {'throughput_lag1','throughput_lag2','throughput_roll3_mean'}.issubset(set(X.columns))
