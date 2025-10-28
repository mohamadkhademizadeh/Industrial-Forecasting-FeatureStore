import pandas as pd
import numpy as np
from typing import List, Dict

def build_features(df: pd.DataFrame, target='throughput', lags=[1,2,3,6,12], rolls=[{'window':6,'funcs':['mean','std']}], freq='5min') -> pd.DataFrame:
    df = df.sort_values(['machine_id','timestamp']).copy()
    # per-machine features
    feats = []
    for mid, g in df.groupby('machine_id', sort=False):
        g = g.set_index('timestamp').asfreq(freq).interpolate().reset_index()
        for l in lags:
            g[f'{target}_lag{l}'] = g[target].shift(l)
        for spec in rolls:
            w = spec['window']; funcs = spec['funcs']
            for f in funcs:
                g[f'{target}_roll{w}_{f}'] = getattr(g[target].rolling(w), f)()
        g['ds'] = g['timestamp']              # Prophet-friendly
        g['y'] = g[target]
        g['machine_id'] = mid
        feats.append(g)
    X = pd.concat(feats, ignore_index=True)
    X = X.dropna().reset_index(drop=True)
    return X
