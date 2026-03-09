# Predict with the saved RandomForest model
import argparse
import joblib
import pandas as pd
import numpy as np

def make_time_features(df, datetime_col):
    dt = pd.to_datetime(df[datetime_col])
    df = df.copy()
    df['year'] = dt.dt.year
    df['month'] = dt.dt.month
    df['day'] = dt.dt.day
    df['hour'] = dt.dt.hour
    df['dayofweek'] = dt.dt.dayofweek
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
    df['month_sin'] = np.sin(2*np.pi*(df['month']-1)/12)
    df['month_cos'] = np.cos(2*np.pi*(df['month']-1)/12)
    return df

def main(args):
    model = joblib.load(args.model)
    df = pd.read_csv(args.data)

    # If datetime column exists, build time features
    if 'datetime' in [c.lower() for c in df.columns]:
        # find the exact column name with case-insensitive match
        dt_col = [c for c in df.columns if c.lower() == 'datetime'][0]
        df = make_time_features(df, dt_col)

    # Expected default features (match training script)
    feature_cols = [
        'temperature','solar_radiation','wind_speed','humidity',
        'year','month','day','hour','dayofweek','is_weekend',
        'hour_sin','hour_cos','month_sin','month_cos'
    ]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    X = df[feature_cols].values
    preds = model.predict(X)
    out = df.copy()
    out['predicted_power'] = preds
    out.to_csv(args.out, index=False)
    print(f"Saved predictions → {args.out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to rf_model.joblib")
    ap.add_argument("--data", required=True, help="CSV with features (or raw incl. datetime)")
    ap.add_argument("--out", default="predictions.csv", help="Output CSV path")
    args = ap.parse_args()
    main(args)
