# --------------------------------------------
# Renewable Energy Forecasting Using AI
# Model: Random Forest Regressor
# Clean, robust training script
# --------------------------------------------
import argparse
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------
# Helpers
# ----------------------------
def smart_column_map(df):
    colmap = {c.lower(): c for c in df.columns}
    def find(cands):
        for c in cands:
            if c in colmap:
                return colmap[c]
        return None

    dt_col = find(['datetime','timestamp','date','time'])
    temp_col = find(['temperature','temp'])
    solar_col = find(['solar_radiation','solar','irradiance','ghi'])
    wind_col = find(['wind_speed','wind'])
    hum_col  = find(['humidity','rh'])
    y_col    = find(['power_generated','power','generation','energy_output','output'])

    required = {
        'datetime': dt_col, 'temperature': temp_col, 'solar_radiation': solar_col,
        'wind_speed': wind_col, 'humidity': hum_col, 'y': y_col
    }
    missing = [k for k,v in required.items() if v is None]
    if missing:
        raise ValueError(
            f"Missing required logical columns: {missing}\n"
            f"Found columns: {list(df.columns)}\n"
            "Rename your columns or adjust the mapping logic."
        )
    return required

def make_time_features(df, datetime_col):
    dt = pd.to_datetime(df[datetime_col])
    df = df.copy()
    df['year'] = dt.dt.year
    df['month'] = dt.dt.month
    df['day'] = dt.dt.day
    df['hour'] = dt.dt.hour
    df['dayofweek'] = dt.dt.dayofweek
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    # cyclical encodings
    df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
    df['month_sin'] = np.sin(2*np.pi*(df['month']-1)/12)
    df['month_cos'] = np.cos(2*np.pi*(df['month']-1)/12)
    return df

def time_train_test_split(df, test_ratio=0.2):
    n = len(df)
    split = int(n * (1 - test_ratio))
    return df.iloc[:split].copy(), df.iloc[split:].copy()

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    # compatibility with old scikit-learn: compute RMSE manually
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# ----------------------------
# Main
# ----------------------------
def main(args):
    # Load
    df = pd.read_csv(args.data)
    mapping = smart_column_map(df)

    # Sort by time & standardize columns
    df = df.sort_values(mapping['datetime']).reset_index(drop=True)
    df = df[[mapping['datetime'], mapping['temperature'], mapping['solar_radiation'],
             mapping['wind_speed'], mapping['humidity'], mapping['y']]].copy()
    df.columns = ['datetime','temperature','solar_radiation','wind_speed','humidity','power_generated']

    # Fill missing
    df[['temperature','solar_radiation','wind_speed','humidity','power_generated']] = (
        df[['temperature','solar_radiation','wind_speed','humidity','power_generated']]
        .interpolate(method='linear').ffill().bfill()
    )

    # Feature engineering
    df_feat = make_time_features(df, 'datetime')

    feature_cols = [
        'temperature','solar_radiation','wind_speed','humidity',
        'year','month','day','hour','dayofweek','is_weekend',
        'hour_sin','hour_cos','month_sin','month_cos'
    ]

    # Chronological split
    train_df, test_df = time_train_test_split(df_feat, test_ratio=args.test_ratio)
    X_train, y_train = train_df[feature_cols].values, train_df['power_generated'].values
    X_test,  y_test  = test_df[feature_cols].values,  test_df['power_generated'].values

    # Model
    rf = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth if args.max_depth > 0 else None,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    # Evaluate
    mae, rmse, r2 = evaluate(y_test, y_pred)
    print(f"\n=== Test Performance ===")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R^2  : {r2:.4f}")

    # Save artifacts
    os.makedirs(args.outdir, exist_ok=True)
    model_path = os.path.join(args.outdir, "rf_model.joblib")
    meta = {
        "feature_cols": feature_cols,
        "performance": {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)},
        "note": "Bundle contains only the RandomForest model object."
    }

    # Save only the trained model to avoid dict/predict issues
    joblib.dump(rf, model_path)
    print(f"\nSaved model → {model_path}")

    # Also save meta info separately for reference (json)
    import json
    with open(os.path.join(args.outdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Plots
    plt.figure(figsize=(12,5))
    plt.plot(range(len(y_test)), y_test, label="Actual")
    plt.plot(range(len(y_pred)), y_pred, label="Predicted (RF)")
    plt.title("Forecast vs Actual (Test Set)")
    plt.xlabel("Time Index (test)")
    plt.ylabel("Power Generated")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "forecast_vs_actual.png"), dpi=150)
    plt.close()

    # Feature importance
    importances = rf.feature_importances_
    fi = pd.Series(importances, index=feature_cols).sort_values(ascending=True)

    plt.figure(figsize=(8,6))
    plt.barh(fi.index, fi.values)
    plt.title("Feature Importance (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "feature_importance.png"), dpi=150)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RF model for Renewable Energy Forecasting (AI).")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV data.")
    parser.add_argument("--outdir", type=str, default="artifacts", help="Output directory.")
    parser.add_argument("--test_ratio", type=float, default=0.2, help="Proportion for test split.")
    parser.add_argument("--n_estimators", type=int, default=300, help="Trees in the forest.")
    parser.add_argument("--max_depth", type=int, default=12, help="Max depth (<=0 for None).")
    parser.add_argument("--min_samples_split", type=int, default=2, help="Min samples to split.")
    parser.add_argument("--min_samples_leaf", type=int, default=1, help="Min samples at leaf.")
    args = parser.parse_args()
    main(args)
