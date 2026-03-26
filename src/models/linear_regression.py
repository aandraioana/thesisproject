import pandas as pd
import numpy as np
from sasviya.ml.linear_model import LinearRegression
from sasviya.ml.tree import ForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent


def add_features(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['hour'] = df['date'].dt.hour
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    temp_cols = ['temp_prev_d1', 'temp_prev_d2', 'temp_prev_d3', 'temp_prev_d4', 'temp_prev_d5', 'temp_prev_d6', 'temp_prev_d7']
    humid_cols = ['humid_prev_d1', 'humid_prev_d2', 'humid_prev_d3', 'humid_prev_d4', 'humid_prev_d5', 'humid_prev_d6', 'humid_prev_d7']

    df['temp_trend'] = df['temp_prev_d1'] - df['temp_prev_d5']
    weights = [0.4, 0.25, 0.18, 0.10, 0.07]
    df['temp_weighted'] = sum(w * df[c] for w, c in zip(weights, temp_cols))
    df['humid_mean'] = df[humid_cols].mean(axis=1)
    df['temp_anomaly'] = df['temp_prev_d1'] - df['avg_temp']
    df['anomaly_trend'] = df['temp_anomaly'] * df['temp_trend']

    return df


def load_and_prepare_data():
    base = PROJECT_ROOT / "data/savanna_preserve"
    train_df = pd.read_csv(base / "train.csv")
    test_df = pd.read_csv(base / "test.csv")

    season_map = {"winter": 1, "spring": 2, "summer": 3, "fall": 4, "autumn": 4}
    train_df["season"] = train_df["season"].str.lower().map(season_map)
    test_df["season"] = test_df["season"].str.lower().map(season_map)

    train_df = add_features(train_df)
    test_df = add_features(test_df)

    exclude = ["date", "hour", "location_id", "temp_actual", "humid_actual"]
    feature_cols = [c for c in train_df.columns if c not in exclude and not c.startswith('Unnamed')]

    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df["temp_actual"]
    X_test = test_df[feature_cols].fillna(0)
    y_test = test_df["temp_actual"]

    return X_train, X_test, y_train, y_test, feature_cols


def print_metrics(y_test, y_pred):
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    mae = np.mean(np.abs(y_test - y_pred))
    target_range = y_test.max() - y_test.min()
    acc_10 = np.mean(np.abs(y_test - y_pred) <= target_range * 0.10) * 100

    print(f"\n--- Results ---")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R2:   {r2:.4f}")
    print(f"Accuracy 10%: {acc_10:.1f}%")


def run_linear_regression():
    print("\n" + "=" * 60)
    print("Linear Regression (SAS Viya)")
    print("=" * 60)

    X_train, X_test, y_train, y_test, feature_cols = load_and_prepare_data()
    print(f"Train: {len(X_train)} | Test: {len(X_test)} | Features: {len(feature_cols)}")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # Predict and evaluate
    y_pred = np.array(model.predict(X_test_scaled)).flatten()
    print_metrics(y_test, y_pred)

    # Top features
    print(f"\n--- Top 5 Features ---")
    coef = np.array(model.coef_).flatten()
    top_idx = np.argsort(np.abs(coef))[::-1][:5]
    for i in top_idx:
        print(f"  {feature_cols[i]}: {coef[i]:.4f}")


def run_random_forest():
    """Run Random Forest."""
    print("\n" + "=" * 60)
    print("Random Forest (SAS Viya)")
    print("=" * 60)

    X_train, X_test, y_train, y_test, feature_cols = load_and_prepare_data()
    print(f"Train: {len(X_train)} | Test: {len(X_test)} | Features: {len(feature_cols)}")

    # Train model
    model = ForestRegressor()
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = np.array(model.predict(X_test)).flatten()
    print_metrics(y_test, y_pred)

    # Feature importance
    print(f"\n--- Top 5 Features ---")
    try:
        feat_imp = model.feature_importances_
        if hasattr(feat_imp, 'iloc'):
            # DataFrame format
            feat_imp = feat_imp.sort_values(by=feat_imp.columns[-1], ascending=False)
            for _, row in feat_imp.head(5).iterrows():
                print(f"  {row.iloc[0]}: {row.iloc[-1]:.4f}")
        else:
            importance = np.array(feat_imp).flatten()
            top_idx = np.argsort(importance)[::-1][:5]
            for i in top_idx:
                print(f"  {feature_cols[i]}: {importance[i]:.4f}")
    except Exception:
        print("  (Feature importance not available)")


def main():
    print("\n" + "=" * 60)
    print("MODEL COMPARISON - SAS Viya")
    print("=" * 60)

    run_linear_regression()
    run_random_forest()


if __name__ == "__main__":
    main()
