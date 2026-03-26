"""
Data Cleaning Script for Weather Prediction Project

Handles:
- Missing values
- Duplicates
- Outliers
- Data type conversions
- Invalid values
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent


def load_dataset(folder):
    """Load train and test datasets."""
    base = PROJECT_ROOT / f"data/{folder}"
    train = pd.read_csv(base / "train.csv")
    test = pd.read_csv(base / "test.csv")
    return train, test


def report_missing(df, name):
    """Report missing values."""
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print(f"\n  Missing values in {name}:")
        for col, count in missing.items():
            pct = count / len(df) * 100
            print(f"    {col}: {count} ({pct:.1f}%)")
    else:
        print(f"\n  No missing values in {name}")


def report_duplicates(df, name):
    """Report duplicate rows."""
    dups = df.duplicated().sum()
    if dups > 0:
        print(f"  Duplicates in {name}: {dups} rows")
    else:
        print(f"  No duplicates in {name}")


def detect_outliers_iqr(series, factor=1.5):
    """Detect outliers using IQR method."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return (series < lower) | (series > upper)


def report_outliers(df, name, numeric_cols):
    """Report outliers in numeric columns."""
    print(f"\n  Outliers in {name} (IQR method):")
    for col in numeric_cols[:10]:  # Limit to first 10 columns
        outliers = detect_outliers_iqr(df[col])
        count = outliers.sum()
        if count > 0:
            pct = count / len(df) * 100
            print(f"    {col}: {count} ({pct:.1f}%)")


def fill_missing(df, strategy='median'):
    """Fill missing values."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if df[col].isnull().any():
            if strategy == 'median':
                df[col].fillna(df[col].median(), inplace=True)
            elif strategy == 'mean':
                df[col].fillna(df[col].mean(), inplace=True)
            elif strategy == 'zero':
                df[col].fillna(0, inplace=True)

    # Fill categorical with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    return df


def remove_duplicates(df):
    """Remove duplicate rows."""
    return df.drop_duplicates()


def cap_outliers(df, numeric_cols, factor=1.5):
    """Cap outliers to IQR bounds."""
    df = df.copy()
    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        df[col] = df[col].clip(lower, upper)
    return df


def validate_ranges(df, validations):
    """Validate that values are within expected ranges."""
    issues = []
    for col, (min_val, max_val) in validations.items():
        if col in df.columns:
            invalid = (df[col] < min_val) | (df[col] > max_val)
            if invalid.any():
                issues.append(f"  {col}: {invalid.sum()} values outside [{min_val}, {max_val}]")
    return issues


def clean_dataset(folder, name, target_cols, validations=None):
    """Clean a dataset."""
    print(f"\n{'='*60}")
    print(f"Cleaning: {name}")
    print('='*60)

    train, test = load_dataset(folder)

    print(f"\nOriginal shape: train={train.shape}, test={test.shape}")

    # Report issues
    report_missing(train, "train")
    report_missing(test, "test")
    report_duplicates(train, "train")
    report_duplicates(test, "test")

    # Get numeric columns (excluding targets for outlier detection)
    numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in target_cols + ['location_id']]

    report_outliers(train, "train", feature_cols)

    # Validate ranges if provided
    if validations:
        print("\n  Range validation:")
        issues = validate_ranges(train, validations)
        for issue in issues:
            print(issue)
        if not issues:
            print("  All values within expected ranges")

    # Clean data
    print("\nCleaning...")

    # Fill missing values
    train = fill_missing(train, strategy='median')
    test = fill_missing(test, strategy='median')

    # Remove duplicates
    train_before = len(train)
    train = remove_duplicates(train)
    if train_before != len(train):
        print(f"  Removed {train_before - len(train)} duplicate rows from train")

    test_before = len(test)
    test = remove_duplicates(test)
    if test_before != len(test):
        print(f"  Removed {test_before - len(test)} duplicate rows from test")

    # Drop unnamed columns
    train = train.loc[:, ~train.columns.str.startswith('Unnamed')]
    test = test.loc[:, ~test.columns.str.startswith('Unnamed')]

    print(f"\nCleaned shape: train={train.shape}, test={test.shape}")

    # Save cleaned data
    base = PROJECT_ROOT / f"data/{folder}"
    train.to_csv(base / "train.csv", index=False)
    test.to_csv(base / "test.csv", index=False)
    print(f"Saved cleaned data to {base}")

    return train, test


def main():
    # Savanna Preserve
    clean_dataset(
        folder='savanna_preserve',
        name='Savanna Preserve',
        target_cols=['temp_actual', 'humid_actual'],
        validations={
            'temp_actual': (-10, 50),      # Temperature in Celsius
            'humid_actual': (0, 100),       # Humidity percentage
        }
    )

    # Clean Urban Air
    clean_dataset(
        folder='clean_urban_air',
        name='Clean Urban Air',
        target_cols=['us_aqi'],
        validations={
            'us_aqi': (0, 500),            # AQI range
        }
    )

    # Resilient Fields
    clean_dataset(
        folder='resilient_fields',
        name='Resilient Fields',
        target_cols=['irrad_actual', 'precip_actual'],
        validations={
            'irrad_actual': (0, 1500),     # Irradiance W/m2
            'precip_actual': (0, 100),      # Precipitation mm
        }
    )

    print("\n" + "="*60)
    print("Data cleaning complete!")
    print("="*60)


if __name__ == "__main__":
    main()
