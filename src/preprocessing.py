# src/preprocessing.py

"""
Simple preprocessing utilities for the Airbnb Dynamic Pricing Engine.
This module provides functions to:
 - load raw data
 - basic cleaning
 - simple feature extraction (amenities, host dates)
 - encoding categoricals
 - scaling numerics
 - save processed dataset
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_raw(path):
    """Load raw CSV into DataFrame."""
    return pd.read_csv(path)


def basic_cleaning(df):
    """Basic cleaning: strip strings, convert log_price, handle numerics."""
    df = df.copy()

    # Convert log_price to price if exists
    if 'log_price' in df.columns and 'price' not in df.columns:
        df['price'] = np.expm1(df['log_price'])

    # Convert numeric-like columns
    numeric_cols = ['bathrooms', 'bedrooms', 'beds', 'accommodates',
                    'number_of_reviews', 'review_scores_rating']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Convert host_response_rate (e.g. "95%")
    if 'host_response_rate' in df.columns:
        df['host_response_rate'] = df['host_response_rate'].str.replace('%', '', regex=False).astype(float) / 100

    return df


def parse_amenities(df, top_k=10):
    """Extract top-k amenities as binary flags."""
    if 'amenities' not in df.columns:
        return df

    all_amenities = df['amenities'].dropna().str.replace('{', '').str.replace('}', '').str.replace('"', '').str.split(',')
    flat = [a.strip().lower().replace(' ', '_') for sublist in all_amenities for a in sublist]
    top = pd.Series(flat).value_counts().head(top_k).index.tolist()

    for a in top:
        df[f'amen_{a}'] = df['amenities'].str.contains(a, case=False, na=False).astype(int)

    return df


def process_host_dates(df):
    """Add features from host_since, first_review, last_review."""
    today = pd.Timestamp.today()
    for col in ['host_since', 'first_review', 'last_review']:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

    if 'host_since' in df.columns:
        df['host_years'] = (today - df['host_since']).dt.days / 365

    if 'last_review' in df.columns:
        df['days_since_last_review'] = (today - df['last_review']).dt.days

    return df


def encode_categoricals(df, categorical_cols):
    """Label encode simple categorical columns."""
    encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = df[col].fillna('NA').astype(str)
            df[col] = le.fit_transform(df[col])
            encoders[col] = le
    return df, encoders


def scale_numerics(df, numeric_cols):
    """Standard scale numeric columns."""
    scalers = {}
    for col in numeric_cols:
        if col in df.columns:
            sc = StandardScaler()
            df[col] = sc.fit_transform(df[[col]].fillna(0))
            scalers[col] = sc
    return df, scalers


def save_processed(df, path):
    """Save processed data as CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def preprocess_data(df):
    """
    Full preprocessing pipeline.
    Returns processed DataFrame.
    """
    df = basic_cleaning(df)
    df = parse_amenities(df, top_k=10)
    df = process_host_dates(df)
    df, _ = encode_categoricals(df, ['property_type', 'room_type'])
    df, _ = scale_numerics(df, ['accommodates', 'beds', 'bathrooms'])
    return df


# Quick run example
if __name__ == "__main__":
    example_path = 'data/raw/Airbnb_Data.csv'
    if os.path.exists(example_path):
        df = load_raw(example_path)
        df = preprocess_data(df)
        save_processed(df, 'data/processed/airbnb_processed.csv')
        print("✅ Processed data saved!")
    else:
        print("❌ Dataset not found at", example_path)
