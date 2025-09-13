# src/feature_engineering.py

"""
Simple feature engineering utilities for Airbnb Dynamic Pricing Engine.
Functions:
 - geo clustering (KMeans on lat/lon)
 - amenity count features
 - derived features (price per bed, reviews per year)
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

def add_geo_clusters(df, n_clusters=5):
    """Cluster listings by latitude & longitude."""
    df = df.copy()
    if 'latitude' in df.columns and 'longitude' in df.columns:
        coords = df[['latitude','longitude']].dropna()
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        df['geo_cluster'] = kmeans.fit_predict(coords)
    return df

def add_amenity_count(df):
    """Count number of amenities listed per property."""
    if 'amenities' in df.columns:
        df['num_amenities'] = df['amenities'].fillna('{}').apply(lambda x: len(x.replace('{','').replace('}','').split(',')))
    return df

def add_derived_features(df):
    """Add simple derived features like price per bed, reviews per year."""
    df = df.copy()
    if 'price' in df.columns and 'beds' in df.columns:
        df['price_per_bed'] = df['price'] / df['beds'].replace(0,1)
    if 'number_of_reviews' in df.columns and 'host_years' in df.columns:
        df['reviews_per_year'] = df['number_of_reviews'] / df['host_years'].replace(0,1)
    return df

def full_feature_engineering(df):
    """Apply all feature engineering steps."""
    df = add_geo_clusters(df, n_clusters=5)
    df = add_amenity_count(df)
    df = add_derived_features(df)
    return df

# Quick run example
if __name__ == "__main__":
    processed_path = 'data/processed/airbnb_processed.csv'
    if pd.io.common.file_exists(processed_path):
        df = pd.read_csv(processed_path)
        df = full_feature_engineering(df)
        df.to_csv('data/processed/airbnb_features.csv', index=False)
        print("✅ Feature-engineered dataset saved!")
    else:
        print("❌ Processed dataset not found at", processed_path)
