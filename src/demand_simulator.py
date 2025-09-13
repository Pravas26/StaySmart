import pandas as pd
import numpy as np

def estimate_booking_prob(df, price_col='price'):
    """
    Estimate simple booking probability based on price
    :param df: DataFrame with price and listing info
    """
    df = df.copy()
    if 'number_of_reviews' in df.columns:
        max_reviews = df['number_of_reviews'].max()
        # Simple normalized probability: more reviews → higher chance
        df['booking_prob'] = df['number_of_reviews'] / (max_reviews + 1)
    else:
        df['booking_prob'] = 0.5  # default
    return df

def simulate_demand_curve(df, price_col='price', prob_col='booking_prob', price_bins=20):
    """
    Simulate average booking probability for different price bins
    """
    df = df.copy()
    min_price, max_price = df[price_col].min(), df[price_col].max()
    bins = np.linspace(min_price, max_price, price_bins)
    demand_data = []

    for p in bins:
        # Average booking probability for listings near price p
        nearby = df[(df[price_col] >= p - (max_price-min_price)/price_bins/2) & 
                    (df[price_col] <= p + (max_price-min_price)/price_bins/2)]
        avg_prob = nearby[prob_col].mean() if len(nearby) > 0 else 0
        demand_data.append({'price': p, 'avg_booking_prob': avg_prob})

    return pd.DataFrame(demand_data)
