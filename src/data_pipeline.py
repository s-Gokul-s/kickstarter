import pandas as pd
import numpy as np

# Load raw dataset
raw_data_path = '../data/raw/kickstarter_with_target.csv'
df = pd.read_csv(raw_data_path)

# Columns to keep
columns_to_keep = [
    'goal_usd', 'name', 'name_length', 
    'duration', 'start_month', 'end_month',
    'main_category', 'country', 'Success_Status'  # target
]
df = df[columns_to_keep]

# Sample 40k rows
df_sampled = df.sample(n=40000, random_state=42)

# Fill missing values
df_sampled['goal_usd'] = df_sampled['goal_usd'].fillna(df_sampled['goal_usd'].median())
df_sampled['name_length'] = df_sampled['name_length'].fillna(df_sampled['name_length'].median())
df_sampled['duration'] = df_sampled['duration'].fillna(df_sampled['duration'].median())
df_sampled['start_month'] = df_sampled['start_month'].fillna(df_sampled['start_month'].median())
df_sampled['end_month'] = df_sampled['end_month'].fillna(df_sampled['end_month'].median())
df_sampled['main_category'] = df_sampled['main_category'].fillna('Unknown')
df_sampled['country'] = df_sampled['country'].fillna('Unknown')
df_sampled['name'] = df_sampled['name'].fillna('')

# One-hot encode categorical features
df_sampled = pd.get_dummies(df_sampled, columns=['main_category', 'country'], drop_first=True)

# Save preprocessed dataset
processed_path = '../data/processed/processed_data_40k.csv'
df_sampled.to_csv(processed_path, index=False)
print(f"Preprocessed dataset saved to {processed_path}")
