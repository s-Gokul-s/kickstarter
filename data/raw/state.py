import pandas as pd
import numpy as np

# Define the input and output file names
INPUT_FILE = 'Kickstarter_projects_Feb19.csv'
OUTPUT_FILE = 'kickstarter_with_target.csv'

# --- 1. Load the Dataset ---
try:
    df = pd.read_csv(INPUT_FILE)
    print(f"Successfully loaded {INPUT_FILE}. Shape: {df.shape}")
except FileNotFoundError:
    print(f"Error: {INPUT_FILE} not found. Please check your file path.")
    exit()

# --- 2. Filter for Final Outcomes ---
# Only include projects with a definitive 'successful' or 'failed' status
final_states = ['successful', 'failed']
df_filtered = df[df['status'].isin(final_states)].copy()

# --- 3. Create the Binary Target Label: 'Success_Status' ---
# This is the target column for your machine learning model.
# 1 = successful
# 0 = failed
df_filtered['Success_Status'] = np.where(
    df_filtered['status'] == 'successful',
    1,  # Success
    0   # Failure
)

print(f"Successfully created the 'Success_Status' target column.")

# --- 4. Verify the New Column ---
print("\nNew Target Column Preview:")
print(df_filtered[['status', 'Success_Status']].head())

# --- 5. Save the Updated DataFrame to a New CSV File ---
# Set index=False to prevent Pandas from writing row numbers (the index) to the file
df_filtered.to_csv(OUTPUT_FILE, index=False)

print(f"\n--- SUCCESS ---")
print(f"File saved to: {OUTPUT_FILE}")
print(f"You can now open '{OUTPUT_FILE}' in Excel. It includes the new 'Success_Status' column.")