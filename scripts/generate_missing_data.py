import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'original', 'heart.csv'))
print(f"Original dataset: {df.shape}")

# Target column should NOT have missing values (as per paper)
target_col = 'target'
feature_cols = [c for c in df.columns if c != target_col]

# Split into Train (75%) and Test (25%) — same test set used throughout
train_df, test_df = train_test_split(df, test_size=0.25, random_state=42, stratify=df[target_col])
print(f"Train set: {train_df.shape}, Test set: {test_df.shape}")

# Save test set (used for all evaluations)
test_dir = os.path.join(BASE_DIR, 'data', 'test')
os.makedirs(test_dir, exist_ok=True)
test_df.to_csv(os.path.join(test_dir, 'heart_test.csv'), index=False)
print(f"Saved test set to data/test/heart_test.csv")

# Save complete train set
train_dir = os.path.join(BASE_DIR, 'data', 'train')
os.makedirs(train_dir, exist_ok=True)
train_df.to_csv(os.path.join(train_dir, 'heart_train.csv'), index=False)
print(f"Saved train set to data/train/heart_train.csv")

# Inject MCAR missing data into training set only
missing_proportions = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
missing_dir = os.path.join(BASE_DIR, 'data', 'missing_data')
os.makedirs(missing_dir, exist_ok=True)

train_reset = train_df.reset_index(drop=True)

for prop in missing_proportions:
    df_missing = train_reset.copy()
    n_rows = len(df_missing)
    n_feat = len(feature_cols)
    n_total_cells = n_rows * n_feat
    n_missing = int(np.round(n_total_cells * prop))

    # Randomly select cells to set as NaN (MCAR mechanism)
    all_cells = [(i, col) for i in range(n_rows) for col in feature_cols]
    chosen = np.random.choice(len(all_cells), size=n_missing, replace=False)

    for idx in chosen:
        row, col = all_cells[idx]
        df_missing.at[row, col] = np.nan

    pct = int(prop * 100)
    filename = f'heart_missing_{pct}pct.csv'
    df_missing.to_csv(os.path.join(missing_dir, filename), index=False)

    actual = df_missing[feature_cols].isna().sum().sum()
    print(f"Saved {filename} — {actual}/{n_total_cells} cells missing ({actual/n_total_cells*100:.1f}%)")

print("\nDone! Generated train/test split + 7 missing training datasets.")
