# src/data_preprocessing.py
import pandas as pd
import os
import re
from sklearn.model_selection import train_test_split

def clean_column_name(col):
    """Remove special characters, lowercase, replace spaces with underscores"""
    col = col.strip().lower()
    col = re.sub(r'[^\w\s]', '', col)
    col = col.replace(' ', '_')
    return col

def preprocess_extended_clinical_data(input_path, output_path):
    df = pd.read_csv(input_path)

    # Clean column names
    df.columns = [clean_column_name(col) for col in df.columns]

    # Handle binary (yes/no) columns
    binary_cols = [col for col in df.columns if df[col].dtype == object and df[col].nunique() <= 3]

    for col in binary_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()
        df[col] = df[col].replace({
            'es': 1, 'yes': 1, 'y': 1, '1': 1,
            'no': 0, '0': 0, '-': 0, 'nan': 0
        })
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    if 'label' in df.columns:
        df.rename(columns={'label': 'target'}, inplace=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[✅] Processed clinical dataset saved to: {output_path}")
    print(f"[ℹ️] Shape: {df.shape} | Columns: {list(df.columns)}")


def load_and_split_data(processed_path, test_size=0.2, random_state=42):
    df = pd.read_csv(processed_path)

    # ✅ Use only selected 3 features
    INPUT_FEATURES = ["age", "wbc", "rbc"]
    X = df[INPUT_FEATURES]
    y = df['target']

    return train_test_split(X, y, test_size=test_size, random_state=random_state)

if __name__ == "__main__":
    preprocess_extended_clinical_data(
        input_path="data/raw/Data_Sheet_1.csv",
        output_path="data/processed/clinical_data.csv"
    )
