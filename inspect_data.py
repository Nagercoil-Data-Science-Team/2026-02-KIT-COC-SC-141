import pandas as pd

file_path = "dataset_2026-02-14T04_45_20.305863034Z_DEFAULT_INTEGRATION_IMF.STA_FSIC_13.0.1.csv"

try:
    # Read only the necessary columns to be fast, or read nrows if file is huge
    df = pd.read_csv(file_path, low_memory=False)
    
    print("Unique Countries:")
    print(df['COUNTRY'].unique())
    # Filter for relevant indicators
    keywords = ["z-score", "regulatory capital", "non-performing loans", "return on assets", "capital to assets"]
    
    print("\nMatching Indicators:")
    unique_indicators = df['INDICATOR'].unique()
    for ind in unique_indicators:
        if any(k.lower() in str(ind).lower() for k in keywords):
            print(f"- {ind}")

    print("\nUnique Sectors:")
    print(df['SECTOR'].unique())

except Exception as e:
    print(f"Error: {e}")
