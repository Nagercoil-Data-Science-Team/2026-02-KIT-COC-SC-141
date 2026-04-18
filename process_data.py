import pandas as pd
import numpy as np

# Configuration
input_file = "dataset_2026-02-14T04_45_20.305863034Z_DEFAULT_INTEGRATION_IMF.STA_FSIC_13.0.1.csv"
output_file = "processed_data.csv"

# E7 Countries Mapping
countries = [
    "India",
    "China, People's Republic of",
    "Brazil",
    "Russian Federation",
    "Indonesia",
    "Mexico",
    "Türkiye, Republic of"
]

country_code_map = {
    "India": "India",
    "China, People's Republic of": "China",
    "Brazil": "Brazil",
    "Russian Federation": "Russia",
    "Indonesia": "Indonesia",
    "Mexico": "Mexico",
    "Türkiye, Republic of": "Turkey"
}

# Variable Mapping (using exact strings found in inspection)
# Note: Using best available proxies if exact match from user request isn't 100% identical
indicators = {
    "ROA": "Return on assets, (Core FSI), Percent", # User asked for ROA
    "RegCapital": "Regulatory capital to risk-weighted assets, (Core FSI), Percent", # User asked for Reg Cap to RWA
    "NPL": "Non-performing loans net of provisions to capital, (Core FSI), Percent", # Proxy for NPL Ratio (best available match for 'NPL Ratio')
    "Tier1": "Tier 1 capital to assets, (Core FSI), Percent" # Needed for Z-Score calculation
}

def process_data():
    print("Loading dataset...")
    df = pd.read_csv(input_file, low_memory=False)

    # Filter Countries
    print("Filtering countries...")
    df = df[df['COUNTRY'].isin(countries)].copy()
    df['CountryName'] = df['COUNTRY'].map(country_code_map)

    # Filter Indicators
    print("Filtering indicators...")
    df = df[df['INDICATOR'].isin(indicators.values())].copy()

    # Map Indicator Names
    inv_indicators = {v: k for k, v in indicators.items()}
    df['VarName'] = df['INDICATOR'].map(inv_indicators)

    # Reshape (Melt Year Columns)
    # Identify year columns: 2010 to 2023
    year_cols = [str(y) for y in range(2010, 2024)]
    # Filter only existing year columns (some might be missing from csv if range is diff)
    available_years = [c for c in year_cols if c in df.columns]
    
    print(f"Reshaping data for years: {available_years[0]} - {available_years[-1]}")
    id_vars = ['CountryName', 'VarName']
    df_melt = df.melt(id_vars=id_vars, value_vars=available_years, var_name='Year', value_name='Value')

    # Convert Year to int
    df_melt['Year'] = df_melt['Year'].astype(int)

    # Clean Value column
    # Remove empty values, convert to numeric
    df_melt['Value'] = pd.to_numeric(df_melt['Value'], errors='coerce')
    
    # "If any row or column in the dataset is completely empty, please remove it."
    # We are working with melted data, so we remove rows where Value is NaN before pivoting? 
    # User said: "If some columns contain data but have missing values in the next steps, please fill those missing values with 0."
    # So we fill NaNs with 0.
    df_melt['Value'] = df_melt['Value'].fillna(0)

    # Pivot to Wide Format (Country, Year as index; Indicators as columns)
    df_pivot = df_melt.pivot_table(index=['CountryName', 'Year'], columns='VarName', values='Value').reset_index()

    # Fill missing values in pivot with 0 (as requested)
    df_pivot = df_pivot.fillna(0)

    # Calculate Z-Score
    # Formula: Z = (ROA + Equity/Assets) / SD(ROA)
    # We use Tier 1 Capital to Assets as proxy for Equity/Assets
    print("Calculating Z-Score...")
    
    # Calculate SD(ROA) per country
    roa_sd = df_pivot.groupby('CountryName')['ROA'].std().reset_index()
    roa_sd.rename(columns={'ROA': 'SD_ROA'}, inplace=True)
    
    # Merge SD back
    df_pivot = pd.merge(df_pivot, roa_sd, on='CountryName')
    
    # Avoid division by zero
    df_pivot['SD_ROA'] = df_pivot['SD_ROA'].replace(0, np.nan) 
    
    # Compute Z-Score
    # Note: ROA and Tier1 are in Percent, so we might need to adjust or keep consistent.
    # Usually Z-score is unitless. (ROA + E/A) / sigma(ROA). If all in %, it cancels out.
    df_pivot['Bank Z-Score'] = (df_pivot['ROA'] + df_pivot['Tier1']) / df_pivot['SD_ROA']

    # Handle cases where SD_ROA was 0 or Z-score is infinite
    df_pivot['Bank Z-Score'] = df_pivot['Bank Z-Score'].fillna(0)
    df_pivot['Bank Z-Score'] = df_pivot['Bank Z-Score'].replace([np.inf, -np.inf], 0)

    # Final Selection and Renaming
    final_df = df_pivot[['CountryName', 'Year', 'Bank Z-Score', 'RegCapital', 'NPL', 'ROA']].copy()
    final_df.rename(columns={
        'RegCapital': 'Regulatory Capital (%)',
        'NPL': 'NPL Ratio (%)',
        'ROA': 'ROA (%)'
    }, inplace=True)

    # Sort
    final_df.sort_values(by=['CountryName', 'Year'], inplace=True)

    print("Saving processed data...")
    final_df.to_csv(output_file, index=False)
    print(f"Data saved to {output_file}")
    print(final_df.head())
    print(final_df.describe())

if __name__ == "__main__":
    process_data()
