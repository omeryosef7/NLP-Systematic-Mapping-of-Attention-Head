#!/usr/bin/env python3
"""
Create simplified per-layer CSV with only essential coverage metrics.
"""

import pandas as pd

def create_simplified_layer_csv():
    """Create simplified CSV with only model, layer, si_heads_covered, map_heads_covered."""

    # Read the full layer analysis CSV from the analysis directory
    df = pd.read_csv('layer_wise_analysis_results.csv')

    # Extract only the required columns
    simplified_df = df[['model', 'layer', 'si_heads_covered', 'map_heads_covered']].copy()

    # Save to new CSV file in analysis directory
    output_file = 'simplified_per_layer_coverage.csv'
    simplified_df.to_csv(output_file, index=False)

    print(f"Created simplified per-layer CSV: {output_file}")
    print(f"Total rows: {len(simplified_df)}")
    print("\nFirst 10 rows:")
    print(simplified_df.head(10).to_string(index=False))

    # Show some summary statistics
    print(f"\nModel breakdown:")
    print(simplified_df['model'].value_counts().sort_index())

if __name__ == "__main__":
    create_simplified_layer_csv()