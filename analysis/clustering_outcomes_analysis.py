#!/usr/bin/env python3
"""
Clustering Outcomes Analysis Script
Extracts clustering statistics before validation for results section.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any
import json

def load_similarity_matrices(model_name: str, base_dir: str = "..") -> Tuple[np.ndarray, np.ndarray]:
    """Load similarity matrices for a given model"""
    matrices_path = Path(base_dir) / "output" / model_name / "similarity_results"
    
    matrix_a_path = matrices_path / "token_intersection.npy"
    matrix_b_path = matrices_path / "mapping_alignment.npy"
    
    if not matrix_a_path.exists() or not matrix_b_path.exists():
        print(f"Warning: Similarity matrices not found for {model_name}")
        return None, None
    
    matrix_a = np.load(matrix_a_path)
    matrix_b = np.load(matrix_b_path)
    
    return matrix_a, matrix_b

def count_coverage_lift_clusters(model_name: str, matrix_type: str, threshold: float, overlap: bool, base_dir: str = "..") -> int:
    """Count clusters with CoverageLift > 3 by checking ratio field in JSON files"""
    # Determine k parameter based on model and matrix type
    if matrix_type == "matrix_a":  # SI (Salient Inputs)
        k_param = "k500"
        file_pattern = "_token_coverage.json"
    elif matrix_type == "matrix_b":  # Mappings
        if model_name in ["gpt2", "gpt2-xl"]:
            k_param = "k10"
        elif model_name == "gemma2":
            k_param = "k50"
        else:
            return 0
        file_pattern = "_pair_coverage.json"
    else:
        return 0
    
    # Build validation directory path
    overlap_str = "true" if overlap else "false"
    validation_dir = (Path(base_dir) / "output" / model_name / "validation" / 
                     matrix_type / k_param / f"threshold__overlap_{overlap_str}__thr_{threshold:.2f}")
    
    if not validation_dir.exists():
        return 0
    
    # Count clusters with ratio > 3
    coverage_lift_count = 0
    for item in validation_dir.iterdir():
        if item.is_file() and item.name.startswith("cluster_") and item.name.endswith(file_pattern):
            try:
                with open(item, 'r') as f:
                    data = json.load(f)
                    metrics = data.get('metrics', {})
                    ratio = metrics.get('ratio', 0.0)
                    if ratio > 3.0:
                        coverage_lift_count += 1
            except Exception as e:
                # Skip files that can't be parsed
                continue
    
    return coverage_lift_count

def count_valid_clusters(model_name: str, matrix_type: str, threshold: float, overlap: bool, base_dir: str = "..") -> int:
    """Count valid clusters in validation directory by counting cluster files"""
    # Determine k parameter based on model and matrix type
    if matrix_type == "matrix_a":  # SI (Salient Inputs)
        k_param = "k500"
        file_pattern = "_token_coverage.json"
    elif matrix_type == "matrix_b":  # Mappings
        if model_name in ["gpt2", "gpt2-xl"]:
            k_param = "k10"
        elif model_name == "gemma2":
            k_param = "k50"
        else:
            return 0
        file_pattern = "_pair_coverage.json"
    else:
        return 0
    
    # Build validation directory path
    overlap_str = "true" if overlap else "false"
    validation_dir = (Path(base_dir) / "output" / model_name / "validation" / 
                     matrix_type / k_param / f"threshold__overlap_{overlap_str}__thr_{threshold:.2f}")
    
    if not validation_dir.exists():
        return 0
    
    # Count cluster files (cluster_X_<file_pattern>)
    cluster_count = 0
    for item in validation_dir.iterdir():
        if item.is_file() and item.name.startswith("cluster_") and item.name.endswith(file_pattern):
            cluster_count += 1
    
    return cluster_count

def extract_cluster_info(model_name: str, base_dir: str = "..") -> List[Dict[str, Any]]:
    """Extract clustering information for all threshold/overlap combinations"""
    results = []
    
    cluster_results_path = Path(base_dir) / "output" / model_name / "cluster_results"
    
    if not cluster_results_path.exists():
        print(f"Warning: No cluster results found for {model_name}")
        return results
    
    # Load similarity matrices once for this model
    matrix_a, matrix_b = load_similarity_matrices(model_name, base_dir)
    
    # Iterate through all threshold/overlap combinations
    for result_dir in cluster_results_path.iterdir():
        if not result_dir.is_dir():
            continue
            
        # Parse directory name: threshold__overlap_<bool>__thr_<float>
        dir_name = result_dir.name
        if not dir_name.startswith("threshold__overlap_"):
            continue
            
        try:
            # Extract overlap and threshold from directory name
            parts = dir_name.split("__")
            overlap_str = parts[1].replace("overlap_", "")
            threshold_str = parts[2].replace("thr_", "")
            
            overlap = overlap_str.lower() == "true"
            threshold = float(threshold_str)
            
            # Count clusters for SI dimension (matrix_a)
            si_clusters_file = result_dir / "matrix_a_threshold_clusters.csv"
            si_cluster_count = 0
            if si_clusters_file.exists():
                si_df = pd.read_csv(si_clusters_file)
                si_cluster_count = si_df['cluster_id'].nunique()
            
            # Count clusters for Map dimension (matrix_b)
            map_clusters_file = result_dir / "matrix_b_threshold_clusters.csv"
            map_cluster_count = 0
            if map_clusters_file.exists():
                map_df = pd.read_csv(map_clusters_file)
                map_cluster_count = map_df['cluster_id'].nunique()
            
            # Count valid clusters from validation directories
            si_valid_count = count_valid_clusters(model_name, "matrix_a", threshold, overlap, base_dir)
            map_valid_count = count_valid_clusters(model_name, "matrix_b", threshold, overlap, base_dir)
            
            # Count clusters with CoverageLift > 3
            si_coverage_lift_count = count_coverage_lift_clusters(model_name, "matrix_a", threshold, overlap, base_dir)
            map_coverage_lift_count = count_coverage_lift_clusters(model_name, "matrix_b", threshold, overlap, base_dir)
            
            # Calculate similarity statistics if matrices are available
            intra_sim_a, inter_sim_a = None, None
            intra_sim_b, inter_sim_b = None, None
            
            if matrix_a is not None and si_clusters_file.exists():
                intra_sim_a, inter_sim_a = calculate_similarity_stats(si_df, matrix_a)
            
            if matrix_b is not None and map_clusters_file.exists():
                intra_sim_b, inter_sim_b = calculate_similarity_stats(map_df, matrix_b)
            
            result = {
                'model': model_name.upper(),
                'threshold': threshold,
                'overlap': overlap,
                'si_clusters': si_cluster_count,
                'si_valid': si_valid_count,
                'si_coverage_lift': si_coverage_lift_count,
                'map_clusters': map_cluster_count,
                'map_valid': map_valid_count,
                'map_coverage_lift': map_coverage_lift_count,
                'intra_sim_si_mean': intra_sim_a['mean'] if intra_sim_a else None,
                'intra_sim_si_median': intra_sim_a['median'] if intra_sim_a else None,
                'inter_sim_si_mean': inter_sim_a['mean'] if inter_sim_a else None,
                'inter_sim_si_median': inter_sim_a['median'] if inter_sim_a else None,
                'intra_sim_map_mean': intra_sim_b['mean'] if intra_sim_b else None,
                'intra_sim_map_median': intra_sim_b['median'] if intra_sim_b else None,
                'inter_sim_map_mean': inter_sim_b['mean'] if inter_sim_b else None,
                'inter_sim_map_median': inter_sim_b['median'] if inter_sim_b else None,
            }
            
            results.append(result)
            
        except Exception as e:
            print(f"Error processing {dir_name}: {e}")
            continue
    
    return results

def calculate_similarity_stats(cluster_df: pd.DataFrame, similarity_matrix: np.ndarray) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Calculate intra-cluster and inter-cluster similarity statistics"""
    
    # Group heads by cluster
    clusters = {}
    for _, row in cluster_df.iterrows():
        cluster_id = row['cluster_id']
        head_idx = row['head_idx']
        if cluster_id not in clusters:
            clusters[cluster_id] = []
        clusters[cluster_id].append(head_idx)
    
    # Calculate intra-cluster similarities
    intra_similarities = []
    for cluster_id, head_indices in clusters.items():
        if len(head_indices) < 2:
            continue
        for i, head_i in enumerate(head_indices):
            for j, head_j in enumerate(head_indices):
                if i != j:  # Don't include self-similarity
                    sim = similarity_matrix[head_i, head_j]
                    intra_similarities.append(sim)
    
    # Calculate inter-cluster similarities
    inter_similarities = []
    cluster_ids = list(clusters.keys())
    for i, cluster_i in enumerate(cluster_ids):
        for j, cluster_j in enumerate(cluster_ids):
            if i != j:  # Different clusters
                for head_i in clusters[cluster_i]:
                    for head_j in clusters[cluster_j]:
                        sim = similarity_matrix[head_i, head_j]
                        inter_similarities.append(sim)
    
    # Calculate statistics
    intra_stats = {
        'mean': np.mean(intra_similarities) if intra_similarities else 0.0,
        'median': np.median(intra_similarities) if intra_similarities else 0.0,
        'std': np.std(intra_similarities) if intra_similarities else 0.0,
        'count': len(intra_similarities)
    }
    
    inter_stats = {
        'mean': np.mean(inter_similarities) if inter_similarities else 0.0,
        'median': np.median(inter_similarities) if inter_similarities else 0.0,
        'std': np.std(inter_similarities) if inter_similarities else 0.0,
        'count': len(inter_similarities)
    }
    
    return intra_stats, inter_stats

def main():
    """Main function to extract clustering outcomes"""
    base_dir = ".."
    models = ["gpt2", "gpt2-xl", "gemma2"]
    
    all_results = []
    
    print("Extracting clustering outcomes...")
    
    for model in models:
        print(f"Processing {model}...")
        model_results = extract_cluster_info(model, base_dir)
        all_results.extend(model_results)
    
    if not all_results:
        print("No results found!")
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(all_results)
    
    # Sort by model, threshold, overlap
    df = df.sort_values(['model', 'threshold', 'overlap'])
    
    # Create basic results table with validation and coverage lift info
    basic_columns = ['model', 'threshold', 'overlap', 'si_clusters', 'si_valid', 'si_coverage_lift', 'map_clusters', 'map_valid', 'map_coverage_lift']
    basic_df = df[basic_columns].copy()
    
    # Save basic results
    basic_df.to_csv("clustering_outcomes_basic.csv", index=False)
    
    # Save detailed results with similarity statistics
    df.to_csv("clustering_outcomes_detailed.csv", index=False)
    
    # Create comprehensive results with better formatting
    comprehensive_df = df.copy()
    
    # Round similarity statistics to 3 decimal places for readability
    similarity_cols = [col for col in comprehensive_df.columns if 'sim_' in col]
    for col in similarity_cols:
        comprehensive_df[col] = comprehensive_df[col].round(3)
    
    # Rename columns for better readability
    comprehensive_df = comprehensive_df.rename(columns={
        'si_clusters': 'SI_Clusters',
        'si_valid': 'SI_Valid', 
        'si_coverage_lift': 'SI_CoverageLift',
        'map_clusters': 'Map_Clusters',
        'map_valid': 'Map_Valid',
        'map_coverage_lift': 'Map_CoverageLift',
        'intra_sim_si_mean': 'SI_Intra_Mean',
        'intra_sim_si_median': 'SI_Intra_Median',
        'inter_sim_si_mean': 'SI_Inter_Mean', 
        'inter_sim_si_median': 'SI_Inter_Median',
        'intra_sim_map_mean': 'Map_Intra_Mean',
        'intra_sim_map_median': 'Map_Intra_Median',
        'inter_sim_map_mean': 'Map_Inter_Mean',
        'inter_sim_map_median': 'Map_Inter_Median'
    })
    
    # Reorder columns for logical flow
    column_order = [
        'model', 'threshold', 'overlap',
        'SI_Clusters', 'SI_Valid', 'SI_CoverageLift',
        'Map_Clusters', 'Map_Valid', 'Map_CoverageLift',
        'SI_Intra_Mean', 'SI_Intra_Median', 'SI_Inter_Mean', 'SI_Inter_Median',
        'Map_Intra_Mean', 'Map_Intra_Median', 'Map_Inter_Mean', 'Map_Inter_Median'
    ]
    
    comprehensive_df = comprehensive_df[column_order]
    comprehensive_df.to_csv("clustering_outcomes_complete.csv", index=False)
    
    # Create clean results without similarity statistics
    clean_columns = [
        'model', 'threshold', 'overlap',
        'SI_Clusters', 'SI_Valid', 'SI_CoverageLift',
        'Map_Clusters', 'Map_Valid', 'Map_CoverageLift'
    ]
    
    clean_df = comprehensive_df[clean_columns].copy()
    clean_df.to_csv("clustering_outcomes_clean.csv", index=False)
    
    # Print basic table
    print("\n=== Clustering Outcomes (Before Validation) ===")
    print(basic_df.to_string(index=False))
    
    # Print summary statistics if available
    similarity_cols = [col for col in df.columns if 'sim_' in col and df[col].notna().any()]
    if similarity_cols:
        print("\n=== Similarity Statistics Summary ===")
        print("Intra-cluster vs Inter-cluster Similarity:")
        
        for model in models:
            model_data = df[df['model'] == model.upper()]
            if len(model_data) == 0:
                continue
                
            print(f"\n{model.upper()}:")
            for _, row in model_data.iterrows():
                if pd.notna(row['intra_sim_si_mean']):
                    print(f"  Threshold {row['threshold']}, Overlap={row['overlap']}:")
                    print(f"    SI - Intra: {row['intra_sim_si_mean']:.3f} (median: {row['intra_sim_si_median']:.3f})")
                    print(f"    SI - Inter: {row['inter_sim_si_mean']:.3f} (median: {row['inter_sim_si_median']:.3f})")
                    if pd.notna(row['intra_sim_map_mean']):
                        print(f"    Map - Intra: {row['intra_sim_map_mean']:.3f} (median: {row['intra_sim_map_median']:.3f})")
                        print(f"    Map - Inter: {row['inter_sim_map_mean']:.3f} (median: {row['inter_sim_map_median']:.3f})")

if __name__ == "__main__":
    main()