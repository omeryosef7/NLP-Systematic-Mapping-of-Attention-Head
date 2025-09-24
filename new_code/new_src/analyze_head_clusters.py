#!/usr/bin/env python3
"""
Head-Cluster Analysis Script

This script analyzes head functionality based on cluster validation scores.
For each head in the model, it identifies clusters where the head performs well
(score > 0.3 AND in top 10% of heads for that cluster).

Usage:
    python analyze_head_clusters.py <validation_directory>
    
Example:
    python analyze_head_clusters.py output/gpt2/validation/matrix_a/k100
"""

import json
import os
import glob
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import defaultdict


def load_cluster_descriptions(base_dir: str) -> Dict[str, str]:
    """Load cluster descriptions from gemini sessions data."""
    descriptions = {}
    
    # Look for gemini sessions data - try multiple possible paths
    possible_paths = [
        os.path.join(base_dir, "..", "..", "gemini_sessions", "salient_datasets"),
        os.path.join(base_dir, "..", "..", "..", "gemini_sessions", "salient_datasets"),
        "output/gpt2/gemini_sessions/salient_datasets"
    ]
    
    gemini_path = None
    for path in possible_paths:
        if os.path.exists(path):
            gemini_path = path
            break
    
    if gemini_path is None:
        print(f"Warning: Gemini sessions path not found in any of: {possible_paths}")
        return descriptions
    
    # Load all description files
    for csv_file in glob.glob(os.path.join(gemini_path, "*.csv")):
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
                # Skip header
                for line in lines[1:]:
                    if line.strip():
                        parts = line.strip().split(',', 2)
                        if len(parts) >= 2:
                            cluster_id = parts[0].strip('"')
                            description = parts[1].strip('"')
                            descriptions[cluster_id] = description
        except Exception as e:
            print(f"Error reading {csv_file}: {e}")
    
    return descriptions


def load_validation_data(validation_dir: str) -> Dict[str, Dict[str, Any]]:
    """Load all cluster validation data from the validation directory."""
    validation_data = {}
    
    # Find all method directories
    method_dirs = glob.glob(os.path.join(validation_dir, "threshold__*"))
    
    for method_dir in method_dirs:
        method_name = os.path.basename(method_dir)
        
        # Find all cluster files in this method - support both token_coverage and pair_coverage
        cluster_files = glob.glob(os.path.join(method_dir, "cluster_*_token_coverage.json"))
        if not cluster_files:
            cluster_files = glob.glob(os.path.join(method_dir, "cluster_*_pair_coverage.json"))
        
        for cluster_file in cluster_files:
            try:
                with open(cluster_file, 'r') as f:
                    data = json.load(f)
                
                cluster_id = data.get('cluster_id', '')
                
                # Create unique cluster identifier including method
                full_cluster_id = f"{method_name}_{cluster_id}"
                validation_data[full_cluster_id] = data
                
            except Exception as e:
                print(f"Error reading {cluster_file}: {e}")
    
    return validation_data


def calculate_head_scores(validation_data: Dict[str, Dict[str, Any]], 
                         cluster_descriptions: Dict[str, str],
                         score_threshold: float = 0.3,
                         percentile_threshold: float = 90.0) -> Dict[str, Dict[str, Any]]:
    """Calculate good clusters for each head based on scoring criteria."""
    
    # Collect all head scores per cluster
    cluster_head_scores = defaultdict(list)
    all_head_data = defaultdict(list)
    
    # First pass: collect all scores
    for full_cluster_id, cluster_data in validation_data.items():
        all_head_scores = cluster_data.get('all_head_scores', {})
        
        for head_idx, head_data in all_head_scores.items():
            score = head_data.get('score', 0.0)
            layer = head_data.get('layer')
            head = head_data.get('head')
            
            cluster_head_scores[full_cluster_id].append(score)
            all_head_data[full_cluster_id].append({
                'head_idx': head_idx,
                'layer': layer,
                'head': head,
                'score': score
            })
    
    # Calculate percentile thresholds for each cluster
    cluster_thresholds = {}
    for cluster_id, scores in cluster_head_scores.items():
        threshold = np.percentile(scores, percentile_threshold)
        cluster_thresholds[cluster_id] = threshold
    
    # Second pass: identify good clusters for each head
    head_results = defaultdict(lambda: {
        'layer': None,
        'head': None,
        'good_clusters': []
    })
    
    for full_cluster_id, head_list in all_head_data.items():
        percentile_threshold_val = cluster_thresholds[full_cluster_id]
        
        # Extract cluster description
        parts = full_cluster_id.split('_cluster_')
        if len(parts) == 2:
            method_name = parts[0]
            cluster_id = 'cluster_' + parts[1]
        else:
            method_name = full_cluster_id
            cluster_id = full_cluster_id
        cluster_description = cluster_descriptions.get(cluster_id, "Unknown cluster")
        
        for head_data in head_list:
            score = head_data['score']
            layer = head_data['layer']
            head = head_data['head']
            head_key = f"head_{layer}_{head}"
            
            # Set head info if not already set
            if head_results[head_key]['layer'] is None:
                head_results[head_key]['layer'] = layer
                head_results[head_key]['head'] = head
            
            # Check if this head meets criteria for this cluster
            if score > score_threshold and score >= percentile_threshold_val:
                # Calculate rank within cluster
                sorted_scores = sorted([h['score'] for h in head_list], reverse=True)
                rank = sorted_scores.index(score) + 1
                total_heads = len(head_list)
                percentile = ((total_heads - rank + 1) / total_heads) * 100
                
                good_cluster = {
                    'cluster_id': full_cluster_id,
                    'cluster_description': cluster_description,
                    'score': score,
                    'rank': rank,
                    'total_heads_in_cluster': total_heads,
                    'percentile': percentile
                }
                
                head_results[head_key]['good_clusters'].append(good_cluster)
    
    # Ensure all heads are included (even those with no good clusters)
    # Determine total number of heads from the data
    all_layers = set()
    all_heads_per_layer = set()
    
    for head_list in all_head_data.values():
        for head_data in head_list:
            all_layers.add(head_data['layer'])
            all_heads_per_layer.add(head_data['head'])
    
    if all_layers and all_heads_per_layer:
        max_layer = max(all_layers)
        max_head = max(all_heads_per_layer)
        
        # Add any missing heads
        for layer in range(max_layer + 1):
            for head in range(max_head + 1):
                head_key = f"head_{layer}_{head}"
                if head_key not in head_results:
                    head_results[head_key] = {
                        'layer': layer,
                        'head': head,
                        'good_clusters': []
                    }
    
    return dict(head_results)


def create_summary_stats(head_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Create summary statistics about the analysis."""
    stats = {
        'total_heads': len(head_results),
        'heads_with_no_good_clusters': 0,
        'heads_with_one_good_cluster': 0,
        'heads_with_multiple_good_clusters': 0,
        'max_good_clusters_per_head': 0,
        'total_good_cluster_assignments': 0,
        'cluster_distribution': defaultdict(int)
    }
    
    for head_key, head_data in head_results.items():
        num_good_clusters = len(head_data['good_clusters'])
        
        if num_good_clusters == 0:
            stats['heads_with_no_good_clusters'] += 1
        elif num_good_clusters == 1:
            stats['heads_with_one_good_cluster'] += 1
        else:
            stats['heads_with_multiple_good_clusters'] += 1
        
        stats['max_good_clusters_per_head'] = max(stats['max_good_clusters_per_head'], num_good_clusters)
        stats['total_good_cluster_assignments'] += num_good_clusters
        
        # Count cluster distribution
        for cluster in head_data['good_clusters']:
            stats['cluster_distribution'][cluster['cluster_id']] += 1
    
    # Convert defaultdict to regular dict for JSON serialization
    stats['cluster_distribution'] = dict(stats['cluster_distribution'])
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='Analyze head functionality based on cluster performance')
    parser.add_argument('validation_dir', help='Path to validation directory (e.g., output/gpt2/validation/matrix_a/k100)')
    parser.add_argument('--score-threshold', type=float, default=0.3, help='Minimum score threshold (default: 0.3)')
    parser.add_argument('--percentile-threshold', type=float, default=90.0, help='Percentile threshold (default: 90.0)')
    parser.add_argument('--output-dir', default=None, help='Output directory (default: same as validation_dir)')
    
    args = parser.parse_args()
    
    validation_dir = args.validation_dir
    if not os.path.exists(validation_dir):
        print(f"Error: Validation directory not found: {validation_dir}")
        return
    
    output_dir = args.output_dir or validation_dir
    
    # Create analysis subfolder
    analysis_dir = os.path.join(output_dir, 'analysis')
    os.makedirs(analysis_dir, exist_ok=True)
    
    print(f"Loading cluster descriptions...")
    cluster_descriptions = load_cluster_descriptions(validation_dir)
    print(f"Found {len(cluster_descriptions)} cluster descriptions")
    
    print(f"Loading validation data from {validation_dir}...")
    validation_data = load_validation_data(validation_dir)
    print(f"Found {len(validation_data)} cluster validation files")
    
    print(f"Analyzing heads with score threshold {args.score_threshold} and top {100-args.percentile_threshold}% requirement...")
    head_results = calculate_head_scores(
        validation_data, 
        cluster_descriptions,
        args.score_threshold,
        args.percentile_threshold
    )
    
    print(f"Creating summary statistics...")
    summary_stats = create_summary_stats(head_results)
    
    # Save results to analysis folder
    output_file = os.path.join(analysis_dir, 'head_cluster_analysis.json')
    with open(output_file, 'w') as f:
        json.dump(head_results, f, indent=2)
    print(f"Saved head analysis to: {output_file}")
    
    summary_file = os.path.join(analysis_dir, 'head_cluster_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary_stats, f, indent=2)
    print(f"Saved summary statistics to: {summary_file}")
    
    # Print quick summary
    print(f"\nSummary:")
    print(f"Total heads: {summary_stats['total_heads']}")
    print(f"Heads with no good clusters: {summary_stats['heads_with_no_good_clusters']}")
    print(f"Heads with 1 good cluster: {summary_stats['heads_with_one_good_cluster']}")
    print(f"Heads with multiple good clusters: {summary_stats['heads_with_multiple_good_clusters']}")
    print(f"Max good clusters per head: {summary_stats['max_good_clusters_per_head']}")


if __name__ == "__main__":
    main()