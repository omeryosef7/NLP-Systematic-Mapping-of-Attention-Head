#!/usr/bin/env python3
"""
Attention Head Analysis Visualizations

This script creates comprehensive visualizations for attention head functional analysis,
designed specifically for interpreting transformer attention mechanisms.

Usage:
    python visualize_head_analysis.py <analysis_results_dir> [--output-dir OUTPUT_DIR]
    
Example:
    python visualize_head_analysis.py output/gpt2/validation/matrix_a/k1000
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

# Set style for publication-quality plots
plt.style.use('default')
sns.set_palette("husl")


def load_analysis_data(results_dir):
    """Load head analysis results and summary statistics."""
    results_dir = Path(results_dir)
    
    # Try to load from analysis subfolder first, fallback to main directory
    analysis_dir = results_dir / 'analysis'
    if analysis_dir.exists():
        # Load from analysis subfolder
        with open(analysis_dir / 'head_cluster_analysis.json', 'r') as f:
            head_data = json.load(f)
        
        with open(analysis_dir / 'head_cluster_summary.json', 'r') as f:
            summary_data = json.load(f)
    else:
        # Fallback to main directory for backwards compatibility
        with open(results_dir / 'head_cluster_analysis.json', 'r') as f:
            head_data = json.load(f)
        
        with open(results_dir / 'head_cluster_summary.json', 'r') as f:
            summary_data = json.load(f)
    
    return head_data, summary_data


def categorize_clusters(cluster_description):
    """Categorize clusters into linguistic hierarchy."""
    desc = cluster_description.lower()
    
    if any(word in desc for word in ['letter', 'letters']):
        return 'Letters'
    elif any(word in desc for word in ['punctuation', 'special character', 'control']):
        return 'Punctuation/Symbols'
    elif any(word in desc for word in ['function word', 'function']):
        return 'Function Words'
    elif any(word in desc for word in ['qualifier', 'numeral', 'quantity']):
        return 'Modifiers/Quantifiers'
    elif any(word in desc for word in ['game', 'gaming', 'evolution']):
        return 'Complex Concepts'
    else:
        return 'Other'


def create_head_grid_data(head_data):
    """Create grid data for attention head heatmap, dynamically sizing based on the data."""
    # Determine the actual dimensions from the data
    max_layer = 0
    max_head = 0
    head_labels = {}
    
    for head_id, data in head_data.items():
        layer = data['layer']
        head = data['head']
        max_layer = max(max_layer, layer)
        max_head = max(max_head, head)
    
    # Create grid with appropriate dimensions
    grid_data = np.zeros((max_layer + 1, max_head + 1))
    
    for head_id, data in head_data.items():
        layer = data['layer']
        head = data['head']
        num_clusters = len(data['good_clusters'])
        
        grid_data[layer, head] = num_clusters
        if num_clusters > 0:
            head_labels[(layer, head)] = f"L{layer}H{head}\n({num_clusters})"
    
    return grid_data, head_labels, max_layer + 1, max_head + 1


def create_head_category_grid_data(head_data):
    """Create grid data showing leading functional category for each head."""
    # Determine the actual dimensions from the data
    max_layer = 0
    max_head = 0
    
    for head_id, data in head_data.items():
        layer = data['layer']
        head = data['head']
        max_layer = max(max_layer, layer)
        max_head = max(max_head, head)
    
    # Create grids for category data
    num_layers = max_layer + 1
    num_heads = max_head + 1
    category_grid = np.full((num_layers, num_heads), -1, dtype=int)  # -1 for no specialization
    head_labels = {}
    
    # Define category mapping
    categories = ['Letters', 'Punctuation/Symbols', 'Function Words', 'Modifiers/Quantifiers', 'Complex Concepts', 'Other']
    category_to_int = {cat: i for i, cat in enumerate(categories)}
    
    for head_id, data in head_data.items():
        layer = data['layer']
        head = data['head']
        
        if len(data['good_clusters']) > 0:
            # Find the leading category by counting clusters per category
            category_counts = Counter()
            category_scores = defaultdict(list)
            
            for cluster in data['good_clusters']:
                cat = categorize_clusters(cluster['cluster_description'])
                category_counts[cat] += 1
                category_scores[cat].append(cluster['score'])
            
            # Get leading category (most clusters, then highest avg score)
            leading_category = max(category_counts.keys(), 
                                 key=lambda x: (category_counts[x], np.mean(category_scores[x])))
            
            category_grid[layer, head] = category_to_int[leading_category]
            head_labels[(layer, head)] = f"L{layer}H{head}\n{leading_category[:4]}\n({category_counts[leading_category]})"
    
    return category_grid, head_labels, num_layers, num_heads, categories


def create_head_top_clusters_data(head_data):
    """Create grid data showing which top clusters each head specializes in."""
    # Determine the actual dimensions from the data
    max_layer = 0
    max_head = 0
    
    for head_id, data in head_data.items():
        layer = data['layer']
        head = data['head']
        max_layer = max(max_layer, layer)
        max_head = max(max_head, head)
    
    # Count cluster frequency across all heads
    cluster_counts = Counter()
    for head_id, data in head_data.items():
        for cluster in data['good_clusters']:
            cluster_counts[cluster['cluster_description']] += 1
    
    # Get top 10 most frequent clusters
    top_clusters = [cluster for cluster, count in cluster_counts.most_common(10)]
    cluster_to_int = {cluster: i for i, cluster in enumerate(top_clusters)}
    
    # Create grids for head data
    num_layers = max_layer + 1
    num_heads = max_head + 1
    head_cluster_grid = np.full((num_layers, num_heads), -1, dtype=int)  # -1 for no specialization
    head_labels = {}
    
    for head_id, data in head_data.items():
        layer = data['layer']
        head = data['head']
        
        if len(data['good_clusters']) > 0:
            # Find which top clusters this head specializes in
            head_top_clusters = []
            for cluster in data['good_clusters']:
                if cluster['cluster_description'] in cluster_to_int:
                    head_top_clusters.append(cluster['cluster_description'])
            
            if head_top_clusters:
                # Use the most frequent top cluster for this head, or the first one
                cluster_counts_for_head = Counter(head_top_clusters)
                leading_cluster = cluster_counts_for_head.most_common(1)[0][0]
                
                head_cluster_grid[layer, head] = cluster_to_int[leading_cluster]
                # Abbreviate cluster name for display
                cluster_abbrev = leading_cluster[:8] + "..." if len(leading_cluster) > 8 else leading_cluster
                head_labels[(layer, head)] = f"L{layer}H{head}\n{cluster_abbrev}\n({len(head_top_clusters)})"
    
    return head_cluster_grid, head_labels, num_layers, num_heads, top_clusters, cluster_counts


def plot_attention_head_heatmap(head_data, output_dir):
    """Create attention head heatmap showing functional specialization."""
    grid_data, head_labels, num_layers, num_heads = create_head_grid_data(head_data)
    
    # Adjust figure size based on dimensions
    fig_width = max(12, num_heads * 0.8)
    fig_height = max(10, num_layers * 0.8)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    # Create heatmap with attention-inspired colors
    cmap = plt.cm.Blues
    im = ax.imshow(grid_data, cmap=cmap, aspect='equal')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Number of Good Clusters', rotation=270, labelpad=20, fontsize=12)
    
    # Set ticks and labels
    ax.set_xticks(range(num_heads))
    ax.set_yticks(range(num_layers))
    ax.set_xticklabels([f'H{i}' for i in range(num_heads)], fontsize=10)
    ax.set_yticklabels([f'L{i}' for i in range(num_layers)], fontsize=10)
    
    # Add text annotations for heads with good clusters
    for (layer, head), label in head_labels.items():
        color = 'white' if grid_data[layer, head] > 6 else 'black'
        ax.text(head, layer, f'{int(grid_data[layer, head])}', 
                ha='center', va='center', color=color, fontweight='bold', fontsize=8)
    
    # Styling
    ax.set_xlabel('Head Index', fontsize=14, fontweight='bold')
    ax.set_ylabel('Layer Index', fontsize=14, fontweight='bold')
    ax.set_title(f'Attention Head Functional Specialization\n({num_layers} layers × {num_heads} heads, Number of Good Clusters per Head)', 
                 fontsize=16, fontweight='bold', pad=20)
    
    # Add grid
    ax.set_xticks(np.arange(-0.5, num_heads, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, num_layers, 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=1)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'attention_heads_overview.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_functional_specialization_matrix(head_data, output_dir):
    """Create head-cluster specialization matrix."""
    # Get heads with good clusters
    active_heads = [(head_id, data) for head_id, data in head_data.items() 
                    if len(data['good_clusters']) > 0]
    
    # Collect all cluster types and categorize them
    all_cluster_types = set()
    for _, data in active_heads:
        for cluster in data['good_clusters']:
            all_cluster_types.add(cluster['cluster_description'])
    
    cluster_types = sorted(all_cluster_types)
    
    # Create matrix
    matrix_data = []
    head_names = []
    
    for head_id, data in active_heads:
        layer, head = data['layer'], data['head']
        head_name = f"L{layer}H{head}"
        head_names.append(head_name)
        
        # Get best score for each cluster type
        cluster_scores = {}
        for cluster in data['good_clusters']:
            desc = cluster['cluster_description']
            score = cluster['score']
            if desc not in cluster_scores or score > cluster_scores[desc]:
                cluster_scores[desc] = score
        
        row = [cluster_scores.get(ct, 0) for ct in cluster_types]
        matrix_data.append(row)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Create heatmap
    matrix = np.array(matrix_data)
    im = ax.imshow(matrix, cmap='Oranges', aspect='auto', vmin=0, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label('Best Score for Cluster Type', rotation=270, labelpad=20, fontsize=12)
    
    # Set ticks and labels
    ax.set_xticks(range(len(cluster_types)))
    ax.set_yticks(range(len(head_names)))
    ax.set_xticklabels(cluster_types, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(head_names, fontsize=9)
    
    # Add value annotations for significant scores
    for i in range(len(head_names)):
        for j in range(len(cluster_types)):
            value = matrix[i, j]
            if value > 0.3:  # Only show significant scores
                color = 'white' if value > 0.6 else 'black'
                ax.text(j, i, f'{value:.2f}', ha='center', va='center', 
                       color=color, fontsize=7, fontweight='bold')
    
    # Styling
    ax.set_xlabel('Cluster Types', fontsize=14, fontweight='bold')
    ax.set_ylabel('Attention Heads', fontsize=14, fontweight='bold')
    ax.set_title('Attention Head Functional Specialization Matrix\n(Best Scores for Each Cluster Type)', 
                 fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'functional_specialization.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_layer_wise_analysis(head_data, output_dir):
    """Analyze performance patterns across layers."""
    layer_stats = defaultdict(list)
    
    # Collect statistics per layer
    for head_id, data in head_data.items():
        layer = data['layer']
        num_clusters = len(data['good_clusters'])
        
        # Calculate average score for this head
        if num_clusters > 0:
            avg_score = np.mean([c['score'] for c in data['good_clusters']])
            layer_stats[layer].append({
                'num_clusters': num_clusters,
                'avg_score': avg_score,
                'head_id': head_id
            })
        else:
            layer_stats[layer].append({
                'num_clusters': 0,
                'avg_score': 0,
                'head_id': head_id
            })
    
    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Number of good clusters per layer
    layers = sorted(layer_stats.keys())
    cluster_counts = [len([h for h in layer_stats[l] if h['num_clusters'] > 0]) for l in layers]
    
    ax1.bar(layers, cluster_counts, color='skyblue', alpha=0.7)
    ax1.set_xlabel('Layer')
    ax1.set_ylabel('Heads with Good Clusters')
    ax1.set_title('Functional Specialization by Layer')
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: Average clusters per active head by layer
    avg_clusters = []
    for l in layers:
        active_heads = [h for h in layer_stats[l] if h['num_clusters'] > 0]
        if active_heads:
            avg_clusters.append(np.mean([h['num_clusters'] for h in active_heads]))
        else:
            avg_clusters.append(0)
    
    ax2.plot(layers, avg_clusters, marker='o', linewidth=2, markersize=8, color='orange')
    ax2.set_xlabel('Layer')
    ax2.set_ylabel('Avg Clusters per Active Head')
    ax2.set_title('Specialization Intensity by Layer')
    ax2.grid(alpha=0.3)
    
    # Plot 3: Score distribution by layer (violin plot)
    layer_scores = []
    layer_labels = []
    for l in layers:
        scores = [h['avg_score'] for h in layer_stats[l] if h['avg_score'] > 0]
        if scores:
            layer_scores.extend(scores)
            layer_labels.extend([l] * len(scores))
    
    if layer_scores:
        df_scores = pd.DataFrame({'Layer': layer_labels, 'Score': layer_scores})
        sns.violinplot(data=df_scores, x='Layer', y='Score', ax=ax3, palette='viridis')
        ax3.set_title('Score Distribution by Layer')
        ax3.set_ylabel('Average Score')
    
    # Plot 4: Cluster diversity by layer
    diversity_scores = []
    for l in layers:
        cluster_types = set()
        for h in layer_stats[l]:
            if h['head_id'] in head_data:
                for cluster in head_data[h['head_id']]['good_clusters']:
                    cluster_types.add(categorize_clusters(cluster['cluster_description']))
        diversity_scores.append(len(cluster_types))
    
    ax4.bar(layers, diversity_scores, color='lightgreen', alpha=0.7)
    ax4.set_xlabel('Layer')
    ax4.set_ylabel('Number of Cluster Categories')
    ax4.set_title('Functional Diversity by Layer')
    ax4.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Layer-wise Performance Analysis', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_dir / 'layer_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_top_performers(head_data, output_dir):
    """Highlight top performing heads."""
    # Get top performers
    head_performance = []
    for head_id, data in head_data.items():
        if len(data['good_clusters']) > 0:
            avg_score = np.mean([c['score'] for c in data['good_clusters']])
            head_performance.append({
                'head_id': head_id,
                'layer': data['layer'],
                'head': data['head'],
                'num_clusters': len(data['good_clusters']),
                'avg_score': avg_score,
                'clusters': data['good_clusters']
            })
    
    # Sort by number of clusters, then by average score
    head_performance.sort(key=lambda x: (x['num_clusters'], x['avg_score']), reverse=True)
    top_heads = head_performance[:15]  # Top 15 heads
    
    # Create stacked bar chart by category
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Categorize clusters for each head
    categories = ['Letters', 'Punctuation/Symbols', 'Function Words', 'Modifiers/Quantifiers', 'Complex Concepts', 'Other']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    head_names = []
    category_counts = {cat: [] for cat in categories}
    
    for head_info in top_heads:
        head_name = f"L{head_info['layer']}H{head_info['head']}"
        head_names.append(head_name)
        
        # Count clusters by category
        cat_counter = Counter()
        for cluster in head_info['clusters']:
            cat = categorize_clusters(cluster['cluster_description'])
            cat_counter[cat] += 1
        
        for cat in categories:
            category_counts[cat].append(cat_counter[cat])
    
    # Create stacked bars
    bottom = np.zeros(len(head_names))
    for i, cat in enumerate(categories):
        counts = category_counts[cat]
        ax.bar(head_names, counts, bottom=bottom, label=cat, color=colors[i], alpha=0.8)
        bottom += counts
    
    # Styling
    ax.set_xlabel('Attention Heads', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Good Clusters', fontsize=12, fontweight='bold')
    ax.set_title('Top Performing Attention Heads by Functional Category', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add total count annotations
    for i, head_info in enumerate(top_heads):
        total = head_info['num_clusters']
        ax.text(i, total + 0.1, str(total), ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / 'top_performers.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_category_distribution(head_data, output_dir):
    """Show distribution of functional categories."""
    # Count heads excelling at each category
    category_heads = defaultdict(set)
    category_total_clusters = defaultdict(int)
    
    for head_id, data in head_data.items():
        for cluster in data['good_clusters']:
            cat = categorize_clusters(cluster['cluster_description'])
            category_heads[cat].add(head_id)
            category_total_clusters[cat] += 1
    
    categories = list(category_heads.keys())
    head_counts = [len(category_heads[cat]) for cat in categories]
    cluster_counts = [category_total_clusters[cat] for cat in categories]
    
    # Create subplot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot 1: Number of specialized heads per category
    colors = plt.cm.Set3(np.linspace(0, 1, len(categories)))
    bars1 = ax1.bar(categories, head_counts, color=colors, alpha=0.8)
    ax1.set_xlabel('Functional Categories', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Specialized Heads', fontsize=12, fontweight='bold')
    ax1.set_title('Head Specialization by Category', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, count in zip(bars1, head_counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{count}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Total cluster instances per category
    bars2 = ax2.bar(categories, cluster_counts, color=colors, alpha=0.8)
    ax2.set_xlabel('Functional Categories', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Total Good Cluster Instances', fontsize=12, fontweight='bold')
    ax2.set_title('Cluster Distribution by Category', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, count in zip(bars2, cluster_counts):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{count}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'category_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_performance_tiers(head_data, output_dir):
    """Analyze score distributions and performance tiers."""
    head_stats = []
    
    for head_id, data in head_data.items():
        if len(data['good_clusters']) > 0:
            scores = [c['score'] for c in data['good_clusters']]
            head_stats.append({
                'head_id': head_id,
                'layer': data['layer'],
                'head': data['head'],
                'num_clusters': len(data['good_clusters']),
                'avg_score': np.mean(scores),
                'max_score': np.max(scores),
                'min_score': np.min(scores)
            })
    
    if not head_stats:
        return
    
    # Create scatter plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Average score vs number of clusters (colored by layer)
    x = [h['num_clusters'] for h in head_stats]
    y = [h['avg_score'] for h in head_stats]
    colors = [h['layer'] for h in head_stats]
    
    scatter = ax1.scatter(x, y, c=colors, cmap='viridis', s=60, alpha=0.7)
    ax1.set_xlabel('Number of Good Clusters')
    ax1.set_ylabel('Average Score')
    ax1.set_title('Performance vs. Versatility')
    ax1.grid(alpha=0.3)
    cbar1 = plt.colorbar(scatter, ax=ax1)
    cbar1.set_label('Layer')
    
    # Plot 2: Score distribution histogram
    all_scores = []
    for head_id, data in head_data.items():
        all_scores.extend([c['score'] for c in data['good_clusters']])
    
    ax2.hist(all_scores, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.set_xlabel('Score')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Score Distribution (All Good Clusters)')
    ax2.axvline(np.mean(all_scores), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(all_scores):.3f}')
    ax2.legend()
    
    # Plot 3: Max score vs layer
    layer_max_scores = defaultdict(list)
    for h in head_stats:
        layer_max_scores[h['layer']].append(h['max_score'])
    
    layers = sorted(layer_max_scores.keys())
    max_scores_by_layer = [np.max(layer_max_scores[l]) if layer_max_scores[l] else 0 for l in layers]
    
    ax3.plot(layers, max_scores_by_layer, marker='o', linewidth=2, markersize=8, color='red')
    ax3.set_xlabel('Layer')
    ax3.set_ylabel('Best Score in Layer')
    ax3.set_title('Peak Performance by Layer')
    ax3.grid(alpha=0.3)
    
    # Plot 4: Performance tier classification
    # Define tiers based on average score
    tier_1 = [h for h in head_stats if h['avg_score'] >= 0.6]  # High performers
    tier_2 = [h for h in head_stats if 0.4 <= h['avg_score'] < 0.6]  # Medium performers  
    tier_3 = [h for h in head_stats if h['avg_score'] < 0.4]  # Lower performers
    
    tier_sizes = [len(tier_1), len(tier_2), len(tier_3)]
    tier_labels = [f'High (≥0.6)\n{len(tier_1)} heads', 
                   f'Medium (0.4-0.6)\n{len(tier_2)} heads', 
                   f'Lower (<0.4)\n{len(tier_3)} heads']
    
    colors = ['#2ca02c', '#ff7f0e', '#d62728']
    ax4.pie(tier_sizes, labels=tier_labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax4.set_title('Performance Tiers Distribution')
    
    plt.suptitle('Performance Analysis and Tiers', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_tiers.png', dpi=300, bbox_inches='tight')
    plt.close()


def create_summary_report(head_data, summary_data, output_dir):
    """Create a text summary report."""
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("ATTENTION HEAD ANALYSIS SUMMARY REPORT")
    report_lines.append("=" * 60)
    report_lines.append("")
    
    # Basic statistics
    report_lines.append("BASIC STATISTICS:")
    report_lines.append(f"  Total attention heads: {summary_data['total_heads']}")
    report_lines.append(f"  Heads with good clusters: {summary_data['total_heads'] - summary_data['heads_with_no_good_clusters']}")
    report_lines.append(f"  Heads with no good clusters: {summary_data['heads_with_no_good_clusters']}")
    report_lines.append(f"  Max clusters per head: {summary_data['max_good_clusters_per_head']}")
    report_lines.append("")
    
    # Top performers
    head_performance = []
    for head_id, data in head_data.items():
        if len(data['good_clusters']) > 0:
            avg_score = np.mean([c['score'] for c in data['good_clusters']])
            head_performance.append({
                'head_id': head_id,
                'layer': data['layer'],
                'head': data['head'],
                'num_clusters': len(data['good_clusters']),
                'avg_score': avg_score
            })
    
    head_performance.sort(key=lambda x: (x['num_clusters'], x['avg_score']), reverse=True)
    
    report_lines.append("TOP 10 PERFORMING HEADS:")
    for i, head_info in enumerate(head_performance[:10]):
        report_lines.append(f"  {i+1:2}. L{head_info['layer']:2}H{head_info['head']:2} - "
                           f"{head_info['num_clusters']:2} clusters, avg score: {head_info['avg_score']:.3f}")
    report_lines.append("")
    
    # Category analysis
    category_heads = defaultdict(set)
    for head_id, data in head_data.items():
        for cluster in data['good_clusters']:
            cat = categorize_clusters(cluster['cluster_description'])
            category_heads[cat].add(head_id)
    
    report_lines.append("SPECIALIZATION BY CATEGORY:")
    for cat in sorted(category_heads.keys(), key=lambda x: len(category_heads[x]), reverse=True):
        report_lines.append(f"  {cat}: {len(category_heads[cat])} specialized heads")
    
    # Save report
    with open(output_dir / 'analysis_summary.txt', 'w') as f:
        f.write('\n'.join(report_lines))


def plot_attention_head_categories(head_data, output_dir):
    """Create attention head heatmap showing leading functional category for each head."""
    category_grid, head_labels, num_layers, num_heads, categories = create_head_category_grid_data(head_data)
    
    # Adjust figure size based on dimensions
    fig_width = max(12, num_heads * 0.8)
    fig_height = max(10, num_layers * 0.8)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    # Create custom colormap
    colors = ['#f0f0f0', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']  # Gray for no specialization + 6 category colors
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(colors)
    
    # Create heatmap
    im = ax.imshow(category_grid, cmap=cmap, aspect='equal', vmin=-1, vmax=len(categories)-1)
    
    # Add colorbar with custom labels
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar_labels = ['No Specialization'] + categories
    cbar.set_ticks(range(-1, len(categories)))
    cbar.set_ticklabels(cbar_labels)
    cbar.set_label('Leading Functional Category', rotation=270, labelpad=20, fontsize=12)
    
    # Set ticks and labels
    ax.set_xticks(range(num_heads))
    ax.set_yticks(range(num_layers))
    ax.set_xticklabels([f'H{i}' for i in range(num_heads)], fontsize=10)
    ax.set_yticklabels([f'L{i}' for i in range(num_layers)], fontsize=10)
    
    # Add text annotations for specialized heads
    for (layer, head), label in head_labels.items():
        ax.text(head, layer, label.split('\n')[1] + '\n' + label.split('\n')[2], 
                ha='center', va='center', fontsize=8, fontweight='bold')
    
    # Styling
    ax.set_xlabel('Head Index', fontsize=14, fontweight='bold')
    ax.set_ylabel('Layer Index', fontsize=14, fontweight='bold')
    ax.set_title(f'Attention Head Leading Functional Categories\\n({num_layers} layers × {num_heads} heads)', 
                 fontsize=16, fontweight='bold', pad=20)
    
    # Add grid
    ax.set_xticks(np.arange(-0.5, num_heads, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, num_layers, 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=1)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'attention_heads_categories.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_attention_head_top_clusters(head_data, output_dir):
    """Create attention head heatmap showing top 10 most frequent clusters with legend."""
    head_cluster_grid, head_labels, num_layers, num_heads, top_clusters, cluster_counts = create_head_top_clusters_data(head_data)
    
    # Create figure with subplots - main grid and legend
    fig = plt.figure(figsize=(20, max(12, num_layers * 0.6)))
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.1)
    
    # Main attention head grid
    ax_main = fig.add_subplot(gs[0])
    
    # Create custom colormap for top clusters
    colors = ['#f0f0f0'] + list(plt.cm.tab10.colors[:min(10, len(top_clusters))])  # Gray + distinct colors
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(colors)
    
    # Create heatmap
    im = ax_main.imshow(head_cluster_grid, cmap=cmap, aspect='equal', vmin=-1, vmax=len(top_clusters)-1)
    
    # Set ticks and labels for main grid
    ax_main.set_xticks(range(num_heads))
    ax_main.set_yticks(range(num_layers))
    ax_main.set_xticklabels([f'H{i}' for i in range(num_heads)], fontsize=10)
    ax_main.set_yticklabels([f'L{i}' for i in range(num_layers)], fontsize=10)
    
    # Add text annotations for specialized heads
    for (layer, head), label in head_labels.items():
        lines = label.split('\n')
        ax_main.text(head, layer, lines[1] + '\n' + lines[2], 
                    ha='center', va='center', fontsize=7, fontweight='bold')
    
    # Styling for main grid
    ax_main.set_xlabel('Head Index', fontsize=14, fontweight='bold')
    ax_main.set_ylabel('Layer Index', fontsize=14, fontweight='bold')
    ax_main.set_title(f'Attention Heads × Top {len(top_clusters)} Most Frequent Clusters\\n({num_layers} layers × {num_heads} heads)', 
                     fontsize=16, fontweight='bold', pad=20)
    
    # Add grid
    ax_main.set_xticks(np.arange(-0.5, num_heads, 1), minor=True)
    ax_main.set_yticks(np.arange(-0.5, num_layers, 1), minor=True)
    ax_main.grid(which='minor', color='white', linestyle='-', linewidth=1)
    
    # Right panel - Cluster legend
    ax_legend = fig.add_subplot(gs[1])
    ax_legend.set_xlim(0, 1)
    ax_legend.set_ylim(0, len(top_clusters) + 1)
    
    # Create legend showing top clusters
    for i, cluster in enumerate(top_clusters):
        y_pos = len(top_clusters) - i
        color = colors[i + 1]  # +1 because colors[0] is gray for no specialization
        
        # Draw colored rectangle
        rect = plt.Rectangle((0.05, y_pos - 0.4), 0.1, 0.8, facecolor=color, edgecolor='black')
        ax_legend.add_patch(rect)
        
        # Add cluster text
        cluster_text = cluster if len(cluster) <= 40 else cluster[:37] + "..."
        count = cluster_counts[cluster]
        ax_legend.text(0.2, y_pos, f"{cluster_text} ({count} heads)", 
                      fontsize=10, va='center', ha='left')
    
    # Add "No Specialization" at top
    rect = plt.Rectangle((0.05, len(top_clusters) + 0.6), 0.1, 0.8, facecolor='#f0f0f0', edgecolor='black')
    ax_legend.add_patch(rect)
    ax_legend.text(0.2, len(top_clusters) + 1, "No Specialization", 
                  fontsize=10, va='center', ha='left', style='italic')
    
    # Style legend panel
    ax_legend.set_title(f'Top {len(top_clusters)} Most Frequent Clusters', fontsize=14, fontweight='bold', pad=20)
    ax_legend.set_xticks([])
    ax_legend.set_yticks([])
    ax_legend.spines['top'].set_visible(False)
    ax_legend.spines['right'].set_visible(False)
    ax_legend.spines['bottom'].set_visible(False)
    ax_legend.spines['left'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'attention_heads_top_clusters.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Create visualizations for attention head analysis')
    parser.add_argument('results_dir', help='Directory containing analysis results')
    parser.add_argument('--output-dir', default=None, help='Output directory for plots')
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir
    
    # Create plots and analysis subdirectories
    plots_dir = output_dir / 'plots'
    analysis_dir = output_dir / 'analysis'
    plots_dir.mkdir(exist_ok=True)
    analysis_dir.mkdir(exist_ok=True)
    
    print("Loading analysis data...")
    head_data, summary_data = load_analysis_data(results_dir)
    
    print("Creating visualizations...")
    
    print("  1. Attention head heatmap grid...")
    plot_attention_head_heatmap(head_data, plots_dir)
    
    print("  2. Attention head categories...")
    plot_attention_head_categories(head_data, plots_dir)
    
    print("  3. Attention head top clusters...")
    plot_attention_head_top_clusters(head_data, plots_dir)
    
    print("  4. Functional specialization matrix...")
    plot_functional_specialization_matrix(head_data, plots_dir)
    
    print("  5. Layer-wise performance analysis...")
    plot_layer_wise_analysis(head_data, plots_dir)
    
    print("  6. Top performers spotlight...")
    plot_top_performers(head_data, plots_dir)
    
    print("  7. Functional category distribution...")
    plot_category_distribution(head_data, plots_dir)
    
    print("  8. Performance tiers analysis...")
    plot_performance_tiers(head_data, plots_dir)
    
    print("  9. Summary report...")
    create_summary_report(head_data, summary_data, analysis_dir)
    
    print(f"\nVisualization complete! Files saved to:")
    print(f"  Plots: {plots_dir}")
    print(f"  Analysis: {analysis_dir}")
    print("Generated files:")
    print("  Plots:")
    for file in sorted(plots_dir.glob("*.png")):
        print(f"    - {file.name}")
    print("  Analysis:")
    for file in sorted(analysis_dir.glob("*.txt")):
        print(f"    - {file.name}")


if __name__ == "__main__":
    main()