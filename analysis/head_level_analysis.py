#!/usr/bin/env python3
"""
Head-Level Assignment Analysis Script

Implements validation head-level scoring and assignment following Section 4.4:
- Total heads labeled per dimension with % model coverage
- Multi-label rate (avg #labels/head, % heads with ≥2 labels)
- Agreement between SI and Map labels (NMI, overlap metrics)

Settings from paper:
- Coverage: nSI = 500 for Salient Inputs, ksrc = 10 (GPT-2/GPT2-XL), 50 (GEMMA-2) for Mappings
- Head-level thresholds: τSI = τMap = 0.15 for all clusters
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict, Counter
import logging
from sklearn.metrics import normalized_mutual_info_score
import argparse
import ast

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HeadLevelAnalyzer:
    def __init__(self, output_dir: str = "../output"):
        self.output_dir = Path(output_dir)
        self.models = ["gpt2", "gpt2-xl", "gemma2"]
        self.methods = ["matrix_a", "matrix_b"]  # SI and Map
        self.clustering_methods = [
            "threshold__overlap_false__thr_0.25",
            "threshold__overlap_false__thr_0.35",
            "threshold__overlap_false__thr_0.50",
            "threshold__overlap_true__thr_0.25",
            "threshold__overlap_true__thr_0.35",
            "threshold__overlap_true__thr_0.50"
        ]

        # Head-level assignment thresholds from paper
        self.tau_si = 0.15  # τSI(c) = 0.15 for all c ∈ CSI
        self.tau_map = 0.15  # τMap(c) = 0.15 for all c ∈ CMap

        # Coverage settings from paper
        self.coverage_settings = {
            "nSI": 500,  # top-n salient tokens per head for Salient Inputs
            "ksrc_gpt2": 10,     # top-ksrc targets for GPT-2
            "ksrc_gpt2xl": 10,   # top-ksrc targets for GPT-2-XL
            "ksrc_gemma2": 50    # top-ksrc targets for GEMMA-2
        }

        # Cache for gemini session data
        self._gemini_cache = {}

    def get_model_head_dimensions(self, model: str) -> Tuple[int, int]:
        """Get the number of layers and heads per layer for a model."""
        defaults = {
            'gpt2': (12, 12),
            'gpt2-xl': (48, 25),
            'gemma2': (26, 16)
        }
        return defaults.get(model, (12, 12))

    def get_dimension_k_value(self, model: str, method: str) -> str:
        """Get the appropriate k value for a model and dimension according to paper specifications."""
        if method == "matrix_a":  # SI (Salient Inputs)
            # nSI = 500 for all models
            return "k500"
        else:  # method == "matrix_b" - Map (Mappings)
            # ksrc = 10 for GPT-2/GPT2-XL, ksrc = 50 for GEMMA-2
            if model.lower() in ["gpt2", "gpt2-xl"]:
                return "k10"
            elif model.lower() == "gemma2":
                return "k50"
            else:
                # Default fallback
                return "k10"

    def load_gemini_session_data(self, model: str, method: str, clustering_method: str) -> Dict:
        """Load gemini session data for enriching cluster information."""
        cache_key = f"{model}_{method}_{clustering_method}"

        if cache_key in self._gemini_cache:
            return self._gemini_cache[cache_key]

        gemini_data = {}
        gemini_path = self.output_dir / model / "gemini_sessions"

        if not gemini_path.exists():
            logger.warning(f"Gemini sessions path not found: {gemini_path}")
            self._gemini_cache[cache_key] = gemini_data
            return gemini_data

        # Determine which gemini files to load based on method
        if method == "matrix_a":
            # Load mapping data (concepts and tokens)
            files_to_load = [
                ("salient_concepts", ["cluster_id", "concept", "tokens"]),
                ("salient_datasets", ["cluster_id", "input_concept", "tokens"])
            ]
        else:  # matrix_b
            # Load mapping data (functions and datasets)
            files_to_load = [
                ("mapping_functions", ["cluster_id", "input_mappings", "function", "confidence"]),
                ("mappings_datasets", ["cluster_id", "input_function", "pairs"])
            ]

        for folder_name, expected_columns in files_to_load:
            csv_file = gemini_path / folder_name / f"{clustering_method}.csv"

            if csv_file.exists():
                try:
                    df = pd.read_csv(csv_file)

                    for _, row in df.iterrows():
                        cluster_id = row['cluster_id']

                        if cluster_id not in gemini_data:
                            gemini_data[cluster_id] = {}

                        # Store all available data for this cluster
                        for col in df.columns:
                            if col != 'cluster_id':
                                value = row[col]
                                # Parse JSON-like strings for tokens and pairs
                                if col in ['tokens', 'pairs'] and isinstance(value, str):
                                    try:
                                        value = ast.literal_eval(value)
                                    except (ValueError, SyntaxError):
                                        # Keep as string if parsing fails
                                        pass
                                gemini_data[cluster_id][col] = value

                except Exception as e:
                    logger.error(f"Error loading {csv_file}: {e}")

        self._gemini_cache[cache_key] = gemini_data
        return gemini_data

    def get_cluster_display_info(self, cluster_id: str, clustering_method: str, model: str, method: str) -> Dict:
        """Get display-friendly information for a cluster."""
        gemini_data = self.load_gemini_session_data(model, method, clustering_method)

        display_info = {
            'cluster_id': cluster_id,
            'clustering_method': clustering_method,
            'display_name': cluster_id,
            'description': clustering_method,
            'sample_data': [],
            'confidence': None
        }

        if cluster_id in gemini_data:
            info = gemini_data[cluster_id]

            if method == "matrix_a":
                # Matrix A: Show concept and tokens
                display_info['display_name'] = info.get('input_concept', info.get('concept', cluster_id))
                display_info['description'] = info.get('concept', info.get('input_concept', 'Salient concept cluster'))

                # Get sample tokens
                tokens = info.get('tokens', info.get('input_tokens', []))
                if isinstance(tokens, str):
                    # Parse pipe-separated tokens
                    display_info['sample_data'] = [t.strip() for t in tokens.split('|')[:10]]
                elif isinstance(tokens, list):
                    display_info['sample_data'] = tokens[:10]

            else:  # matrix_b
                # Matrix B: Show function and pairs
                display_info['display_name'] = info.get('input_function', info.get('function', cluster_id))
                display_info['description'] = info.get('function', info.get('input_function', 'Mapping function cluster'))

                # Get sample pairs
                pairs = info.get('pairs', [])
                if isinstance(pairs, list) and pairs:
                    # Take first 5 pairs for display
                    display_info['sample_data'] = pairs[:5]

            display_info['confidence'] = info.get('confidence')

        return display_info

    def get_dataset_canonical_name(self, cluster_id: str, model: str, method: str, clustering_method: str) -> str:
        """Get canonical name for a cluster_id using Gemini-provided description with lowercasing."""
        display_info = self.get_cluster_display_info(cluster_id, clustering_method, model, method)
        return display_info['description'].lower()

    def deduplicate_assignments_by_canonical_name(self, assignments: List[Dict], model: str, method: str) -> List[Dict]:
        """Deduplicate assignments by canonical dataset names, keeping highest scores."""
        if not assignments:
            return assignments

        # Group by canonical name
        canonical_groups = defaultdict(list)

        for assignment in assignments:
            cluster_id = assignment['cluster_id']
            clustering_method = assignment['clustering_method']
            canonical_name = self.get_dataset_canonical_name(cluster_id, model, method, clustering_method)
            canonical_groups[canonical_name].append(assignment)

        # Keep highest scoring assignment for each canonical name
        deduplicated = []
        for canonical_name, group in canonical_groups.items():
            # Sort by score descending and take the highest
            best_assignment = max(group, key=lambda x: x['score'])
            # Update cluster_id to reflect canonical name for consistency
            best_assignment = best_assignment.copy()
            best_assignment['canonical_name'] = canonical_name
            deduplicated.append(best_assignment)

        return deduplicated

    def load_cluster_data(self, model: str, method: str, k: str, clustering_method: str) -> Dict:
        """Load all cluster data for a specific configuration."""
        cluster_path = self.output_dir / model / "validation" / method / k / clustering_method

        if not cluster_path.exists():
            logger.warning(f"Path not found: {cluster_path}")
            return {}

        clusters = {}
        # Matrix_a uses token_coverage, matrix_b uses pair_coverage
        patterns = ["cluster_*_token_coverage.json", "cluster_*_pair_coverage.json"]

        for pattern in patterns:
            cluster_files = list(cluster_path.glob(pattern))
            if cluster_files:
                break

        for cluster_file in cluster_files:
            try:
                with open(cluster_file, 'r') as f:
                    cluster_data = json.load(f)

                    # Skip clusters with empty head scores or early termination
                    all_head_scores = cluster_data.get('all_head_scores', {})
                    early_terminated = cluster_data.get('early_terminated', False)

                    if not all_head_scores or early_terminated:
                        logger.debug(f"Skipping {cluster_file.name}: empty head scores or early terminated")
                        continue

                    cluster_id = cluster_data.get('cluster_id', cluster_file.stem)
                    clusters[cluster_id] = cluster_data
            except Exception as e:
                logger.error(f"Error loading {cluster_file}: {e}")

        return clusters

    def extract_head_assignments(self, model: str, method: str, k: str) -> Dict[str, Dict]:
        """
        Extract head assignments above threshold for all clustering methods with deduplication.
        Returns: {head_key: {'SI': [assignments], 'MAP': [assignments]}}
        """
        head_assignments = defaultdict(lambda: {'SI': [], 'MAP': []})
        threshold = self.tau_si if method == "matrix_a" else self.tau_map
        dimension = 'SI' if method == "matrix_a" else 'MAP'

        for clustering_method in self.clustering_methods:
            clusters = self.load_cluster_data(model, method, k, clustering_method)

            for cluster_id, cluster_data in clusters.items():
                all_head_scores = cluster_data.get('all_head_scores', {})

                for head_idx, head_info in all_head_scores.items():
                    score = head_info.get('score', 0)
                    if score >= threshold:
                        layer = head_info.get('layer')
                        head = head_info.get('head')
                        head_key = f"L{layer}H{head}"

                        # Store cluster assignment for this head
                        cluster_info = {
                            'cluster_id': cluster_id,
                            'clustering_method': clustering_method,
                            'score': score
                        }
                        head_assignments[head_key][dimension].append(cluster_info)

        # Deduplicate assignments by canonical names for each head
        for head_key in head_assignments:
            for dim in ['SI', 'MAP']:
                if head_assignments[head_key][dim]:
                    head_assignments[head_key][dim] = self.deduplicate_assignments_by_canonical_name(
                        head_assignments[head_key][dim], model, method
                    )

        return dict(head_assignments)

    def calculate_coverage_metrics(self, head_assignments: Dict, model: str) -> Dict:
        """Calculate coverage metrics for a model."""
        num_layers, num_heads = self.get_model_head_dimensions(model)
        total_heads = num_layers * num_heads

        # Count heads with assignments per dimension
        si_heads = set()
        map_heads = set()

        for head_key, assignments in head_assignments.items():
            if assignments['SI']:
                si_heads.add(head_key)
            if assignments['MAP']:
                map_heads.add(head_key)

        # Calculate coverage percentages
        si_coverage = len(si_heads) / total_heads * 100
        map_coverage = len(map_heads) / total_heads * 100

        return {
            'total_heads': total_heads,
            'si_labeled_heads': len(si_heads),
            'map_labeled_heads': len(map_heads),
            'si_coverage_pct': si_coverage,
            'map_coverage_pct': map_coverage,
            'si_heads': si_heads,
            'map_heads': map_heads
        }

    def analyze_multi_label_patterns(self, head_assignments: Dict) -> Dict:
        """Analyze multi-label patterns across heads using canonical names."""
        si_label_counts = []
        map_label_counts = []

        for head_key, assignments in head_assignments.items():
            # Count unique canonical names per dimension
            si_canonical_names = set(a.get('canonical_name', a['cluster_id']) for a in assignments['SI'])
            map_canonical_names = set(a.get('canonical_name', a['cluster_id']) for a in assignments['MAP'])

            si_label_counts.append(len(si_canonical_names))
            map_label_counts.append(len(map_canonical_names))

        # Calculate multi-label statistics
        def calc_multilabel_stats(label_counts, dimension):
            if not label_counts:
                return {
                    f'{dimension.lower()}_avg_labels_per_head': 0,
                    f'{dimension.lower()}_pct_heads_multi_label': 0,
                    f'{dimension.lower()}_heads_with_labels': 0
                }

            heads_with_labels = sum(1 for c in label_counts if c > 0)
            heads_multi_label = sum(1 for c in label_counts if c >= 2)
            avg_labels = np.mean([c for c in label_counts if c > 0]) if heads_with_labels > 0 else 0
            pct_multi_label = heads_multi_label / heads_with_labels * 100 if heads_with_labels > 0 else 0

            return {
                f'{dimension.lower()}_avg_labels_per_head': avg_labels,
                f'{dimension.lower()}_pct_heads_multi_label': pct_multi_label,
                f'{dimension.lower()}_heads_with_labels': heads_with_labels,
                f'{dimension.lower()}_heads_multi_label': heads_multi_label
            }

        si_stats = calc_multilabel_stats(si_label_counts, 'SI')
        map_stats = calc_multilabel_stats(map_label_counts, 'MAP')

        return {**si_stats, **map_stats}

    def compute_cross_dimension_agreement(self, head_assignments: Dict) -> Dict:
        """Compute agreement between SI and Map labels using canonical names."""
        heads_both_dimensions = []
        si_labels = []
        map_labels = []

        # Find heads that have assignments in both dimensions
        for head_key, assignments in head_assignments.items():
            if assignments['SI'] and assignments['MAP']:
                heads_both_dimensions.append(head_key)

                # Get unique canonical names for each dimension
                si_canonical = set(a.get('canonical_name', a['cluster_id']) for a in assignments['SI'])
                map_canonical = set(a.get('canonical_name', a['cluster_id']) for a in assignments['MAP'])

                si_labels.append(si_canonical)
                map_labels.append(map_canonical)

        if not heads_both_dimensions:
            return {
                'heads_both_dimensions': 0,
                'nmi_score': 0,
                'overlap_jaccard': 0,
                'pct_heads_matching_concepts': 0
            }

        # Calculate overlap-based agreement (Jaccard similarity)
        jaccard_scores = []
        matching_concepts = 0

        for si_set, map_set in zip(si_labels, map_labels):
            intersection = len(si_set.intersection(map_set))
            union = len(si_set.union(map_set))
            jaccard = intersection / union if union > 0 else 0
            jaccard_scores.append(jaccard)

            if intersection > 0:
                matching_concepts += 1

        avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0
        pct_matching = matching_concepts / len(heads_both_dimensions) * 100 if heads_both_dimensions else 0

        # For NMI, we need to create label vectors
        # Convert sets to binary vectors for each unique canonical name across all heads
        all_canonical_names = set()
        for si_set, map_set in zip(si_labels, map_labels):
            all_canonical_names.update(si_set)
            all_canonical_names.update(map_set)

        name_to_idx = {name: i for i, name in enumerate(sorted(all_canonical_names))}

        # Create binary vectors
        si_vectors = []
        map_vectors = []

        for si_set, map_set in zip(si_labels, map_labels):
            si_vec = [1 if name in si_set else 0 for name in sorted(all_canonical_names)]
            map_vec = [1 if name in map_set else 0 for name in sorted(all_canonical_names)]
            si_vectors.append(si_vec)
            map_vectors.append(map_vec)

        # Calculate NMI if we have enough data
        nmi_score = 0
        if len(si_vectors) > 1 and any(sum(vec) > 0 for vec in si_vectors + map_vectors):
            try:
                # Flatten vectors for NMI calculation
                si_flat = [i for i, vec in enumerate(si_vectors) for j, val in enumerate(vec) if val == 1]
                map_flat = [i for i, vec in enumerate(map_vectors) for j, val in enumerate(vec) if val == 1]

                if si_flat and map_flat:
                    # Create aligned label vectors for NMI
                    max_len = max(len(si_flat), len(map_flat))
                    si_aligned = si_flat + [-1] * (max_len - len(si_flat))
                    map_aligned = map_flat + [-1] * (max_len - len(map_flat))
                    nmi_score = normalized_mutual_info_score(si_aligned, map_aligned)
            except Exception as e:
                logger.warning(f"NMI calculation failed: {e}")
                nmi_score = 0

        return {
            'heads_both_dimensions': len(heads_both_dimensions),
            'nmi_score': nmi_score,
            'overlap_jaccard': avg_jaccard,
            'pct_heads_matching_concepts': pct_matching
        }

    def analyze_per_layer_coverage(self, head_assignments: Dict, model: str) -> Dict:
        """Analyze coverage and assignments per layer for each dimension using canonical names."""
        num_layers, num_heads = self.get_model_head_dimensions(model)

        # Initialize per-layer data structures
        layer_data = {
            'SI': {layer: {'heads_covered': set(), 'datasets': set(), 'total_assignments': 0}
                   for layer in range(num_layers)},
            'MAP': {layer: {'heads_covered': set(), 'datasets': set(), 'total_assignments': 0}
                    for layer in range(num_layers)}
        }

        # Process each head assignment
        for head_key, assignments in head_assignments.items():
            # Parse layer from head_key (format: L{layer}H{head})
            layer = int(head_key.split('H')[0][1:])

            # Process SI dimension
            if assignments['SI']:
                layer_data['SI'][layer]['heads_covered'].add(head_key)
                si_canonical_names = set(a.get('canonical_name', a['cluster_id']) for a in assignments['SI'])
                layer_data['SI'][layer]['datasets'].update(si_canonical_names)
                layer_data['SI'][layer]['total_assignments'] += len(assignments['SI'])

            # Process MAP dimension
            if assignments['MAP']:
                layer_data['MAP'][layer]['heads_covered'].add(head_key)
                map_canonical_names = set(a.get('canonical_name', a['cluster_id']) for a in assignments['MAP'])
                layer_data['MAP'][layer]['datasets'].update(map_canonical_names)
                layer_data['MAP'][layer]['total_assignments'] += len(assignments['MAP'])

        return layer_data

    def generate_detailed_dimension_report(self, head_assignments: Dict, dimension: str, model: str) -> Dict:
        """Generate detailed report for a specific dimension using canonical names."""
        dimension_assignments = []

        for head_key, assignments in head_assignments.items():
            if assignments[dimension]:
                unique_canonical_names = set(a.get('canonical_name', a['cluster_id']) for a in assignments[dimension])
                dimension_assignments.append(len(unique_canonical_names))

        if not dimension_assignments:
            return {
                f'{dimension.lower()}_heads_any_assignment': 0,
                f'{dimension.lower()}_heads_multi_assignment': 0,
                # Skip single/multi percentage columns
                # f'{dimension.lower()}_pct_single_label': 0,
                # f'{dimension.lower()}_pct_multi_label': 0,
                f'{dimension.lower()}_max_assignments_per_head': 0,
                f'{dimension.lower()}_total_unique_datasets': 0
            }

        heads_any = len(dimension_assignments)
        heads_multi = sum(1 for count in dimension_assignments if count >= 2)
        heads_single = heads_any - heads_multi

        # Skip percentage calculations for single/multi labels
        # pct_single = (heads_single / heads_any * 100) if heads_any > 0 else 0
        # pct_multi = (heads_multi / heads_any * 100) if heads_any > 0 else 0

        # Count total unique canonical names across all heads
        all_canonical_names = set()
        for assignments in head_assignments.values():
            if assignments[dimension]:
                canonical_names = set(a.get('canonical_name', a['cluster_id']) for a in assignments[dimension])
                all_canonical_names.update(canonical_names)

        return {
            f'{dimension.lower()}_heads_any_assignment': heads_any,
            f'{dimension.lower()}_heads_multi_assignment': heads_multi,
            # Skip single/multi percentage columns
            # f'{dimension.lower()}_pct_single_label': pct_single,
            # f'{dimension.lower()}_pct_multi_label': pct_multi,
            f'{dimension.lower()}_max_assignments_per_head': max(dimension_assignments) if dimension_assignments else 0,
            f'{dimension.lower()}_total_unique_datasets': len(all_canonical_names)
        }

    def create_layer_wise_summary(self, layer_data: Dict, model: str) -> pd.DataFrame:
        """Create layer-wise summary statistics."""
        num_layers, num_heads = self.get_model_head_dimensions(model)

        summary_rows = []

        for layer in range(num_layers):
            si_data = layer_data['SI'][layer]
            map_data = layer_data['MAP'][layer]

            row = {
                'model': model.upper(),
                'layer': layer,
                'total_heads_in_layer': num_heads,
                'si_heads_covered': len(si_data['heads_covered']),
                'si_coverage_pct': len(si_data['heads_covered']) / num_heads * 100,
                'si_unique_datasets': len(si_data['datasets']),
                'si_total_assignments': si_data['total_assignments'],
                'si_avg_assignments_per_head': si_data['total_assignments'] / len(si_data['heads_covered']) if si_data['heads_covered'] else 0,
                'map_heads_covered': len(map_data['heads_covered']),
                'map_coverage_pct': len(map_data['heads_covered']) / num_heads * 100,
                'map_unique_datasets': len(map_data['datasets']),
                'map_total_assignments': map_data['total_assignments'],
                'map_avg_assignments_per_head': map_data['total_assignments'] / len(map_data['heads_covered']) if map_data['heads_covered'] else 0
            }

            summary_rows.append(row)

        return pd.DataFrame(summary_rows)

    def analyze_model(self, model: str) -> Tuple[List[Dict], pd.DataFrame, Dict]:
        """Perform complete head-level analysis for a single model using paper-specified k values.
        Returns separate results for SI and MAP dimensions."""
        logger.info(f"Analyzing model: {model.upper()}")

        # Get dimension-specific k values according to paper specifications
        si_k = self.get_dimension_k_value(model, "matrix_a")  # k500 for all models
        map_k = self.get_dimension_k_value(model, "matrix_b")  # k10 for GPT, k50 for GEMMA-2

        logger.info(f"Using k values: SI={si_k}, Map={map_k}")

        # Extract head assignments for both dimensions with correct k values
        si_assignments = self.extract_head_assignments(model, "matrix_a", si_k)
        map_assignments = self.extract_head_assignments(model, "matrix_b", map_k)

        # Merge assignments
        all_head_keys = set(si_assignments.keys()) | set(map_assignments.keys())
        merged_assignments = {}

        for head_key in all_head_keys:
            merged_assignments[head_key] = {
                'SI': si_assignments.get(head_key, {}).get('SI', []),
                'MAP': map_assignments.get(head_key, {}).get('MAP', [])
            }

        # Calculate metrics for both dimensions
        coverage_metrics = self.calculate_coverage_metrics(merged_assignments, model)
        multilabel_metrics = self.analyze_multi_label_patterns(merged_assignments)

        # Calculate enhanced metrics
        layer_data = self.analyze_per_layer_coverage(merged_assignments, model)
        si_detailed = self.generate_detailed_dimension_report(merged_assignments, 'SI', model)
        map_detailed = self.generate_detailed_dimension_report(merged_assignments, 'MAP', model)
        layer_summary = self.create_layer_wise_summary(layer_data, model)

        # Create separate results for SI and MAP dimensions
        si_result = {
            'model': model.upper(),
            'dimension': 'SI',
            'total_heads': coverage_metrics['total_heads'],
            'labeled_heads': coverage_metrics['si_labeled_heads'],
            'coverage_pct': coverage_metrics['si_coverage_pct'],
            'heads_any_assignment': si_detailed['si_heads_any_assignment'],
            'heads_multi_assignment': si_detailed['si_heads_multi_assignment'],
            'max_assignments_per_head': si_detailed['si_max_assignments_per_head'],
            'total_unique_datasets': si_detailed['si_total_unique_datasets'],
            'avg_labels_per_head': multilabel_metrics['si_avg_labels_per_head'],
            'pct_heads_multi_label': multilabel_metrics['si_pct_heads_multi_label']
        }

        map_result = {
            'model': model.upper(),
            'dimension': 'MAP',
            'total_heads': coverage_metrics['total_heads'],
            'labeled_heads': coverage_metrics['map_labeled_heads'],
            'coverage_pct': coverage_metrics['map_coverage_pct'],
            'heads_any_assignment': map_detailed['map_heads_any_assignment'],
            'heads_multi_assignment': map_detailed['map_heads_multi_assignment'],
            'max_assignments_per_head': map_detailed['map_max_assignments_per_head'],
            'total_unique_datasets': map_detailed['map_total_unique_datasets'],
            'avg_labels_per_head': multilabel_metrics['map_avg_labels_per_head'],
            'pct_heads_multi_label': multilabel_metrics['map_pct_heads_multi_label']
        }

        # Detailed results for separate reporting
        detailed_results = {
            'layer_data': layer_data,
            'merged_assignments': merged_assignments
        }

        return [si_result, map_result], layer_summary, detailed_results

    def generate_comprehensive_report(self, results: List[Dict]) -> pd.DataFrame:
        """Generate comprehensive head-level analysis report with separate rows for each dimension."""
        df = pd.DataFrame(results)

        # Reorder columns for the new structure (dimension-specific rows)
        column_order = [
            'model', 'dimension', 'total_heads', 'labeled_heads', 'coverage_pct',
            'heads_any_assignment', 'heads_multi_assignment', 'max_assignments_per_head',
            'total_unique_datasets', 'avg_labels_per_head', 'pct_heads_multi_label'
        ]

        # Reorder columns that exist
        existing_columns = [col for col in column_order if col in df.columns]
        df = df[existing_columns]

        return df


def main():
    parser = argparse.ArgumentParser(description='Head-Level Assignment Analysis with Paper-Specified K Values')
    parser.add_argument('--output_dir', default='../output', help='Output directory path')
    parser.add_argument('--models', nargs='+', default=['gpt2', 'gpt2-xl', 'gemma2'],
                       help='Models to analyze')
    parser.add_argument('--save_csv', default='head_level_analysis_results.csv',
                       help='CSV file to save main results')
    parser.add_argument('--save_layer_csv', default='layer_wise_analysis_results.csv',
                       help='CSV file to save per-layer results')

    args = parser.parse_args()

    analyzer = HeadLevelAnalyzer(args.output_dir)
    results = []
    all_layer_summaries = []

    logger.info("Starting head-level analysis with paper-specified k values:")
    logger.info("SI (Salient Inputs): k=500 for all models")
    logger.info("Map (Mappings): k=10 for GPT-2/GPT2-XL, k=50 for GEMMA-2")

    for model in args.models:
        try:
            model_results, layer_summary, detailed_results = analyzer.analyze_model(model)
            # model_results is now a list containing [si_result, map_result]
            results.extend(model_results)  # Add both SI and MAP results to the list
            all_layer_summaries.append(layer_summary)
            logger.info(f"Completed analysis for {model.upper()}")
        except Exception as e:
            logger.error(f"Error analyzing {model}: {e}")
            continue

    if results:
        # Generate main report
        report_df = analyzer.generate_comprehensive_report(results)

        # Combine all layer summaries
        if all_layer_summaries:
            combined_layer_df = pd.concat(all_layer_summaries, ignore_index=True)
        else:
            combined_layer_df = pd.DataFrame()

        # Save to CSV files
        report_df.to_csv(args.save_csv, index=False)
        if not combined_layer_df.empty:
            combined_layer_df.to_csv(args.save_layer_csv, index=False)
            logger.info(f"Layer-wise results saved to {args.save_layer_csv}")
        logger.info(f"Main results saved to {args.save_csv}")

        # Print summary
        print("\n" + "="*120)
        print("HEAD-LEVEL ASSIGNMENT ANALYSIS RESULTS - SEPARATE ROWS PER DIMENSION")
        print("="*120)

        # Print key columns for overview (new structure with dimension-specific rows)
        summary_cols = ['model', 'dimension', 'total_heads', 'labeled_heads', 'coverage_pct',
                       'heads_any_assignment', 'heads_multi_assignment', 'total_unique_datasets']
        existing_summary_cols = [col for col in summary_cols if col in report_df.columns]
        if existing_summary_cols:
            print(report_df[existing_summary_cols].to_string(index=False))

        print("\n" + "="*120)
        print("DETAILED METRICS")
        print("="*120)
        print(report_df.to_string(index=False, float_format='%.3f'))

        if not combined_layer_df.empty:
            print("\n" + "="*120)
            print("PER-LAYER COVERAGE SAMPLE (First 15 layers)")
            print("="*120)
            sample_layer_cols = ['model', 'layer', 'total_heads_in_layer', 'si_heads_covered', 'si_unique_datasets',
                               'map_heads_covered', 'map_unique_datasets']
            existing_layer_cols = [col for col in sample_layer_cols if col in combined_layer_df.columns]
            if existing_layer_cols:
                print(combined_layer_df[existing_layer_cols].head(15).to_string(index=False))

        print("="*120)

    else:
        logger.error("No results generated")


if __name__ == "__main__":
    main()