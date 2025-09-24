#!/usr/bin/env python3
"""
Cluster Validation Pipeline for Matrix A (Salient Tokens) with Token Validation

For each clustering method, validates if clustered heads actually share salient tokens 
by testing token coverage across all model heads.

**NEW: Includes token validation to ensure only valid single tokens are used from Gemini datasets.**
**NEW: Skips clusters with fewer than 20 tokens to ensure statistical significance.**
"""

import os
import sys
import json
import csv
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any
from collections import defaultdict
import logging
from tqdm import tqdm
import ast

# Fix tokenizer parallelism warnings when using multiprocessing
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ClusterValidationPipeline:
    """Pipeline to validate cluster quality using salient token coverage with token validation"""
    
    def __init__(self, base_dir: str = "output", model_name: str = "gpt2", tokenizer=None, top_k: int = 1000):
        if tokenizer is None:
            raise ValueError("Tokenizer is required for proper token decoding. Cannot proceed without tokenizer.")
        self.base_dir = Path(base_dir)
        self.model_name = model_name
        self.tokenizer = tokenizer
        self.top_k = top_k
        self.model_dir = self.base_dir / model_name
        
        # Key directories
        self.cluster_results_dir = self.model_dir / "cluster_results"
        self.gemini_sessions_dir = self.model_dir / "gemini_sessions" / "salient_datasets"
        self.head_mappings_dir = self.model_dir / "new_head_mappings"
        self.validation_output_dir = self.model_dir / "validation" / "matrix_a" / f"k{top_k}"
        
        # Create output directory
        self.validation_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Model configuration - detect dynamically based on model name
        self._detect_model_structure()
        
        logger.info(f"Initialized Matrix A validation pipeline with token validation for {model_name}")
        logger.info(f"Model structure: {self.n_layers} layers × {self.n_heads_per_layer} heads = {self.total_heads} heads")
        logger.info(f"Using top-k = {top_k} tokens, output dir: {self.validation_output_dir}")
    
    def _detect_model_structure(self):
        """Detect model structure based on model name and available data"""
        if self.model_name == "gpt2":
            # GPT2: 12 layers × 12 heads = 144 total heads
            self.n_layers = 12
            self.n_heads_per_layer = 12
        elif self.model_name == "gpt2-xl":
            # GPT2-XL: 48 layers × 25 heads = 1200 total heads
            self.n_layers = 48
            self.n_heads_per_layer = 25
        elif self.model_name == "gemma2":
            # Gemma2: 26 layers × 8 heads = 208 total heads
            self.n_layers = 26
            self.n_heads_per_layer = 8
        else:
            # Generic fallback - try to infer from existing data
            # Check if we can find head mapping files to determine structure
            head_files = list(self.head_mappings_dir.glob("layer_*_head_*.npz"))
            if head_files:
                # Extract layer and head numbers from filenames
                layers, heads = set(), set()
                for f in head_files:
                    parts = f.stem.split('_')
                    if len(parts) >= 4:
                        try:
                            layer_num = int(parts[1])
                            head_num = int(parts[3])
                            layers.add(layer_num)
                            heads.add(head_num)
                        except ValueError:
                            continue
                
                if layers and heads:
                    self.n_layers = max(layers) + 1  # 0-indexed
                    self.n_heads_per_layer = max(heads) + 1  # 0-indexed
                else:
                    # Final fallback
                    logger.warning(f"Could not detect model structure for {self.model_name}, using GPT2 defaults")
                    self.n_layers = 12
                    self.n_heads_per_layer = 12
            else:
                # No data files found, use GPT2 defaults
                logger.warning(f"No head mapping files found for {self.model_name}, using GPT2 defaults")
                self.n_layers = 12
                self.n_heads_per_layer = 12
        
        self.total_heads = self.n_layers * self.n_heads_per_layer
    
    def _load_head_salient_tokens(self, layer: int, head: int) -> Set[str]:
        """Load top salient tokens for a specific head from NPZ cache"""
        npz_path = self.head_mappings_dir / f"layer_{layer}_head_{head}.npz"
        
        assert npz_path.exists(), f"Required NPZ file missing: {npz_path}"
        
        with np.load(npz_path, allow_pickle=False) as data:
            token_ids = data['tokens'][:self.top_k]  # Get top_k salient token IDs
            # Decode token IDs to actual token strings using the tokenizer
            decoded_tokens = set()
            for token_id in token_ids.astype(int):
                decoded_token = self.tokenizer.decode([token_id])
                decoded_tokens.add(decoded_token)
            return decoded_tokens
    
    def _is_valid_single_token(self, token_str: str) -> bool:
        """Check if a token string encodes to exactly one token and can be decoded back correctly"""
        if not token_str or not isinstance(token_str, str):
            return False
        
        try:
            # Clean the token string (remove quotes, whitespace)
            cleaned_token = token_str.strip().strip('"').strip("'")
            
            if not cleaned_token:
                return False
            
            # Encode the token string to token IDs
            token_ids = self.tokenizer.encode(cleaned_token, add_special_tokens=False)
            
            # Must encode to exactly one token
            if len(token_ids) != 1:
                return False
            
            # Decode back and check if it matches (handling potential whitespace/formatting differences)
            decoded = self.tokenizer.decode([token_ids[0]])
            
            # Check if the decoded version is equivalent to the original
            # Handle common tokenizer variations (leading/trailing spaces, case, etc.)
            if cleaned_token == decoded or cleaned_token == decoded.strip():
                return True
            
            # Some tokenizers add leading spaces for certain tokens
            if cleaned_token == decoded.lstrip() or f" {cleaned_token}" == decoded:
                return True
                
            return False
            
        except Exception as e:
            logger.debug(f"Token validation failed for '{token_str}': {e}")
            return False
    
    def _parse_token_list_with_validation(self, token_str: str) -> Tuple[Set[str], Dict[str, int]]:
        """Parse token list from CSV string format with validation
        
        Returns:
            Tuple of (valid_tokens, validation_stats)
            validation_stats: {'total': int, 'valid': int, 'invalid': int, 'invalid_reasons': dict}
        """
        validation_stats = {
            'total': 0,
            'valid': 0,
            'invalid': 0,
            'invalid_reasons': {
                'multi_token': 0,
                'encoding_error': 0,
                'empty_token': 0,
                'decoding_mismatch': 0
            }
        }
        
        parsed_tokens = set()
        
        try:
            # Handle string representation of list
            if token_str.startswith('[') and token_str.endswith(']'):
                tokens = ast.literal_eval(token_str)
                token_list = [str(token).strip('"') for token in tokens]
            else:
                # Fallback: split by comma
                token_list = [token.strip().strip('"') for token in token_str.split(',')]
        except Exception as e:
            logger.warning(f"Failed to parse token list: {e}")
            return set(), validation_stats
        
        for token in token_list:
            validation_stats['total'] += 1
            
            if self._is_valid_single_token(token):
                # Token is valid, add to results
                parsed_tokens.add(token)
                validation_stats['valid'] += 1
            else:
                # Track reasons for invalidity
                validation_stats['invalid'] += 1
                
                # Check specific reason for token invalidity
                if not token.strip():
                    validation_stats['invalid_reasons']['empty_token'] += 1
                else:
                    try:
                        cleaned_token = token.strip().strip('"').strip("'")
                        token_ids = self.tokenizer.encode(cleaned_token, add_special_tokens=False)
                        if len(token_ids) != 1:
                            validation_stats['invalid_reasons']['multi_token'] += 1
                        else:
                            validation_stats['invalid_reasons']['decoding_mismatch'] += 1
                    except:
                        validation_stats['invalid_reasons']['encoding_error'] += 1
        
        return parsed_tokens, validation_stats
    
    def _calculate_token_coverage_score(self, cluster_tokens: Set[str], head_tokens: Set[str]) -> float:
        """Calculate token coverage score between cluster tokens and head tokens"""
        if not cluster_tokens:
            return 0.0
        
        # Calculate intersection (both are now string sets)
        intersection = cluster_tokens.intersection(head_tokens)
        coverage_score = len(intersection) / len(cluster_tokens)
        
        return coverage_score
    
    def _validate_single_cluster(self, cluster_id: str, cluster_heads: List[Tuple[int, int]], 
                                cluster_tokens: Set[str]) -> Dict[str, Any]:
        """Validate a single cluster by testing token coverage across all heads"""
        
        # Calculate scores for all heads
        all_head_scores = {}
        within_cluster_scores = []
        outside_cluster_scores = []
        
        # Create set of cluster head indices for quick lookup
        cluster_head_indices = set()
        for layer, head in cluster_heads:
            head_idx = layer * self.n_heads_per_layer + head
            cluster_head_indices.add(head_idx)
        
        # Test coverage for all heads
        for layer in tqdm(range(self.n_layers), desc=f"Processing layers for {cluster_id}", leave=False):
            for head in range(self.n_heads_per_layer):
                head_idx = layer * self.n_heads_per_layer + head
                
                # Load head's salient tokens
                head_tokens = self._load_head_salient_tokens(layer, head)
                
                # Calculate coverage score
                score = self._calculate_token_coverage_score(cluster_tokens, head_tokens)
                all_head_scores[head_idx] = {
                    'layer': layer,
                    'head': head,
                    'score': score,
                    'in_cluster': head_idx in cluster_head_indices
                }
                
                # Categorize scores
                if head_idx in cluster_head_indices:
                    within_cluster_scores.append(score)
                else:
                    outside_cluster_scores.append(score)
        
        # Calculate statistics
        within_avg = np.mean(within_cluster_scores) if within_cluster_scores else 0.0
        outside_avg = np.mean(outside_cluster_scores) if outside_cluster_scores else 0.0
        within_std = np.std(within_cluster_scores) if within_cluster_scores else 0.0
        outside_std = np.std(outside_cluster_scores) if outside_cluster_scores else 0.0
        
        # Calculate ratio metrics (within/outside)
        ratio = within_avg / outside_avg if outside_avg > 0 else float('inf') if within_avg > 0 else 1.0
        
        # Calculate percentage improvement
        percentage_improvement = ((within_avg - outside_avg) / outside_avg * 100) if outside_avg > 0 else float('inf') if within_avg > 0 else 0.0
        
        # Calculate how many times better
        times_better = ratio
        
        # Calculate absolute improvement
        absolute_improvement = within_avg - outside_avg
        
        validation_result = {
            'cluster_id': cluster_id,
            'cluster_size': len(cluster_heads),
            'token_count': len(cluster_tokens),
            'cluster_heads': cluster_heads,
            'sample_tokens': list(cluster_tokens)[:20],  # Sample for inspection
            'metrics': {
                'within_cluster_avg': within_avg,
                'outside_cluster_avg': outside_avg,
                'difference': absolute_improvement,
                'ratio': ratio,  # within_avg / outside_avg
                'percentage_improvement': percentage_improvement,  # How much better as percentage
                'times_better': times_better,  # How many times better
                'absolute_improvement': absolute_improvement,  # Absolute difference
                'within_cluster_std': within_std,
                'outside_cluster_std': outside_std,
                'within_cluster_min': min(within_cluster_scores) if within_cluster_scores else 0.0,
                'within_cluster_max': max(within_cluster_scores) if within_cluster_scores else 0.0,
                'outside_cluster_max': max(outside_cluster_scores) if outside_cluster_scores else 0.0,
                'outside_cluster_min': min(outside_cluster_scores) if outside_cluster_scores else 0.0,
            },
            'all_head_scores': all_head_scores
        }
        
        logger.info(f"Cluster {cluster_id} validation: within_avg={within_avg:.4f}, outside_avg={outside_avg:.4f}, "
                   f"improvement={percentage_improvement:.1f}%, {times_better:.2f}x better, abs_diff={absolute_improvement:.4f}")
        
        return validation_result
    
    def _load_cluster_definitions(self, method_dir: Path) -> Dict[int, List[Tuple[int, int]]]:
        """Load cluster definitions from matrix_a_threshold_clusters.csv"""
        csv_path = method_dir / "matrix_a_threshold_clusters.csv"
        
        assert csv_path.exists(), f"Required cluster definition file missing: {csv_path}"
        
        clusters = defaultdict(list)
        
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            cluster_id = int(row['cluster_id'])
            layer = int(row['layer'])
            head = int(row['head'])
            clusters[cluster_id].append((layer, head))
        
        logger.info(f"Loaded {len(clusters)} clusters from {csv_path}")
        return dict(clusters)
    
    def _load_cluster_token_datasets(self, method_name: str) -> Dict[str, Set[str]]:
        """Load token datasets for each cluster from gemini sessions with validation"""
        csv_path = self.gemini_sessions_dir / f"{method_name}.csv"
        
        if not csv_path.exists():
            logger.warning(f"Token dataset file missing: {csv_path} - skipping method {method_name}")
            return {}
        
        cluster_tokens = {}
        total_validation_stats = {
            'total': 0, 'valid': 0, 'invalid': 0, 
            'clusters_processed': 0, 
            'clusters_with_valid_tokens': 0,
            'clusters_with_no_valid_tokens': 0
        }
        
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            cluster_id = str(row['cluster_id'])
            tokens_str = str(row['tokens'])
            
            # Parse with validation
            tokens, validation_stats = self._parse_token_list_with_validation(tokens_str)
            
            # Update total stats
            total_validation_stats['total'] += validation_stats['total']
            total_validation_stats['valid'] += validation_stats['valid']
            total_validation_stats['invalid'] += validation_stats['invalid']
            total_validation_stats['clusters_processed'] += 1
            
            if tokens:
                cluster_tokens[cluster_id] = tokens
                total_validation_stats['clusters_with_valid_tokens'] += 1
                
                # Log detailed stats for this cluster
                if validation_stats['total'] > 0:
                    valid_pct = (validation_stats['valid'] / validation_stats['total']) * 100
                    logger.info(f"Cluster {cluster_id}: {validation_stats['valid']}/{validation_stats['total']} "
                              f"valid tokens ({valid_pct:.1f}%)")
                    
                    if validation_stats['invalid'] > 0:
                        reasons = validation_stats['invalid_reasons']
                        reason_strs = []
                        for reason, count in reasons.items():
                            if count > 0:
                                reason_strs.append(f"{reason}: {count}")
                        if reason_strs:
                            logger.debug(f"  Invalid reasons - {', '.join(reason_strs)}")
            else:
                total_validation_stats['clusters_with_no_valid_tokens'] += 1
                logger.warning(f"Cluster {cluster_id}: No valid tokens found! "
                             f"({validation_stats['invalid']}/{validation_stats['total']} tokens were invalid)")
        
        # Log overall validation statistics
        if total_validation_stats['total'] > 0:
            overall_valid_pct = (total_validation_stats['valid'] / total_validation_stats['total']) * 100
            logger.info(f"Method {method_name} token validation summary:")
            logger.info(f"  Total tokens: {total_validation_stats['total']}")
            logger.info(f"  Valid tokens: {total_validation_stats['valid']} ({overall_valid_pct:.1f}%)")
            logger.info(f"  Invalid tokens: {total_validation_stats['invalid']} ({100-overall_valid_pct:.1f}%)")
            logger.info(f"  Clusters processed: {total_validation_stats['clusters_processed']}")
            logger.info(f"  Clusters with valid tokens: {total_validation_stats['clusters_with_valid_tokens']}")
            logger.info(f"  Clusters with no valid tokens: {total_validation_stats['clusters_with_no_valid_tokens']}")
        
        logger.info(f"Loaded validated token datasets for {len(cluster_tokens)} clusters from {csv_path}")
        return cluster_tokens
    
    def _validate_clustering_method(self, method_name: str) -> Dict[str, Any]:
        """Validate all clusters for a specific clustering method"""
        
        logger.info(f"Validating clustering method: {method_name}")
        
        method_dir = self.cluster_results_dir / method_name
        assert method_dir.exists(), f"Method directory does not exist: {method_dir}"
        
        # Load cluster definitions
        clusters = self._load_cluster_definitions(method_dir)
        assert clusters, f"No clusters found for method {method_name}"
        
        # Load token datasets with validation
        cluster_tokens = self._load_cluster_token_datasets(method_name)
        if not cluster_tokens:
            logger.warning(f"No valid token datasets found for method {method_name} - skipping")
            return {
                'method_name': method_name,
                'total_clusters': len(clusters),
                'clusters': {},
                'method_summary': {
                    'successful_validations': 0,
                    'status': 'skipped - no valid token datasets'
                }
            }
        
        # Validate each cluster
        method_results = {
            'method_name': method_name,
            'total_clusters': len(clusters),
            'clusters': {}
        }
        
        successful_validations = 0
        
        for cluster_id, cluster_heads in tqdm(clusters.items(), desc=f"Validating clusters for {method_name}"):
            cluster_id_str = f"cluster_patterns/{cluster_id}"
            
            if cluster_id_str not in cluster_tokens:
                logger.warning(f"No valid token dataset found for cluster {cluster_id_str} - skipping cluster")
                continue
            
            # Check minimum dataset size - skip clusters with fewer than 20 tokens
            cluster_token_set = cluster_tokens[cluster_id_str]
            if len(cluster_token_set) < 20:
                logger.info(f"Skipping cluster {cluster_id_str}: insufficient tokens ({len(cluster_token_set)}/20 minimum)")
                continue
            
            validation_result = self._validate_single_cluster(
                cluster_id_str, cluster_heads, cluster_token_set
            )
            method_results['clusters'][str(cluster_id)] = validation_result
            successful_validations += 1
        
        # Calculate method-level statistics
        if method_results['clusters']:
            differences = [result['metrics']['difference'] for result in method_results['clusters'].values()]
            within_avgs = [result['metrics']['within_cluster_avg'] for result in method_results['clusters'].values()]
            outside_avgs = [result['metrics']['outside_cluster_avg'] for result in method_results['clusters'].values()]
            ratios = [result['metrics']['ratio'] for result in method_results['clusters'].values() if np.isfinite(result['metrics']['ratio'])]
            percentage_improvements = [result['metrics']['percentage_improvement'] for result in method_results['clusters'].values() if np.isfinite(result['metrics']['percentage_improvement'])]
            absolute_improvements = [result['metrics']['absolute_improvement'] for result in method_results['clusters'].values()]
            
            method_results['method_summary'] = {
                'successful_validations': successful_validations,
                'avg_difference': np.mean(differences),
                'std_difference': np.std(differences),
                'avg_within_cluster_score': np.mean(within_avgs),
                'avg_outside_cluster_score': np.mean(outside_avgs),
                'avg_ratio': np.mean(ratios) if ratios else 1.0,
                'median_ratio': np.median(ratios) if ratios else 1.0,
                'avg_percentage_improvement': np.mean(percentage_improvements) if percentage_improvements else 0.0,
                'median_percentage_improvement': np.median(percentage_improvements) if percentage_improvements else 0.0,
                'avg_absolute_improvement': np.mean(absolute_improvements),
                'positive_differences': sum(1 for d in differences if d > 0),
                'negative_differences': sum(1 for d in differences if d < 0),
                'clusters_with_improvement': sum(1 for imp in percentage_improvements if imp > 0) if percentage_improvements else 0,
            }
        else:
            # If no clusters were validated, create minimal summary
            method_results['method_summary'] = {
                'successful_validations': successful_validations,
                'status': 'no clusters validated'
            }
        
        logger.info(f"Method {method_name} validation complete: {successful_validations}/{len(clusters)} clusters validated")
        
        return method_results
    
    def _save_results(self, method_name: str, results: Dict[str, Any]):
        """Save validation results for a method"""
        
        method_output_dir = self.validation_output_dir / method_name
        method_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save detailed results
        detailed_results_path = method_output_dir / "method_token_coverage_summary.json"
        with open(detailed_results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Save per-cluster results
        if 'clusters' in results:
            for cluster_id, cluster_result in results['clusters'].items():
                cluster_path = method_output_dir / f"cluster_{cluster_id}_token_coverage.json"
                with open(cluster_path, 'w', encoding='utf-8') as f:
                    json.dump(cluster_result, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {method_output_dir}")
    
    def run_validation_pipeline(self) -> Dict[str, Any]:
        """Run the complete validation pipeline for all clustering methods"""
        
        logger.info("Starting Matrix A cluster validation pipeline with token validation")
        
        # Find all clustering methods
        assert self.cluster_results_dir.exists(), f"Cluster results directory does not exist: {self.cluster_results_dir}"
        
        method_dirs = [d for d in self.cluster_results_dir.iterdir() if d.is_dir()]
        logger.info(f"Found {len(method_dirs)} clustering methods to validate")
        
        all_results = {}
        
        for method_dir in tqdm(method_dirs, desc="Processing clustering methods"):
            method_name = method_dir.name
            
            results = self._validate_clustering_method(method_name)
            all_results[method_name] = results
            self._save_results(method_name, results)
        
        # Save comparison across all methods
        comparison_path = self.validation_output_dir / "all_methods_comparison.json"
        comparison_data = {
            'total_methods': len(all_results),
            'methods': {}
        }
        
        for method_name, results in all_results.items():
            if 'method_summary' in results:
                comparison_data['methods'][method_name] = results['method_summary']
        
        with open(comparison_path, 'w', encoding='utf-8') as f:
            json.dump(comparison_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Matrix A validation pipeline complete with token validation. Results saved to {self.validation_output_dir}")
        logger.info(f"Successfully validated {len(all_results)} clustering methods")
        
        return all_results


def main():
    """Main function to run the Matrix A cluster validation pipeline"""
    
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run Matrix A cluster validation pipeline with token validation')
    parser.add_argument('--k', type=int, default=1000, help='Number of top salient tokens to use (default: 1000)')
    parser.add_argument('--model', type=str, default='gpt2', help='Model name (default: gpt2)')
    parser.add_argument('--base_dir', type=str, default='output', help='Base directory (default: output)')
    args = parser.parse_args()
    model_name = args.model
    base_dir = args.base_dir
    top_k = args.k
    run_pip_mat_a(model_name,base_dir,top_k)


def run_pip_mat_a(model_name,base_dir,top_k):
    # Configuration
    logger.info(f"Starting Matrix A validation with token validation: k={top_k}, model={model_name}")
    
    # Initialize tokenizer (REQUIRED)
    from transformers import AutoTokenizer
    
    if model_name == "gemma2":
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b-it", use_fast=True)
    elif model_name == "gpt2-xl":
        tokenizer = AutoTokenizer.from_pretrained("gpt2-xl", use_fast=True)
        tokenizer.pad_token = tokenizer.eos_token
    elif model_name == "gpt2":
        tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
        tokenizer.pad_token = tokenizer.eos_token
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    
    logger.info(f"Loaded tokenizer for {model_name}")
    
    # Create and run pipeline
    pipeline = ClusterValidationPipeline(base_dir=base_dir, model_name=model_name, tokenizer=tokenizer, top_k=top_k)
    results = pipeline.run_validation_pipeline()
    
    # Print summary
    print("\n" + "="*60)
    print("MATRIX A CLUSTER VALIDATION PIPELINE SUMMARY (WITH TOKEN VALIDATION)")
    print("="*60)
    
    if results:
        for method_name, method_results in results.items():
            if 'method_summary' in method_results:
                summary = method_results['method_summary']
                print(f"\nMethod: {method_name}")
                print(f"  Clusters validated: {summary['successful_validations']}")
                
                # Check if method was skipped
                if 'status' in summary and 'skipped' in summary['status']:
                    print(f"  Status: {summary['status']}")
                    continue
                
                print(f"  Avg difference (within - outside): {summary['avg_difference']:.4f}")
                print(f"  Avg within-cluster score: {summary['avg_within_cluster_score']:.4f}")
                print(f"  Avg outside-cluster score: {summary['avg_outside_cluster_score']:.4f}")
                print(f"  Avg ratio (within/outside): {summary['avg_ratio']:.2f}x")
                print(f"  Median ratio (within/outside): {summary['median_ratio']:.2f}x")
                print(f"  Avg percentage improvement: {summary['avg_percentage_improvement']:.1f}%")
                print(f"  Clusters with improvement: {summary['clusters_with_improvement']}/{summary['successful_validations']}")
    else:
        print("No results generated. Check logs for errors.")
    
    print(f"\nDetailed results saved to: {pipeline.validation_output_dir}")
    print("\nNOTE: This version includes token validation - only single tokens from Gemini datasets are used.")


if __name__ == "__main__":
    main()


"""
USAGE EXAMPLES AND DOCUMENTATION
================================

This Matrix A pipeline includes token validation to ensure only valid single tokens are used from Gemini datasets.

BASIC USAGE:
-----------

1. Run with default parameters (k=1000 salient tokens):
   python cluster_validation_pipeline_matrix_a.py

2. Specify number of salient tokens:
   python cluster_validation_pipeline_matrix_a.py --k 500

3. Run for specific model:
   python cluster_validation_pipeline_matrix_a.py --model gemma2 --k 1000

4. Custom base directory:
   python cluster_validation_pipeline_matrix_a.py --base_dir /path/to/output --k 1000

TOKEN VALIDATION FEATURES:
-------------------------

• Validates each salient token from Gemini datasets
• Ensures tokens encode to exactly one token ID
• Filters out multi-word strings, empty tokens, and invalid encodings
• Reports detailed validation statistics for each cluster and method
• Only uses valid tokens for accurate coverage scoring

OUTPUT:
-------

Results are saved to: output/{model}/validation/matrix_a/k{k}/
• method_name/method_token_coverage_summary.json - Overall method results
• method_name/cluster_{id}_token_coverage.json - Individual cluster results
• all_methods_comparison.json - Cross-method comparison

MONITORING:
----------

The pipeline provides real-time monitoring:
• Progress bars for each processing stage
• Token validation statistics for each cluster and method
• Detailed logging of validation effectiveness

For questions or issues, check the logs for detailed diagnostic information.
"""