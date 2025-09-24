import os
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
import ast
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AttentionDataLoader:
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        if not self.output_dir.exists():
            # Try relative path from attention_demo folder
            self.output_dir = Path("../output")
        self.models = ["gpt2", "gpt2-xl", "gemma2"]
        self.methods = ["matrix_a", "matrix_b"]
        self.clustering_methods = [
            "threshold__overlap_false__thr_0.25",
            "threshold__overlap_false__thr_0.35", 
            "threshold__overlap_false__thr_0.50",
            "threshold__overlap_true__thr_0.25",
            "threshold__overlap_true__thr_0.35",
            "threshold__overlap_true__thr_0.50"
        ]
        # Cache for gemini session data
        self._gemini_cache = {}
        
    def scan_available_data(self) -> Dict:
        """Scan the output directory to find all available data combinations."""
        available_data = {}
        
        for model in self.models:
            model_path = self.output_dir / model / "validation"
            if not model_path.exists():
                logger.warning(f"Model path not found: {model_path}")
                continue
                
            available_data[model] = {}
            
            for method in self.methods:
                method_path = model_path / method
                if not method_path.exists():
                    logger.warning(f"Method path not found: {method_path}")
                    continue
                    
                available_data[model][method] = {}
                
                # Find all k values
                k_dirs = [d for d in method_path.iterdir() if d.is_dir() and d.name.startswith('k')]
                
                for k_dir in k_dirs:
                    k_value = k_dir.name
                    available_data[model][method][k_value] = {}
                    
                    # Find clustering methods
                    for clustering_method in self.clustering_methods:
                        clustering_path = k_dir / clustering_method
                        if clustering_path.exists():
                            # Count cluster files for both matrix types
                            token_files = list(clustering_path.glob("cluster_*_token_coverage.json"))
                            pair_files = list(clustering_path.glob("cluster_*_pair_coverage.json"))
                            cluster_files = token_files + pair_files
                            if cluster_files:
                                available_data[model][method][k_value][clustering_method] = len(cluster_files)
        
        return available_data
    
    def load_cluster_data(self, model: str, method: str, k: str, clustering_method: str) -> Dict:
        """Load all cluster data for a specific model/method/k/clustering_method combination."""
        cluster_path = self.output_dir / model / "validation" / method / k / clustering_method
        
        if not cluster_path.exists():
            logger.warning(f"Path not found: {cluster_path}")
            return {}
        
        clusters = {}
        # Try both file patterns: matrix_a uses token_coverage, matrix_b uses pair_coverage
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
                        logger.info(f"Skipping {cluster_file.name}: empty head scores or early terminated")
                        continue
                        
                    cluster_id = cluster_data.get('cluster_id', cluster_file.stem)
                    clusters[cluster_id] = cluster_data
            except Exception as e:
                logger.error(f"Error loading {cluster_file}: {e}")
                
        return clusters
    
    def get_all_head_scores_above_threshold(self, model: str, method: str, k: str,
                                          threshold: float = 0.15) -> Dict:
        """Get all attention heads with scores above threshold for a given configuration.
        Applies name-level deduplication per head as per paper specification."""
        head_scores = {}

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

                        if head_key not in head_scores:
                            head_scores[head_key] = {
                                'layer': layer,
                                'head': head,
                                'clusters': []
                            }

                        head_scores[head_key]['clusters'].append({
                            'cluster_id': cluster_id,
                            'clustering_method': clustering_method,
                            'score': score,
                            'in_cluster': head_info.get('in_cluster', False),
                            'sample_tokens': cluster_data.get('sample_tokens', [])
                        })

        # Apply per-head name-level deduplication (keep highest scoring per canonical name)
        for head_key in head_scores:
            head_scores[head_key]['clusters'] = self.deduplicate_assignments_by_canonical_name(
                head_scores[head_key]['clusters'], model, method
            )

        return head_scores
    
    def get_model_head_dimensions(self, model: str) -> Tuple[int, int]:
        """Get the number of layers and heads per layer for a model."""
        # Try to infer from actual data
        for method in self.methods:
            for k in self.get_available_k_values(model, method):
                for clustering_method in self.clustering_methods:
                    clusters = self.load_cluster_data(model, method, k, clustering_method)
                    if clusters:
                        # Get first cluster and check head dimensions
                        first_cluster = next(iter(clusters.values()))
                        all_head_scores = first_cluster.get('all_head_scores', {})
                        if all_head_scores:
                            max_layer = max(head['layer'] for head in all_head_scores.values())
                            heads_per_layer = len([h for h in all_head_scores.values() if h['layer'] == 0])
                            return max_layer + 1, heads_per_layer
        
        # Fallback defaults based on known model architectures
        defaults = {
            'gpt2': (12, 12),
            'gpt2-xl': (48, 25), 
            'gemma2': (26, 16)
        }
        return defaults.get(model, (12, 12))
    
    def get_available_k_values(self, model: str, method: str) -> List[str]:
        """Get available k values for a model/method combination."""
        method_path = self.output_dir / model / "validation" / method
        if not method_path.exists():
            return []
        
        k_dirs = [d.name for d in method_path.iterdir() if d.is_dir() and d.name.startswith('k')]
        return sorted(k_dirs, key=lambda x: int(x[1:]))  # Sort by numeric value
    
    def get_head_scores_matrix(self, model: str, method: str, k: str, 
                             threshold: float = 0.15) -> Dict:
        """Get a matrix of head scores for visualization."""
        num_layers, num_heads = self.get_model_head_dimensions(model)
        
        # Initialize score matrix
        score_matrix = {}
        for layer in range(num_layers):
            for head in range(num_heads):
                head_key = f"L{layer}H{head}"
                score_matrix[head_key] = {
                    'layer': layer,
                    'head': head,
                    'max_score': 0.0,
                    'cluster_count': 0,
                    'clusters': []
                }
        
        # Fill in actual scores
        head_scores = self.get_all_head_scores_above_threshold(model, method, k, threshold)
        
        for head_key, head_data in head_scores.items():
            if head_key in score_matrix:
                scores = [cluster['score'] for cluster in head_data['clusters']]
                score_matrix[head_key]['max_score'] = max(scores) if scores else 0.0
                score_matrix[head_key]['cluster_count'] = len(head_data['clusters'])
                score_matrix[head_key]['clusters'] = head_data['clusters']
        
        return score_matrix
    
    def load_gemini_session_data(self, model: str, method: str, clustering_method: str) -> Dict:
        """Load gemini session data for enriching cluster information."""
        cache_key = f"{model}_{method}_{clustering_method}"
        
        if cache_key in self._gemini_cache:
            return self._gemini_cache[cache_key]
        
        gemini_data = {}
        gemini_path = self.output_dir / model / "gemini_sessions"
        
        if not gemini_path.exists():
            logger.warning(f"Gemini sessions path not found: {gemini_path}")
            return {}
        
        # Determine which gemini files to load based on method
        if method == "matrix_a":
            # Load salient data (concepts and datasets)
            files_to_load = [
                ("salient_concepts", ["cluster_id", "input_tokens", "concept", "confidence"]),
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
    
    def enrich_cluster_with_gemini_data(self, cluster_data: Dict, model: str, method: str, clustering_method: str) -> Dict:
        """Enrich cluster data with gemini session information."""
        gemini_data = self.load_gemini_session_data(model, method, clustering_method)
        
        cluster_id = cluster_data.get('cluster_id', '')
        if cluster_id in gemini_data:
            enriched_data = cluster_data.copy()
            enriched_data['gemini_info'] = gemini_data[cluster_id]
            return enriched_data
        
        return cluster_data
    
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