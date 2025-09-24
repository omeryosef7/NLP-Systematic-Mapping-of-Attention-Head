import os
import sys
import yaml
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any
from dataclasses import dataclass
from collections import Counter
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import logging
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoTokenizer
import transformer_lens
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load root_dir from config.yaml
config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../config.yaml'))
with open(config_path, 'r') as f:
    config_yaml = yaml.safe_load(f)
root_dir = os.path.abspath(config_yaml['root_dir'])
# Add MAPS_legacy to sys.path using root_dir
maps_legacy = os.path.join(root_dir, 'MAPS_legacy')
if maps_legacy not in sys.path:
    sys.path.insert(0, maps_legacy)

# Add MAPS_legacy to sys.path
maps_legacy = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "MAPS_legacy"))
if maps_legacy not in sys.path:
    sys.path.insert(0, maps_legacy)

from src.maps import MAPS


@dataclass
class ClusteringConfig:
    """Configuration for head clustering analysis"""
    model_name: str = "gemma2"
    similarity_threshold: float = 0.7
    min_cluster_size: int = 2
    max_clusters: int = 20
    output_dir: str = "mapping_results_by_two_metrics"
    matrices_dir: str = "mapping_results_by_two_metrics"
    head_data_dir: str = "output"
    apply_first_mlp: bool = True
    k_salient_tokens: int = 100
    use_gpu: bool = True
    force_regenerate_datasets: bool = False
    skip_model_loading: bool = False


class HeadClusteringAnalyzer:
    """Analyze attention head clusters based on similarity matrices"""
    
    def __init__(self, config: ClusteringConfig):
        self.config = config
        self.matrix_a = None  # Token intersection matrix
        self.matrix_b = None  # Mapping alignment matrix
        self.head_metadata = {}
        self.n_heads = 0
        self.n_layers = 0
        self.clusters_a = {}
        self.clusters_b = {}
        self.clusters_both = {}
        
        # Model-related attributes
        self.model = None
        self.tokenizer = None
        self.maps = None
        self.device = None
        self.head_datasets = {}  # Cache for on-demand generated datasets
        
        # Create output directory
        self.output_path = Path(config.output_dir) / config.model_name
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # Conditionally load model only when needed
        if not config.skip_model_loading:
            self._setup_environment()
            self._load_model()
        else:
            logger.info("Skipping model loading for clustering analysis")
            
        self._load_data()
    
    def _setup_environment(self):
        """Setup environment variables and device configuration"""
        load_dotenv()

        if self.config.use_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info("Using GPU for model operations")
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU for model operations")

        # Login to HuggingFace
        hf_token = os.getenv('HF_TOKEN')
        if hf_token:
            try:
                login(token=hf_token)
                logger.info("HuggingFace login successful")
            except Exception as e:
                logger.warning(f"HuggingFace login failed: {e}. Continuing without authentication.")

    def _load_model(self):
        """Load the transformer model and tokenizer"""
        logger.info(f"Loading model: {self.config.model_name}")
        model_name = config_yaml['huggingface_models'][self.config.model_name]
        cache_dir = r'/home/morg/dataset/models/'  # change to your cache dir
        try:
            # Force CPU usage and avoid device detection
            if self.device.type == "cpu":
                # Explicitly set device to CPU and avoid any CUDA initialization
                self.model = transformer_lens.HookedTransformer.from_pretrained(
                    model_name,
                    device="cpu",
                    torch_dtype=torch.float32,
                    cache_dir=cache_dir,
                )
            else:
                logger.info(f"loading model {model_name} on gpu")
                self.model = transformer_lens.HookedTransformer.from_pretrained(
                    model_name,
                    device=self.device,
                    torch_dtype=torch.bfloat16,
                    cache_dir=cache_dir,
                )

            # Freeze model parameters
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.maps = MAPS(self.model, self.tokenizer)

            logger.info("Model loaded successfully")

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def _load_data(self):
        """Load similarity matrices and head metadata"""
        logger.info("Loading similarity matrices and head metadata")
        
        # Load similarity matrices
        matrices_path = Path(self.config.matrices_dir) / self.config.model_name
        
        matrix_a_path = matrices_path / "head_token_intersection.npy"
        matrix_b_path = matrices_path / "head_mapping_alignment.npy"
        
        if not matrix_a_path.exists() or not matrix_b_path.exists():
            raise FileNotFoundError(f"Similarity matrices not found in {matrices_path}")
        
        self.matrix_a = np.load(matrix_a_path)
        self.matrix_b = np.load(matrix_b_path)
        
        self.n_heads = self.matrix_a.shape[0]
        logger.info(f"Loaded matrices: {self.matrix_a.shape}")
        
        # Infer model structure based on known models
        if self.n_heads == 208:
            # Gemma2: 26 layers × 8 heads = 208 total heads
            self.n_layers = 26
            self.heads_per_layer = 8
        elif self.n_heads == 300:
            # GPT2-XL: 48 layers × 25 heads = 1200 total heads (but might be truncated)
            self.n_layers = 12  # Adjust based on actual data
            self.heads_per_layer = 25
        elif self.n_heads == 1200:
            # GPT2-XL full: 48 layers × 25 heads = 1200 total heads
            self.n_layers = 48
            self.heads_per_layer = 25
        elif self.n_heads == 600:
            # GPT2-XL half: 24 layers × 25 heads = 600 total heads
            self.n_layers = 24
            self.heads_per_layer = 25
        else:
            # Generic fallback - try to infer structure
            # Common configurations: 8, 12, 16, 20, 25 heads per layer
            possible_heads_per_layer = [25, 20, 16, 12, 8]
            for heads_per_layer in possible_heads_per_layer:
                if self.n_heads % heads_per_layer == 0:
                    self.heads_per_layer = heads_per_layer
                    self.n_layers = self.n_heads // heads_per_layer
                    break
            else:
                # Final fallback
                self.heads_per_layer = 8
                self.n_layers = self.n_heads // self.heads_per_layer
        
        logger.info(f"Model structure: {self.n_layers} layers × {self.heads_per_layer} heads")
        
        # Load head metadata
        self._load_head_metadata()
    
    def _load_head_metadata(self):
        """Load individual head data (descriptions, mappings, datasets)"""
        head_data_path = Path(self.config.head_data_dir) / self.config.model_name
        
        descriptions_path = head_data_path / "descriptions"
        mappings_path = head_data_path / "head_mappings"
        datasets_path = head_data_path / "dataset"
        
        for layer in range(self.n_layers):
            for head in range(self.heads_per_layer):
                head_key = f"layer_{layer}_head_{head}"
                head_idx = layer * self.heads_per_layer + head
                
                self.head_metadata[head_idx] = {
                    'layer': layer,
                    'head': head,
                    'head_key': head_key,
                    'description': None,
                    'mappings': None,
                    'dataset': None
                }
                
                # Load description
                desc_file = descriptions_path / f"head_{layer}_{head}_patterns.json"
                if desc_file.exists():
                    try:
                        with open(desc_file, 'r') as f:
                            self.head_metadata[head_idx]['description'] = json.load(f)
                    except Exception as e:
                        logger.warning(f"Error loading description for {head_key}: {e}")
                
                # Load mappings
                mappings_file = mappings_path / f"head_{layer}_{head}_mappings.csv"
                if mappings_file.exists():
                    try:
                        self.head_metadata[head_idx]['mappings'] = pd.read_csv(mappings_file)
                    except Exception as e:
                        logger.warning(f"Error loading mappings for {head_key}: {e}")
                
                # Load dataset
                dataset_file = datasets_path / f"head_{layer}_{head}_dataset.json"
                if dataset_file.exists():
                    try:
                        with open(dataset_file, 'r') as f:
                            self.head_metadata[head_idx]['dataset'] = json.load(f)
                    except Exception as e:
                        logger.warning(f"Error loading dataset for {head_key}: {e}")
        
        logger.info(f"Loaded metadata for {len(self.head_metadata)} heads")
    
    def _generate_head_dataset(self, head_key: str) -> Dict[str, Any]:
        """Generate token mappings for a specific head (load from file if available)"""
        if head_key in self.head_datasets:
            return self.head_datasets[head_key]
        
        # Parse head_key to get layer and head numbers
        parts = head_key.split('_')
        if len(parts) != 4 or parts[0] != 'layer' or parts[2] != 'head':
            raise ValueError(f"Invalid head_key format: {head_key}. Expected format: 'layer_X_head_Y'")
        layer, head = int(parts[1]), int(parts[3])
        
        # Try to load from saved file first
        datasets_dir = Path(self.config.head_data_dir) / self.config.model_name / "dataset"
        dataset_file = datasets_dir / f"head_{layer}_{head}_dataset.json"
        
        if dataset_file.exists():
            try:
                with open(dataset_file, 'r', encoding='utf-8') as f:
                    dataset = json.load(f)
                    self.head_datasets[head_key] = dataset
                    return dataset
            except Exception as e:
                logger.warning(f"Error loading saved dataset for {head_key}: {e}, generating new one")
        
        # Generate new dataset if file doesn't exist
        if self.model is None or self.maps is None or self.tokenizer is None:
            raise RuntimeError(f"Cannot generate dataset for {head_key}: model not loaded. "
                             f"Either load the model or ensure dataset file exists at {dataset_file}")
        
        try:
            # Get top salient tokens (same as k_input_tokens=100 in pipeline)
            top_token_ids = self.maps.get_top_token_ids(
                layer, head, self.config.k_salient_tokens, self.config.apply_first_mlp
            )
            
            # Generate token mappings exactly like in the pipeline
            pairs = []
            for src_tok_id in top_token_ids:
                # Get top-3 mapped targets for each source token
                dst_ids = self.maps.get_token_mapping_ids(
                    layer, head, int(src_tok_id), k=3, apply_first_mlp=self.config.apply_first_mlp
                )
                
                # Convert token IDs to strings
                src_token = self.tokenizer.decode([src_tok_id]).strip()
                for dst_id in dst_ids:
                    dst_token = self.tokenizer.decode([dst_id]).strip()
                    pairs.append([src_token, dst_token])
            
            # Structure data as expected by cluster analysis
            dataset = {"token_mappings": pairs}
            
            # Save to file for future use
            datasets_dir.mkdir(parents=True, exist_ok=True)
            with open(dataset_file, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, ensure_ascii=False, indent=2)
            
            # Cache in memory
            self.head_datasets[head_key] = dataset
            return dataset
            
        except Exception as e:
            logger.warning(f"Error generating dataset for {head_key}: {e}")
            dataset = {"token_mappings": []}
            self.head_datasets[head_key] = dataset
            return dataset
    
    def generate_all_datasets(self):
        """Generate and save token mappings for all heads (like the pipeline does)"""
        if self.model is None or self.maps is None or self.tokenizer is None:
            raise RuntimeError("Cannot generate datasets: model not loaded. "
                             "Run with skip_model_loading=False to load the model.")
        
        logger.info("Generating datasets for all heads - this may take a while...")
        
        # Create datasets directory
        datasets_dir = Path(self.config.head_data_dir) / self.config.model_name / "dataset"
        datasets_dir.mkdir(parents=True, exist_ok=True)
        
        total_heads = self.n_layers * self.heads_per_layer
        
        with tqdm(total=total_heads, desc="Generating head datasets") as pbar:
            for layer in range(self.n_layers):
                for head in range(self.heads_per_layer):
                    head_key = f"layer_{layer}_head_{head}"
                    dataset_file = datasets_dir / f"head_{layer}_{head}_dataset.json"
                    
                    # Skip if file exists and not forcing regeneration
                    if dataset_file.exists() and not self.config.force_regenerate_datasets:
                        pbar.update(1)
                        continue
                    
                    try:
                        # Generate exactly the same token mappings as the pipeline
                        top_token_ids = self.maps.get_top_token_ids(
                            layer, head, self.config.k_salient_tokens, self.config.apply_first_mlp
                        )
                        
                        # Generate pairs: 100 source tokens × 3 targets each = 300 pairs
                        pairs = []
                        for src_tok_id in top_token_ids:
                            dst_ids = self.maps.get_token_mapping_ids(
                                layer, head, int(src_tok_id), k=3, apply_first_mlp=self.config.apply_first_mlp
                            )
                            
                            # Convert token IDs to strings
                            src_token = self.tokenizer.decode([src_tok_id]).strip()
                            for dst_id in dst_ids:
                                dst_token = self.tokenizer.decode([dst_id]).strip()
                                pairs.append([src_token, dst_token])
                        
                        # Save dataset in the expected format
                        dataset = {"token_mappings": pairs}
                        with open(dataset_file, 'w', encoding='utf-8') as f:
                            json.dump(dataset, f, ensure_ascii=False, indent=2)
                        
                        # Cache in memory too
                        self.head_datasets[head_key] = dataset
                        
                    except Exception as e:
                        logger.warning(f"Error generating dataset for {head_key}: {e}")
                        # Save empty dataset
                        dataset = {"token_mappings": []}
                        with open(dataset_file, 'w', encoding='utf-8') as f:
                            json.dump(dataset, f, ensure_ascii=False, indent=2)
                        self.head_datasets[head_key] = dataset
                    
                    pbar.update(1)
        
        logger.info(f"Generated and saved datasets for {total_heads} heads to {datasets_dir}")
    
    def _threshold_clustering(self, similarity_matrix: np.ndarray, threshold: float) -> Dict[int, Set[int]]:
        """Perform threshold-based clustering"""
        clusters = {}
        visited = set()
        cluster_id = 0
        
        for i in range(similarity_matrix.shape[0]):
            if i in visited:
                continue
                
            # Find all heads similar to head i
            similar_heads = set()
            for j in range(similarity_matrix.shape[1]):
                if i != j and similarity_matrix[i, j] >= threshold:
                    similar_heads.add(j)
            
            # If we found similar heads, create a cluster
            if len(similar_heads) >= self.config.min_cluster_size - 1:  # -1 because we add i
                similar_heads.add(i)
                clusters[cluster_id] = similar_heads
                visited.update(similar_heads)
                cluster_id += 1
        
        return clusters
    
    def _hierarchical_clustering(self, similarity_matrix: np.ndarray, n_clusters: int) -> Dict[int, Set[int]]:
        """Perform hierarchical clustering"""
        # Convert similarity to distance
        distance_matrix = 1 - similarity_matrix
        
        # Ensure diagonal is 0 and matrix is symmetric
        np.fill_diagonal(distance_matrix, 0)
        distance_matrix = (distance_matrix + distance_matrix.T) / 2
        
        # Perform hierarchical clustering
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric='precomputed',
            linkage='average'
        )
        
        cluster_labels = clustering.fit_predict(distance_matrix)
        
        # Convert to cluster dictionary
        clusters = {}
        for cluster_id in np.unique(cluster_labels):
            clusters[int(cluster_id)] = set(np.where(cluster_labels == cluster_id)[0])
        
        # Filter small clusters
        clusters = {k: v for k, v in clusters.items() if len(v) >= self.config.min_cluster_size}
        
        return clusters
    
    def cluster_matrix_a(self):
        """Cluster heads based on token intersection (Matrix A)"""
        logger.info("Clustering based on token intersection (Matrix A)")
        
        # Threshold-based clustering
        self.clusters_a['threshold'] = self._threshold_clustering(
            self.matrix_a, self.config.similarity_threshold
        )
        
        # Hierarchical clustering with different numbers of clusters
        for n_clusters in [5, 10, 15]:
            if n_clusters < self.n_heads:
                self.clusters_a[f'hierarchical_{n_clusters}'] = self._hierarchical_clustering(
                    self.matrix_a, n_clusters
                )
        
        logger.info(f"Matrix A clustering complete: {len(self.clusters_a)} methods")
    
    def cluster_matrix_b(self):
        """Cluster heads based on mapping alignment (Matrix B)"""
        logger.info("Clustering based on mapping alignment (Matrix B)")
        
        # Threshold-based clustering
        self.clusters_b['threshold'] = self._threshold_clustering(
            self.matrix_b, self.config.similarity_threshold
        )
        
        # Hierarchical clustering with different numbers of clusters
        for n_clusters in [5, 10, 15]:
            if n_clusters < self.n_heads:
                self.clusters_b[f'hierarchical_{n_clusters}'] = self._hierarchical_clustering(
                    self.matrix_b, n_clusters
                )
        
        logger.info(f"Matrix B clustering complete: {len(self.clusters_b)} methods")
    
    def find_both_clusters(self):
        """Find heads that are similar in both matrices"""
        logger.info("Finding heads similar in both matrices")
        
        # Combined similarity: geometric mean of both matrices
        combined_similarity = np.sqrt(self.matrix_a * self.matrix_b)
        
        # Threshold-based clustering on combined similarity
        self.clusters_both['threshold'] = self._threshold_clustering(
            combined_similarity, self.config.similarity_threshold
        )
        
        # Also find intersection of threshold clusters from A and B
        clusters_a_thresh = self.clusters_a.get('threshold', {})
        clusters_b_thresh = self.clusters_b.get('threshold', {})
        
        intersections = {}
        intersection_id = 0
        
        for a_id, a_heads in clusters_a_thresh.items():
            for b_id, b_heads in clusters_b_thresh.items():
                intersection = a_heads & b_heads
                if len(intersection) >= self.config.min_cluster_size:
                    intersections[intersection_id] = intersection
                    intersection_id += 1
        
        self.clusters_both['intersection'] = intersections
        
        logger.info(f"Both matrices clustering complete: {len(self.clusters_both)} methods")
    
    def analyze_clusters(self) -> Dict[str, Any]:
        """Generate comprehensive cluster analysis"""
        logger.info("Analyzing clusters")
        
        analysis = {
            'matrix_a_clusters': self._analyze_cluster_set(self.clusters_a, 'Matrix A (Token Intersection)'),
            'matrix_b_clusters': self._analyze_cluster_set(self.clusters_b, 'Matrix B (Mapping Alignment)'),
            'both_clusters': self._analyze_cluster_set(self.clusters_both, 'Both Matrices'),
            'summary': {}
        }
        
        # Generate summary statistics
        analysis['summary'] = {
            'total_heads': self.n_heads,
            'matrix_a_methods': len(self.clusters_a),
            'matrix_b_methods': len(self.clusters_b),
            'both_methods': len(self.clusters_both),
            'largest_cluster_a': max([len(cluster) for clusters in self.clusters_a.values() 
                                    for cluster in clusters.values()] + [0]),
            'largest_cluster_b': max([len(cluster) for clusters in self.clusters_b.values() 
                                    for cluster in clusters.values()] + [0]),
            'largest_cluster_both': max([len(cluster) for clusters in self.clusters_both.values() 
                                       for cluster in clusters.values()] + [0])
        }
        
        return analysis
    
    def _analyze_cluster_set(self, clusters: Dict, cluster_type: str) -> Dict[str, Any]:
        """Analyze a set of clusters"""
        analysis = {'type': cluster_type, 'methods': {}}
        
        for method_name, method_clusters in clusters.items():
            method_analysis = {
                'n_clusters': len(method_clusters),
                'cluster_sizes': [len(cluster) for cluster in method_clusters.values()],
                'total_clustered_heads': sum(len(cluster) for cluster in method_clusters.values()),
                'clusters': {}
            }
            
            # Analyze each cluster
            for cluster_id, cluster_heads in method_clusters.items():
                cluster_analysis = self._analyze_single_cluster(cluster_heads, cluster_type)
                method_analysis['clusters'][cluster_id] = cluster_analysis
            
            analysis['methods'][method_name] = method_analysis
        
        return analysis
    
    def _analyze_single_cluster(self, cluster_heads: Set[int], cluster_type: str) -> Dict[str, Any]:
        """Analyze a single cluster"""
        cluster_analysis = {
            'size': len(cluster_heads),
            'heads': [],
            'layers': set(),
            'patterns': {},
            'avg_similarity_a': 0.0,
            'avg_similarity_b': 0.0
        }
        
        # Collect head information
        for head_idx in cluster_heads:
            if head_idx in self.head_metadata:
                metadata = self.head_metadata[head_idx]
                cluster_analysis['heads'].append({
                    'layer': metadata['layer'],
                    'head': metadata['head'],
                    'head_key': metadata['head_key']
                })
                cluster_analysis['layers'].add(metadata['layer'])
                
                # Extract patterns from description
                if metadata['description']:
                    desc = metadata['description']
                    if isinstance(desc, dict):
                        for key in desc.keys():
                            if key not in ['status', 'raw_response']:
                                cluster_analysis['patterns'][key] = cluster_analysis['patterns'].get(key, 0) + 1
        
        cluster_analysis['layers'] = sorted(list(cluster_analysis['layers']))
        
        # Calculate average similarities within cluster
        if len(cluster_heads) > 1:
            similarities_a = []
            similarities_b = []
            for i in cluster_heads:
                for j in cluster_heads:
                    if i != j:
                        similarities_a.append(self.matrix_a[i, j])
                        similarities_b.append(self.matrix_b[i, j])
            
            cluster_analysis['avg_similarity_a'] = np.mean(similarities_a) if similarities_a else 0.0
            cluster_analysis['avg_similarity_b'] = np.mean(similarities_b) if similarities_b else 0.0
        
        return cluster_analysis
    
    def _convert_numpy_types(self, obj):
        """Convert numpy types to Python native types for JSON serialization"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, set):
            return list(obj)
        elif isinstance(obj, dict):
            return {str(k): self._convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        return obj
    
    def _add_dataset_analysis(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Add dataset pattern analysis to clustering results"""
        logger.info("Analyzing dataset patterns for clusters")
        
        cluster_types = ['matrix_a_clusters', 'matrix_b_clusters', 'both_clusters']
        
        for cluster_type in cluster_types:
            if cluster_type not in analysis:
                continue
                
            # Analyze threshold clusters for this type
            threshold_key = 'threshold'
            if threshold_key in analysis[cluster_type]['methods']:
                clusters_info = analysis[cluster_type]['methods'][threshold_key]['clusters']
                dataset_analysis = self._analyze_cluster_datasets(clusters_info, cluster_type)
                
                # Add dataset analysis to the results
                analysis[cluster_type]['methods'][threshold_key]['dataset_patterns'] = dataset_analysis
        
        return analysis
    
    def _analyze_cluster_datasets(self, clusters_info: Dict, cluster_type: str) -> Dict[str, Any]:
        """Analyze common dataset patterns within clusters"""
        cluster_dataset_analysis = {}
        cross_cluster_patterns = {'sources': {}, 'targets': {}}
        
        for cluster_id_str, cluster_info in clusters_info.items():
            cluster_heads = [head['head_key'] for head in cluster_info['heads']]
            
            if len(cluster_heads) < 2:  # Skip single-head clusters
                continue
            
            # Collect all source and target tokens from cluster members
            all_source_tokens = []
            all_target_tokens = []
            all_pairs = []
            
            for head_key in cluster_heads:
                # Generate dataset on-demand for clustered heads only
                dataset = self._generate_head_dataset(head_key)
                
                # Extract source and target tokens from the nested structure
                for pattern_name, pairs_list in dataset.items():
                    if isinstance(pairs_list, list):
                        for pair in pairs_list:
                            if isinstance(pair, list) and len(pair) >= 2:
                                source_tok, target_tok = pair[0], pair[1]
                                if source_tok and target_tok:
                                    all_source_tokens.append(source_tok)
                                    all_target_tokens.append(target_tok)
                                    all_pairs.append((source_tok, target_tok))
            
            if not all_source_tokens:
                continue
            
            # Find common patterns
            source_counter = Counter(all_source_tokens)
            target_counter = Counter(all_target_tokens)
            pairs_counter = Counter(all_pairs)
            
            # Common tokens (appear in multiple heads)
            common_sources = {token: count for token, count in source_counter.items() if count > 1}
            common_targets = {token: count for token, count in target_counter.items() if count > 1}
            common_pairs = {f"{pair[0]} -> {pair[1]}": count for pair, count in pairs_counter.items() if count > 1}
            
            # Store analysis for this cluster
            cluster_dataset_analysis[cluster_id_str] = {
                'heads': cluster_heads,
                'head_count': len(cluster_heads),
                'total_source_tokens': len(source_counter),
                'total_target_tokens': len(target_counter),
                'total_pairs': len(pairs_counter),
                'common_sources': dict(sorted(common_sources.items(), key=lambda x: x[1], reverse=True)[:20]),
                'common_targets': dict(sorted(common_targets.items(), key=lambda x: x[1], reverse=True)[:20]),
                'common_pairs': dict(sorted(common_pairs.items(), key=lambda x: x[1], reverse=True)[:10]),
                'common_source_count': len(common_sources),
                'common_target_count': len(common_targets),
                'common_pair_count': len(common_pairs)
            }
            
            # Track tokens for cross-cluster analysis
            for token in common_sources.keys():
                if token not in cross_cluster_patterns['sources']:
                    cross_cluster_patterns['sources'][token] = []
                cross_cluster_patterns['sources'][token].append(cluster_id_str)
            
            for token in common_targets.keys():
                if token not in cross_cluster_patterns['targets']:
                    cross_cluster_patterns['targets'][token] = []
                cross_cluster_patterns['targets'][token].append(cluster_id_str)
        
        # Find cross-cluster patterns (tokens appearing in multiple clusters)
        cross_cluster_sources = {token: clusters for token, clusters in cross_cluster_patterns['sources'].items() if len(clusters) > 1}
        cross_cluster_targets = {token: clusters for token, clusters in cross_cluster_patterns['targets'].items() if len(clusters) > 1}
        
        return {
            'cluster_patterns': cluster_dataset_analysis,
            'cross_cluster_patterns': {
                'sources': dict(list(cross_cluster_sources.items())[:50]),  # Limit for JSON size
                'targets': dict(list(cross_cluster_targets.items())[:50])
            },
            'summary': {
                'clusters_with_patterns': len(cluster_dataset_analysis),
                'cross_cluster_source_tokens': len(cross_cluster_sources),
                'cross_cluster_target_tokens': len(cross_cluster_targets)
            }
        }
    
    def _save_dataset_reports(self, analysis: Dict[str, Any]):
        """Save detailed dataset analysis reports"""
        logger.info("Saving detailed dataset analysis reports")
        
        cluster_types = ['matrix_a_clusters', 'matrix_b_clusters', 'both_clusters']
        
        for cluster_type in cluster_types:
            if cluster_type not in analysis:
                continue
                
            if 'threshold' in analysis[cluster_type]['methods'] and 'dataset_patterns' in analysis[cluster_type]['methods']['threshold']:
                dataset_patterns = analysis[cluster_type]['methods']['threshold']['dataset_patterns']
                
                # Save detailed report
                report_file = self.output_path / f"{cluster_type}_dataset_patterns.json"
                with open(report_file, 'w') as f:
                    json.dump(self._convert_numpy_types(dataset_patterns), f, indent=2)
                
                # Create summary report
                self._create_dataset_summary_report(dataset_patterns, cluster_type)
    
    def _create_dataset_summary_report(self, dataset_patterns: Dict, cluster_type: str):
        """Create a human-readable summary of dataset patterns"""
        summary_file = self.output_path / f"{cluster_type}_dataset_summary.txt"
        
        with open(summary_file, 'w') as f:
            f.write(f"Dataset Pattern Analysis Summary: {cluster_type.replace('_', ' ').title()}\n")
            f.write("=" * 60 + "\n\n")
            
            if 'summary' in dataset_patterns:
                summary = dataset_patterns['summary']
                f.write(f"Overall Statistics:\n")
                f.write(f"- Clusters with patterns: {summary['clusters_with_patterns']}\n")
                f.write(f"- Cross-cluster source tokens: {summary['cross_cluster_source_tokens']}\n")
                f.write(f"- Cross-cluster target tokens: {summary['cross_cluster_target_tokens']}\n\n")
            
            if 'cluster_patterns' in dataset_patterns:
                f.write("Cluster Details:\n")
                f.write("-" * 40 + "\n")
                
                for cluster_id, cluster_info in dataset_patterns['cluster_patterns'].items():
                    f.write(f"\nCluster {cluster_id} ({cluster_info['head_count']} heads):\n")
                    f.write(f"  Heads: {', '.join(cluster_info['heads'])}\n")
                    f.write(f"  Total source tokens: {cluster_info['total_source_tokens']}\n")
                    f.write(f"  Total target tokens: {cluster_info['total_target_tokens']}\n")
                    f.write(f"  Common sources: {cluster_info['common_source_count']}\n")
                    f.write(f"  Common targets: {cluster_info['common_target_count']}\n")
                    f.write(f"  Common pairs: {cluster_info['common_pair_count']}\n")
                    
                    if cluster_info['common_sources']:
                        top_sources = list(cluster_info['common_sources'].items())[:5]
                        f.write(f"  Top common sources: {top_sources}\n")
                    
                    if cluster_info['common_targets']:
                        top_targets = list(cluster_info['common_targets'].items())[:5]
                        f.write(f"  Top common targets: {top_targets}\n")
                    
                    if cluster_info['common_pairs']:
                        top_pairs = list(cluster_info['common_pairs'].items())[:3]
                        f.write(f"  Top common pairs: {top_pairs}\n")
            
            if 'cross_cluster_patterns' in dataset_patterns:
                f.write(f"\n\nCross-Cluster Patterns:\n")
                f.write("-" * 40 + "\n")
                
                cross_patterns = dataset_patterns['cross_cluster_patterns']
                if cross_patterns['sources']:
                    f.write(f"\nSource tokens in multiple clusters:\n")
                    for token, clusters in cross_patterns['sources'].items():
                        f.write(f"  '{token}' appears in clusters: {clusters}\n")
                
                if cross_patterns['targets']:
                    f.write(f"\nTarget tokens in multiple clusters:\n")
                    for token, clusters in cross_patterns['targets'].items():
                        f.write(f"  '{token}' appears in clusters: {clusters}\n")
    
    def save_results(self, analysis: Dict[str, Any]):
        """Save clustering results"""
        logger.info("Saving clustering results")
        
        # Convert numpy types for JSON serialization
        analysis_json_ready = self._convert_numpy_types(analysis)
        
        # Save complete analysis as JSON
        analysis_file = self.output_path / "clustering_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(analysis_json_ready, f, indent=2)
        
        # Save cluster memberships as CSV
        self._save_cluster_memberships()
        
        # Generate visualizations
        self._create_visualizations()
        
        # Save detailed dataset analysis reports
        self._save_dataset_reports(analysis)
        
        logger.info(f"Results saved to {self.output_path}")
    
    def _save_cluster_memberships(self):
        """Save cluster memberships as CSV files"""
        for matrix_name, clusters_dict in [
            ('matrix_a', self.clusters_a),
            ('matrix_b', self.clusters_b),
            ('both', self.clusters_both)
        ]:
            for method_name, clusters in clusters_dict.items():
                rows = []
                for cluster_id, cluster_heads in clusters.items():
                    for head_idx in cluster_heads:
                        metadata = self.head_metadata.get(head_idx, {})
                        rows.append({
                            'head_idx': head_idx,
                            'layer': metadata.get('layer', -1),
                            'head': metadata.get('head', -1),
                            'head_key': metadata.get('head_key', f'unknown_{head_idx}'),
                            'cluster_id': cluster_id,
                            'matrix_type': matrix_name,
                            'method': method_name
                        })
                
                if rows:
                    df = pd.DataFrame(rows)
                    csv_file = self.output_path / f"{matrix_name}_{method_name}_clusters.csv"
                    df.to_csv(csv_file, index=False)
    
    def _create_visualizations(self):
        """Create cluster visualizations"""
        # Enhanced similarity matrices with cluster boundaries
        self._plot_similarity_with_clusters(
            self.matrix_a, self.clusters_a.get('threshold', {}), 
            'Matrix A: Token Intersection with Clusters', 'matrix_a_clustered.png'
        )
        
        self._plot_similarity_with_clusters(
            self.matrix_b, self.clusters_b.get('threshold', {}), 
            'Matrix B: Mapping Alignment with Clusters', 'matrix_b_clustered.png'
        )
        
        # Combined visualization
        combined_similarity = np.sqrt(self.matrix_a * self.matrix_b)
        self._plot_similarity_with_clusters(
            combined_similarity, self.clusters_both.get('threshold', {}),
            'Combined Similarity (Both Matrices) with Clusters', 'combined_clustered.png'
        )
        
        # Cluster size distributions
        self._plot_cluster_distributions()
    
    def _plot_similarity_with_clusters(self, matrix: np.ndarray, clusters: Dict[int, Set[int]], 
                                     title: str, filename: str):
        """Plot similarity matrix with cluster boundaries"""
        plt.figure(figsize=(12, 10))
        
        # Plot similarity matrix
        im = plt.imshow(matrix, cmap='viridis', aspect='auto')
        plt.colorbar(im)
        
        # Add cluster boundaries
        colors = plt.cm.Set3(np.linspace(0, 1, len(clusters)))
        for i, (cluster_id, cluster_heads) in enumerate(clusters.items()):
            heads_list = sorted(list(cluster_heads))
            if len(heads_list) > 1:
                # Draw rectangles around cluster blocks
                min_head, max_head = min(heads_list), max(heads_list)
                for head in heads_list:
                    plt.axvline(head + 0.5, color=colors[i], alpha=0.7, linewidth=1)
                    plt.axhline(head + 0.5, color=colors[i], alpha=0.7, linewidth=1)
        
        plt.title(title)
        plt.xlabel('Head Index')
        plt.ylabel('Head Index')
        plt.tight_layout()
        plt.savefig(self.output_path / filename, dpi=200)
        plt.close()
    
    def _plot_cluster_distributions(self):
        """Plot cluster size distributions"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        cluster_sets = [
            (self.clusters_a, 'Matrix A (Token Intersection)', 0),
            (self.clusters_b, 'Matrix B (Mapping Alignment)', 1),
            (self.clusters_both, 'Both Matrices', 2)
        ]
        
        for clusters_dict, title, ax_idx in cluster_sets:
            ax = axes[ax_idx]
            
            # Collect cluster sizes from all methods
            all_sizes = []
            methods = []
            for method_name, clusters in clusters_dict.items():
                sizes = [len(cluster) for cluster in clusters.values()]
                all_sizes.extend(sizes)
                methods.extend([method_name] * len(sizes))
            
            if all_sizes:
                # Create histogram
                ax.hist(all_sizes, bins=range(2, max(all_sizes) + 2), alpha=0.7, edgecolor='black')
                ax.set_xlabel('Cluster Size')
                ax.set_ylabel('Frequency')
                ax.set_title(f'{title}\nCluster Size Distribution')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, 'No clusters found', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{title}\nNo Clusters')
        
        plt.tight_layout()
        plt.savefig(self.output_path / 'cluster_size_distributions.png', dpi=200)
        plt.close()
    
    def run_complete_analysis(self) -> Dict[str, Any]:
        """Run complete clustering analysis"""
        logger.info("Running complete clustering analysis")
        
        # Perform clustering
        self.cluster_matrix_a()
        self.cluster_matrix_b()
        self.find_both_clusters()
        
        # Analyze results
        analysis = self.analyze_clusters()
        
        # Add dataset pattern analysis
        analysis = self._add_dataset_analysis(analysis)
        
        # Save results
        self.save_results(analysis)
        
        return analysis


def main():
    """Main function to run head clustering analysis"""
    import sys
    
    # Parse command line arguments
    model_name = sys.argv[1] if len(sys.argv) > 1 else "gemma2"
    generate_datasets = "--generate-datasets" in sys.argv
    force_regenerate = "--force-regenerate" in sys.argv
    
    config = ClusteringConfig(
        model_name=model_name,
        similarity_threshold=0.7,
        min_cluster_size=2,
        output_dir="mapping_results_by_two_metrics",
        force_regenerate_datasets=force_regenerate,
        skip_model_loading=not generate_datasets  # Only load model when generating datasets
    )
    
    analyzer = HeadClusteringAnalyzer(config)
    
    if generate_datasets:
        # Generate and save all datasets
        analyzer.generate_all_datasets()
        print(f"✅ Generated datasets for all heads in model {model_name}")
        print(f"📁 Saved to: {config.head_data_dir}/{model_name}/dataset/")
        print("💡 Next time you can run clustering without --generate-datasets flag")
        return
    
    # Run clustering analysis
    analysis = analyzer.run_complete_analysis()
    
    # Print summary
    print("\n=== Head Clustering Analysis Summary ===")
    print(f"Total heads analyzed: {analysis['summary']['total_heads']}")
    print(f"Largest cluster (Matrix A): {analysis['summary']['largest_cluster_a']} heads")
    print(f"Largest cluster (Matrix B): {analysis['summary']['largest_cluster_b']} heads")
    print(f"Largest cluster (Both): {analysis['summary']['largest_cluster_both']} heads")
    print(f"\nResults saved to: mapping_results_by_two_metrics/{model_name}/")


if __name__ == "__main__":
    main()