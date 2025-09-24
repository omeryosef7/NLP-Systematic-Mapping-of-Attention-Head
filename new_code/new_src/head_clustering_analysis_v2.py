import os
import sys
import yaml
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any
from dataclasses import dataclass
from collections import Counter, OrderedDict
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import logging
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoTokenizer
import transformer_lens
from tqdm import tqdm
from pipeline_utils import get_rank_dicts_for_sources, _head_cache_path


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
    n_salient_tokens: int = 200 # Number of top salient tokens to consider for dataset generation should be the same as the parameter used for the creation of similarity matrix
    k_mapping_tokens: int = 10  # Number of top mapping tokens to consider for dataset generation should be the same as the parameter used for the creation of similarity matrix
    use_gpu: bool = True
    force_regenerate_datasets: bool = False
    skip_model_loading: bool = False
    # Matrix selection options
    use_matrix_a: bool = True   # Use token intersection matrix
    use_matrix_b: bool = True   # Use mapping alignment matrix
    use_combined: bool = True   # Use combined similarity
    # Clustering method options
    threshold_only: bool = False  # Use only threshold clustering (skip hierarchical)
    symmetric_matrix: bool = False  # Make similarity matrix symmetric before clustering
    skip_dataset_analysis: bool = False  # Skip analyzing datasets for clusters
    allow_overlap: bool = False
    merge_overlaps: bool = False
    overlap_jaccard: float = 0.8

def _rank_dicts_from_local_map100(head_data: Dict[str, Dict[str, np.ndarray]],
                                  hk: str, src_ids: List[int], k: int = 100):
    """Build {src_id: {tgt_id: rank}} from per-head NPZ map100 for the given head key."""
    if hk not in head_data:
        return None
    arr100 = head_data[hk]['map100']
    if arr100 is None:
        return None
    toks = head_data[hk]['tokens']
    idx = {int(t): i for i, t in enumerate(toks.tolist())}
    out = {}
    for s in src_ids:
        i = idx.get(int(s))
        if i is None:
            continue
        row = arr100[i, :k].tolist()
        out[int(s)] = {int(tok): r for r, tok in enumerate(row)}
    return out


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
        # Save under: output/<model_name>/cluster_results/
        hier_type = "threshold" if config.threshold_only else "threshold+hier"
        param_dir = f"{hier_type}__overlap_{str(config.allow_overlap).lower()}__thr_{config.similarity_threshold:.2f}"
        self.output_path = Path(config.matrices_dir) / config.model_name / config.output_dir / param_dir
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # Conditionally load model only when needed
        if not config.skip_model_loading:
            print("LOADING MODEL")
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

    def _ensure_tokenizer_only(self) -> bool:
        """Load just the tokenizer so we can decode token IDs to strings."""
        if self.tokenizer is not None:
            return True
        try:
            model_id = config_yaml['huggingface_models'][self.config.model_name]
            # Prefer your local HF cache dir if you have one; otherwise omit cache_dir
            cache_dir = os.getenv('HF_HOME', None)  # or your path like '/home/morg/dataset/models/'
            if cache_dir:
                self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            logger.info("Tokenizer loaded for token decoding (model not loaded).")
            return True
        except Exception as e:
            logger.warning(f"Could not load tokenizer; will keep token IDs in patterns: {e}")
            return False

    def _tok(self, tid: int) -> str:
        """Decode a single token id to a human-friendly string."""
        if self.tokenizer is None:
            return str(int(tid))
        try:
            # decode keeps sentencepiece merges readable (e.g., strips ▁)
            return self.tokenizer.decode([int(tid)]).strip()
        except Exception:
            # Fallback if decode fails
            t = self.tokenizer.convert_ids_to_tokens(int(tid))
            # for sentencepiece, replace leading ▁ with space then strip
            if isinstance(t, str):
                return t.replace("▁", " ").strip()
            return str(int(tid))

    def _tok_safe(self, tid: int) -> str:
        """Readable token label that never collapses to ''.
        Replaces whitespace and control-only tokens with visible glyphs."""
        # surface form
        s = ""
        try:
            s = self.tokenizer.decode([int(tid)])
        except Exception:
            pass

        # piece form (keeps Ġ / ▁ etc.)
        try:
            piece = self.tokenizer.convert_ids_to_tokens(int(tid))
        except Exception:
            piece = str(int(tid))

        # normalize
        s = (s or "").replace("\n", "⏎").replace("\t", "⇥")
        s = s.strip()

        # if blank after strip, fall back to piece with visible space marker
        if not s:
            s = (piece or "").replace("▁", "␣").replace("Ġ", "␣").strip()
        if not s:
            s = "<BLANK>"
        return s

    def _load_data(self):
        """Load similarity matrices and head metadata"""
        logger.info("Loading similarity matrices and head metadata")
        
        # Load similarity matrices
        matrices_path = Path(self.config.matrices_dir) / self.config.model_name / "similarity_results"
        matrix_a_path = matrices_path / "token_intersection.npy"
        matrix_b_path = matrices_path / "mapping_alignment.npy"

        # Load matrices based on configuration
        if self.config.use_matrix_a:
            if not matrix_a_path.exists():
                raise FileNotFoundError(f"Matrix A not found at {matrix_a_path}")
            self.matrix_a = np.load(matrix_a_path)
            self.n_heads = self.matrix_a.shape[0]
            logger.info(f"Loaded matrix A: {self.matrix_a.shape}")
        
        if self.config.use_matrix_b:
            if not matrix_b_path.exists():
                raise FileNotFoundError(f"Matrix B not found at {matrix_b_path}")
            self.matrix_b = np.load(matrix_b_path)
            if not hasattr(self, 'n_heads') or not self.n_heads:
                self.n_heads = self.matrix_b.shape[0]
            elif self.config.use_matrix_a and self.matrix_a is not None and self.matrix_b.shape[0] != self.n_heads:
                raise ValueError(f"Matrix A and B have different dimensions: {self.n_heads} vs {self.matrix_b.shape[0]}")
            logger.info(f"Loaded matrix B: {self.matrix_b.shape}")
            
        # Ensure at least one matrix is loaded
        if not self.config.use_matrix_a and not self.config.use_matrix_b:
            raise ValueError("At least one matrix type (use_matrix_a or use_matrix_b) must be enabled")
        

        # Infer model structure based on known models
        if self.n_heads == 144:
            # GPT2: 12 layers × 12 heads = 144 total heads
            self.n_layers = 12
            self.heads_per_layer = 12
        elif self.n_heads == 208:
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

    def _plot_cluster_membership_grid(self, clusters: Dict[int, Set[int]], title: str, outname: str):
        """
        Layer x-axis, Head y-axis. Each cell = one head.
        No overlap visualization: if a head belongs to multiple clusters, we pick the smallest cluster id.
        Unclustered heads are white.
        Saves a PDF (outname).
        """
        if not clusters:
            logger.warning(f"No clusters to plot for {title}")
            return

        # choose one cluster per head (smallest id) → no overlap coloring
        Htot = self.n_layers * self.heads_per_layer
        chosen: Dict[int, int] = {}  # head_idx -> cluster_id
        for cid in sorted(clusters.keys()):  # sort so smaller ids win
            for h in clusters[cid]:
                if h not in chosen:
                    chosen[h] = cid
                else:
                    # already assigned to a smaller cid; keep existing
                    pass

        # grid[head, layer] with cluster index; -1 for none
        grid = np.full((self.heads_per_layer, self.n_layers), fill_value=-1, dtype=int)
        present_cids = sorted(set(chosen.values()))
        cid_to_idx = {cid: i for i, cid in enumerate(present_cids)}  # 0..K-1 for palette

        for h, cid in chosen.items():
            layer = h // self.heads_per_layer
            head = h % self.heads_per_layer
            grid[head, layer] = cid_to_idx[cid]

        # Build colors: 0..K-1 for clusters, extra slot for "unclustered" (-1 → index K)
        K = len(present_cids)
        palette = [plt.cm.tab20(i % 20) for i in range(K)]
        cmap = ListedColormap(palette + [(1, 1, 1, 1)])  # last color = white

        # Map -1 → K; others 0..K-1
        plot_grid = grid.copy()
        plot_grid[plot_grid < 0] = K

        fig, ax = plt.subplots(figsize=(max(8, self.n_layers * 0.35), max(6, self.heads_per_layer * 0.35)))
        im = ax.imshow(plot_grid, aspect='auto', cmap=cmap, vmin=0, vmax=K)

        # ticks: layers on x, heads on y
        ax.set_xticks(np.arange(self.n_layers))
        ax.set_yticks(np.arange(self.heads_per_layer))
        ax.set_xlabel("Layer")
        ax.set_ylabel("Head")
        ax.set_title(title)

        # thin gridlines between layers for readability
        for g in range(1, self.n_layers):
            ax.axvline(g - 0.5, linewidth=0.4, color='k', alpha=0.2)
        for g in range(1, self.heads_per_layer):
            ax.axhline(g - 0.5, linewidth=0.4, color='k', alpha=0.15)

        # legend: one patch per cluster id + Unclustered
        patches = [mpatches.Patch(color=palette[i], label=f"Cluster {present_cids[i]}") for i in range(K)]
        patches.append(mpatches.Patch(color=(1, 1, 1, 1), label="Unclustered"))
        # keep legend from exploding; adjust if many clusters
        ax.legend(handles=patches[:40], bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0., title="Clusters")

        fig.tight_layout()
        out_path = self.output_path / outname
        plt.savefig(out_path, format="pdf", bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved cluster grid to {out_path}")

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
                            layer, head, self.config.n_salient_tokens, self.config.apply_first_mlp
                        )

                        pairs = []
                        for src_tok_id in top_token_ids:
                            dst_ids = self.maps.get_token_mapping_ids(
                                layer, head, int(src_tok_id), k=self.config.k_mapping_tokens, apply_first_mlp=self.config.apply_first_mlp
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

    def _threshold_clustering(
            self,
            similarity_matrix: np.ndarray,
            threshold: float,
            allow_overlap: bool = False,
            merge_overlaps: bool = False,
            overlap_jaccard: float = 0.8,
    ) -> Dict[int, Set[int]]:
        """
        Threshold-based clustering.

        - If allow_overlap == False (default): returns disjoint clusters as
          connected components of the graph where edges are (i,j) with sim>=threshold.
          Deterministic and order-independent.

        - If allow_overlap == True: for each head i, form its neighborhood
          {i} ∪ {j != i | sim[i,j] >= threshold}. No 'visited' set → clusters can overlap.
          Optionally merge clusters with high Jaccard overlap.

        Respects self.config.symmetric_matrix (averages S with S^T if enabled)
        and self.config.min_cluster_size for size filtering.
        """
        S = similarity_matrix.copy()

        # Optional symmetrization
        if self.config.symmetric_matrix:
            S = (S + S.T) / 2.0

        n = S.shape[0]
        min_sz = max(1, int(self.config.min_cluster_size))

        # ---------- DISJOINT: connected components ----------
        if not allow_overlap:
            # Build adjacency for sim >= threshold (exclude self-loops)
            adj = [[] for _ in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    if S[i, j] >= threshold:
                        adj[i].append(j)
                        adj[j].append(i)

            # BFS/DFS to get components
            visited = [False] * n
            clusters: Dict[int, Set[int]] = {}
            for i in range(n):
                if visited[i]:
                    continue
                # explore component
                stack = [i]
                comp = set()
                while stack:
                    u = stack.pop()
                    if visited[u]:
                        continue
                    visited[u] = True
                    comp.add(u)
                    for v in adj[u]:
                        if not visited[v]:
                            stack.append(v)
                if len(comp) >= min_sz:
                    # use the smallest index in the component as cluster key
                    clusters[min(comp)] = comp
            return clusters

        # ---------- OVERLAPPING: per-pivot neighborhoods ----------
        # Order pivots by descending (row+col) total similarity for stability
        row_scores = np.sum(S, axis=1)
        col_scores = np.sum(S, axis=0)
        combined = (row_scores + col_scores) / 2.0
        order = np.argsort(-combined)  # high to low

        raw_clusters: List[Set[int]] = []
        for i in order:
            neigh = {i}
            # include all j with sim >= threshold (j != i)
            js = np.where(S[i, :] >= threshold)[0].tolist()
            for j in js:
                if j != i:
                    neigh.add(j)
            if len(neigh) >= min_sz:
                raw_clusters.append(neigh)

        # --- NEW: collapse subset/superset pairs (A ⊂ B → keep only B) ---
        if len(raw_clusters) > 1:
            changed = True
            clusters = raw_clusters[:]
            while changed:
                changed = False
                to_drop = set()
                for a in range(len(clusters)):
                    if a in to_drop:
                        continue
                    A = clusters[a]
                    for b in range(len(clusters)):
                        if a == b or b in to_drop:
                            continue
                        B = clusters[b]
                        # if A is a proper subset of B, drop A (merging into B is equivalent to keeping B)
                        if A < B:
                            to_drop.add(a)
                            changed = True
                            break
                        # if equal, drop the later one to dedupe
                        if A == B and b > a:
                            to_drop.add(b)
                clusters = [c for idx, c in enumerate(clusters) if idx not in to_drop]
        else:
            clusters = raw_clusters

        # Optional: merge highly overlapping clusters
        if merge_overlaps and len(raw_clusters) > 1:
            changed = True
            while changed:
                changed = False
                merged: List[Set[int]] = []
                used = [False] * len(clusters)
                for a in range(len(clusters)):
                    if used[a]:
                        continue
                    base = set(clusters[a])
                    for b in range(a + 1, len(clusters)):
                        if used[b]:
                            continue
                        inter = len(base & clusters[b])
                        union = len(base | clusters[b])
                        jac = inter / union if union > 0 else 0.0
                        if jac >= overlap_jaccard:
                            base |= clusters[b]
                            used[b] = True
                            changed = True
                    used[a] = True
                    merged.append(base)
                clusters = merged

            # Final safety: collapse subset/superset pairs after merging
            if len(clusters) > 1:
                to_drop = set()
                for a in range(len(clusters)):
                    if a in to_drop:
                        continue
                    A = clusters[a]
                    for b in range(len(clusters)):
                        if a == b or b in to_drop:
                            continue
                        B = clusters[b]
                        if A < B or A == B and b > a:
                            to_drop.add(a)
                            break
                clusters = [c for idx, c in enumerate(clusters) if idx not in to_drop]

            # return as dict with sequential ids
            return {idx: cl for idx, cl in enumerate(clusters)}

        # No merging
        return {idx: cl for idx, cl in enumerate(raw_clusters)}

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
            self.matrix_a, self.config.similarity_threshold,
            allow_overlap=self.config.allow_overlap,
            merge_overlaps=self.config.merge_overlaps,
            overlap_jaccard=self.config.overlap_jaccard,
        )

        # Hierarchical clustering with different numbers of clusters (if not threshold_only)
        if not self.config.threshold_only:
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
            self.matrix_b, self.config.similarity_threshold,
            allow_overlap=self.config.allow_overlap,
            merge_overlaps=self.config.merge_overlaps,
            overlap_jaccard=self.config.overlap_jaccard,
        )
        
        # Hierarchical clustering with different numbers of clusters (if not threshold_only)
        if not self.config.threshold_only:
            for n_clusters in [5, 10, 15]:
                if n_clusters < self.n_heads:
                    self.clusters_b[f'hierarchical_{n_clusters}'] = self._hierarchical_clustering(
                        self.matrix_b, n_clusters
                    )
        
        logger.info(f"Matrix B clustering complete: {len(self.clusters_b)} methods")

    def find_both_clusters(self):
        """Find heads that are similar in both matrices (less-strict combined threshold only)."""
        logger.info("Finding heads similar in both matrices")

        if self.matrix_a is None or self.matrix_b is None:
            logger.warning("Cannot find combined clusters - both matrices are required")
            return

        # Combined similarity (geometric mean)
        combined_similarity = np.sqrt(self.matrix_a * self.matrix_b)

        # Threshold-based clustering on combined similarity
        self.clusters_both = {}  # reset
        self.clusters_both['threshold'] = self._threshold_clustering(
            combined_similarity, self.config.similarity_threshold,
            allow_overlap=self.config.allow_overlap,
            merge_overlaps=self.config.merge_overlaps,
            overlap_jaccard=self.config.overlap_jaccard,
        )

        logger.info("Both matrices clustering complete: 1 method (threshold)")

    def analyze_clusters(self) -> Dict[str, Any]:
        """Generate comprehensive cluster analysis"""
        logger.info("Analyzing clusters")
        
        analysis = {
            'summary': {}
        }
        
        # Only include analysis for matrices that were used
        if self.config.use_matrix_a and self.clusters_a:
            analysis['matrix_a_clusters'] = self._analyze_cluster_set(self.clusters_a, 'Matrix A (Token Intersection)')
        
        if self.config.use_matrix_b and self.clusters_b:
            analysis['matrix_b_clusters'] = self._analyze_cluster_set(self.clusters_b, 'Matrix B (Mapping Alignment)')
        
        if self.config.use_combined and self.config.use_matrix_a and self.config.use_matrix_b and self.clusters_both:
            analysis['both_clusters'] = self._analyze_cluster_set(self.clusters_both, 'Both Matrices')
        
        # Generate summary statistics
        analysis['summary'] = {
            'total_heads': self.n_heads,
            'matrix_a_methods': len(self.clusters_a) if self.config.use_matrix_a else 0,
            'matrix_b_methods': len(self.clusters_b) if self.config.use_matrix_b else 0,
            'both_methods': len(self.clusters_both) if (self.config.use_combined and self.config.use_matrix_a and self.config.use_matrix_b) else 0,
            'largest_cluster_a': max([len(cluster) for clusters in self.clusters_a.values() 
                                    for cluster in clusters.values()] + [0]) if self.config.use_matrix_a else 0,
            'largest_cluster_b': max([len(cluster) for clusters in self.clusters_b.values() 
                                    for cluster in clusters.values()] + [0]) if self.config.use_matrix_b else 0,
            'largest_cluster_both': max([len(cluster) for clusters in self.clusters_both.values() 
                                       for cluster in clusters.values()] + [0]) if (self.config.use_combined and self.config.use_matrix_a and self.config.use_matrix_b) else 0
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
            try:
                similarities_a = []
                similarities_b = []
                for i in cluster_heads:
                    for j in cluster_heads:
                        if i != j:
                            if hasattr(self, 'matrix_a') and self.matrix_a is not None:
                                similarities_a.append(self.matrix_a[i, j])
                            if hasattr(self, 'matrix_b') and self.matrix_b is not None:
                                similarities_b.append(self.matrix_b[i, j])
                
                cluster_analysis['avg_similarity_a'] = np.mean(similarities_a) if similarities_a else 0.0
                cluster_analysis['avg_similarity_b'] = np.mean(similarities_b) if similarities_b else 0.0
                
            except Exception as e:
                logger.warning(f"Error calculating similarities for cluster: {e}")
                cluster_analysis['avg_similarity_a'] = 0.0
                cluster_analysis['avg_similarity_b'] = 0.0
        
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
        # Skip dataset analysis if configured to do so
        if self.config.skip_dataset_analysis:
            logger.info("Skipping dataset pattern analysis as configured")
            return analysis
            
        logger.info("Analyzing dataset patterns for clusters")
        
        cluster_types = []
        if self.config.use_matrix_a and 'matrix_a_clusters' in analysis:
            cluster_types.append('matrix_a_clusters')
        
        if self.config.use_matrix_b and 'matrix_b_clusters' in analysis:
            cluster_types.append('matrix_b_clusters')
        
        if self.config.use_combined and self.config.use_matrix_a and self.config.use_matrix_b and 'both_clusters' in analysis:
            cluster_types.append('both_clusters')
        
        for cluster_type in cluster_types:
            # Analyze threshold clusters for this type
            threshold_key = 'threshold'
            if threshold_key in analysis[cluster_type]['methods']:
                clusters_info = analysis[cluster_type]['methods'][threshold_key]['clusters']
                dataset_analysis = self._analyze_cluster_datasets(clusters_info, cluster_type)
                
                # Add dataset analysis to the results
                analysis[cluster_type]['methods'][threshold_key]['dataset_patterns'] = dataset_analysis
        
        return analysis

    def _analyze_cluster_datasets(self, clusters_info: Dict, cluster_type: str) -> Dict[str, Any]:
        """
        Analyze common tokens/pairs using per-head NPZ caches saved as:
          output/<model_name>/new_head_mappings[/mlp0|/mlp1]/layer_L_head_H.npz
        Each NPZ must contain:
          - 'tokens': (1000,)  top salient token IDs
          - 'map10':  (1000,10) top-10 mapped target IDs per tokens[i]
          - OPTIONAL 'map100': (1000,100) if you extended the cache for ranking vs top-100

        Pairs are extracted to mirror Matrix-B logic:
          - choose one pivot head in the cluster
          - take its top-N source tokens and top-K_in targets per source
          - for every head in the cluster, check if the same (src->tgt) appears in its top-K_cur ranking
          - keep pairs that appear in ≥ 2 heads (coverage), ordered by smaller mean rank, then higher coverage
        """
        logger.info(f"Analyzing mappings from NPZ cache for cluster type: {cluster_type}")

        results: Dict[str, Any] = {}
        cross_cluster = {'sources': {}, 'targets': {}}

        # Hyperparams (must match how Matrix-B was built)
        N = self.config.n_salient_tokens  # e.g., 200 pivot sources
        K_in = self.config.k_mapping_tokens  # e.g., 10 pivot targets per source
        K_cur = 100  # top-100 ranks used to test presence
        use_map100 = True

        for cluster_id_str, cluster_info in clusters_info.items():
            head_keys = [h['head_key'] for h in cluster_info.get('heads', [])]
            if len(head_keys) < 2:
                continue

            # --- Load per-head caches (tokens/map10/map100) ---
            head_data: Dict[str, Dict[str, Any]] = {}
            head_sets_for_sources: Dict[str, set] = {}
            for hk in head_keys:
                parts = hk.split('_')
                layer, head = int(parts[1]), int(parts[3])
                cache_p = _head_cache_path(self.config.matrices_dir, self.config.model_name, layer, head)
                if not cache_p.exists():
                    logger.warning(f"Missing NPZ cache for {hk}: {cache_p}")
                    continue
                with np.load(cache_p, allow_pickle=False) as npz:
                    tokens = npz['tokens']  # (1000,)
                    map10 = npz['map10']  # (1000,10)
                    map100 = npz['map100'] if (use_map100 and 'map100' in npz) else None
                head_data[hk] = {'tokens': tokens, 'map10': map10, 'map100': map100}
                head_sets_for_sources[hk] = set(tokens[:N].tolist())

            if len(head_data) < 2:
                continue

            # --- Common sources (by presence in top-N across heads) ---
            source_head_count = Counter()
            for hk, s in head_sets_for_sources.items():
                for tok in s:
                    source_head_count[tok] += 1

            # --- Pivot-based pairs to match Matrix-B ---
            pivot_hk = head_keys[0]
            parts = pivot_hk.split('_')
            pivot_layer, pivot_head = int(parts[1]), int(parts[3])
            pivot_npz = _head_cache_path(self.config.matrices_dir, self.config.model_name, pivot_layer, pivot_head)

            pivot_sources: List[int] = []
            pivot_targets_by_src: Dict[int, List[int]] = {}

            if pivot_npz.exists():
                with np.load(pivot_npz, allow_pickle=False) as npz:
                    toks = npz['tokens']  # (1000,)
                    map10 = npz['map10']  # (1000,10)
                    map100 = npz['map100'] if 'map100' in npz else None

                pivot_sources = toks[:N].tolist()
                cap = map100.shape[1] if (map100 is not None) else map10.shape[1]
                use_k = min(K_in, cap)
                idx = {int(t): i for i, t in enumerate(toks.tolist())}
                for s in pivot_sources:
                    i = idx.get(int(s))
                    if i is None:
                        continue
                    row = (map100[i, :use_k] if (map100 is not None) else map10[i, :use_k]).tolist()
                    pivot_targets_by_src[int(s)] = [int(t) for t in row]
            else:
                logger.warning(f"Missing NPZ cache for pivot {pivot_hk}: {pivot_npz}")

            # If no pivot sources, there will be no pairs
            if not pivot_sources:
                common_pairs = OrderedDict()
            else:
                # Rank dicts for ALL heads in cluster over ALL pivot sources (top-K_cur)
                rank_by_head: Dict[str, Dict[int, Dict[int, int]]] = {}
                for hk in head_keys:
                    parts = hk.split('_')
                    lyr, hd = int(parts[1]), int(parts[3])
                    rdicts = get_rank_dicts_for_sources(
                        self.config.matrices_dir,
                        self.config.model_name,
                        self.maps,  # requires --load-model-for-ranking when cache is missing
                        lyr, hd,
                        pivot_sources,
                        k=K_cur,
                        apply_first_mlp=self.config.apply_first_mlp,
                    )
                    rank_by_head[hk] = rdicts  # {src_id: {tgt_id: rank}, ...}

                # Compute coverage (≥2 heads) and mean rank across heads for each pivot (src->tgt)
                pair_stats: Dict[Tuple[int, int], Dict[str, float]] = {}
                for s in pivot_sources:
                    cand_ts = pivot_targets_by_src.get(s, [])
                    if not cand_ts:
                        continue
                    for t in cand_ts:
                        ranks: List[float] = []
                        for hk in head_keys:
                            r = rank_by_head.get(hk, {}).get(int(s), {}).get(int(t))
                            if r is not None:
                                ranks.append(float(r))
                        coverage = len(ranks)
                        if coverage >= 2:
                            pair_stats[(int(s), int(t))] = {
                                "coverage": coverage,
                                "mean_rank": sum(ranks) / coverage
                            }

                # Order: smaller mean_rank first, then higher coverage
                ordered_pairs = sorted(
                    pair_stats.items(),
                    key=lambda kv: (kv[1]["mean_rank"], -kv[1]["coverage"], kv[0][0], kv[0][1])
                )

                # Save as OrderedDict (value = coverage), limit to 200
                if self._ensure_tokenizer_only():
                    common_pairs = OrderedDict(
                        (f"{self._tok_safe(s)}->{self._tok_safe(t)}", stats["coverage"])
                        for (s, t), stats in ordered_pairs[:200]
                    )
                else:
                    common_pairs = OrderedDict(
                        (f"{s}->{t}", stats["coverage"]) for (s, t), stats in ordered_pairs[:200]
                    )

            # Pack per-cluster result
            results[cluster_id_str] = {
                'heads': head_keys,
                'head_count': len(head_keys),
                'total_source_tokens': len(source_head_count),  # distinct sources across heads
                'total_pairs': len(common_pairs),
                # keep as IDs here; convert to strings after the loop
                'common_sources': dict(sorted(
                    ((int(t), c) for t, c in source_head_count.items() if c > 1),
                    key=lambda x: x[1], reverse=True
                )[:200]),
                # already string->coverage and already ordered
                'common_pairs': common_pairs,
            }

            # Cross-cluster tallies (optional)
            for tok in (t for t, c in source_head_count.items() if c > 1):
                cross_cluster['sources'].setdefault(int(tok), []).append(cluster_id_str)

        # After 'results' is fully built, convert IDs -> strings for saving
        decode_ok = self._ensure_tokenizer_only()
        if decode_ok:
            for cid, info in results.items():
                cs_ids = info.get('common_sources', {}) or {}
                info['common_sources'] = {self._tok_safe(int(k)): v for k, v in cs_ids.items()}
                # ensure legacy fields absent
                info.pop('common_pairs_ids', None)
                info.pop('matches', None)
            cross_sources = cross_cluster.get('sources', {}) or {}
            cross_sources_str = {self._tok(int(k)): v for k, v in cross_sources.items()}
        else:
            cross_sources_str = cross_cluster.get('sources', {}) or {}

        return {
            'cluster_patterns': results,
            'cross_cluster_patterns': {
                'sources': {k: v for k, v in list(cross_sources_str.items())[:50]},
            },
            'summary': {
                'clusters_with_patterns': len(results),
                'cross_cluster_source_tokens': len(cross_sources_str),
            }
        }

    def _save_dataset_reports(self, analysis: Dict[str, Any]):
        """Save detailed dataset analysis reports"""
        # Skip if dataset analysis was skipped
        if self.config.skip_dataset_analysis:
            logger.info("Skipping dataset reports as dataset analysis was skipped")
            return
            
        logger.info("Saving detailed dataset analysis reports")
        
        cluster_types = []
        if self.config.use_matrix_a and 'matrix_a_clusters' in analysis:
            cluster_types.append('matrix_a_clusters')
        
        if self.config.use_matrix_b and 'matrix_b_clusters' in analysis:
            cluster_types.append('matrix_b_clusters')
        
        if self.config.use_combined and self.config.use_matrix_a and self.config.use_matrix_b and 'both_clusters' in analysis:
            cluster_types.append('both_clusters')
        
        for cluster_type in cluster_types:
            if 'threshold' in analysis[cluster_type]['methods'] and 'dataset_patterns' in analysis[cluster_type]['methods']['threshold']:
                dataset_patterns = analysis[cluster_type]['methods']['threshold']['dataset_patterns']
                
                # Save detailed report
                report_file = self.output_path / f"{cluster_type}_dataset_patterns.json"
                with open(report_file, 'w', encoding='utf-8') as f:
                    json.dump(self._convert_numpy_types(dataset_patterns), f, ensure_ascii=False, indent=2)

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
                f.write("Overall Statistics:\n")
                f.write(f"- Clusters with patterns: {summary.get('clusters_with_patterns', 0)}\n")
                f.write(f"- Cross-cluster source tokens: {summary.get('cross_cluster_source_tokens', 0)}\n")
                f.write(f"- Cross-cluster target tokens: {summary.get('cross_cluster_target_tokens', 0)}\n\n")

            if 'cluster_patterns' in dataset_patterns:
                f.write("Cluster Details:\n")
                f.write("-" * 40 + "\n")

                for cluster_id, cluster_info in dataset_patterns['cluster_patterns'].items():
                    heads = cluster_info.get('heads', [])
                    total_src = cluster_info.get('total_source_tokens', 0)

                    common_sources = cluster_info.get('common_sources', {}) or {}
                    common_pairs = cluster_info.get('common_pairs', {}) or {}

                    f.write(f"\nCluster {cluster_id} ({cluster_info.get('head_count', len(heads))} heads):\n")
                    f.write(f"  Heads: {', '.join(heads)}\n")
                    f.write(f"  Total source tokens: {total_src}\n")
                    f.write(f"  Common sources: {len(common_sources)}\n")
                    f.write(f"  Common pairs: {len(common_pairs)}\n")

                    if common_sources:
                        top_sources = list(common_sources.items())[:5]
                        f.write(f"  Top common sources: {top_sources}\n")

                    if common_pairs:
                        top_pairs = list(common_pairs.items())[:3]
                        f.write(f"  Top common pairs: {top_pairs}\n")

            if 'cross_cluster_patterns' in dataset_patterns:
                f.write("\n\nCross-Cluster Patterns:\n")
                f.write("-" * 40 + "\n")
                cross_patterns = dataset_patterns['cross_cluster_patterns']

                sources = cross_patterns.get('sources', {}) or {}

                if sources:
                    f.write("\nSource tokens in multiple clusters:\n")
                    for token, clusters in sources.items():
                        f.write(f"  '{token}' appears in clusters: {clusters}\n")


    def save_results(self, analysis: Dict[str, Any]):
        """Save clustering results"""
        logger.info("Saving clustering results")

        try:
            # Convert numpy types for JSON serialization
            analysis_json_ready = self._convert_numpy_types(analysis)
            
            # # Save complete analysis as JSON
            # analysis_file = self.output_path / "clustering_analysis.json"
            # with open(analysis_file, 'w', encoding='utf-8') as f:
            #     json.dump(analysis_json_ready, f, ensure_ascii=False, indent=2)

            # Save cluster memberships as CSV
            self._save_cluster_memberships()
            
            # Try to generate visualizations, but continue if they fail
            try:
                self._create_visualizations()
            except Exception as e:
                logger.error(f"Error creating visualizations: {e}")
            
            # Try to save dataset reports, but continue if they fail
            try:
                self._save_dataset_reports(analysis)
            except Exception as e:
                logger.error(f"Error saving dataset reports: {e}")
            
            logger.info(f"Results saved to {self.output_path}")
        except Exception as e:
            logger.error(f"Error saving results: {e}")
    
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
        """Create per-method cluster membership grid PDFs (no overlap rendering)."""
        try:
            # Matrix A — token intersection → "Salient Tokens Score"
            if self.config.use_matrix_a and self.clusters_a:
                if 'threshold' in self.clusters_a:
                    self._plot_cluster_membership_grid(
                        self.clusters_a['threshold'],
                        "Clusters by Salient Tokens Score",
                        "matrix_a_threshold_grid.pdf"
                    )
                if not self.config.threshold_only:
                    for k in [5, 10, 15]:
                        key = f"hierarchical_{k}"
                        if key in self.clusters_a:
                            self._plot_cluster_membership_grid(
                                self.clusters_a[key],
                                f"Clusters by Salient Tokens Score (Hierarchical k={k})",
                                f"matrix_a_hierarchical_{k}_grid.pdf"
                            )

            # Matrix B — mapping alignment → "Mapping Score"
            if self.config.use_matrix_b and self.clusters_b:
                if 'threshold' in self.clusters_b:
                    self._plot_cluster_membership_grid(
                        self.clusters_b['threshold'],
                        "Clusters by Mapping Score",
                        "matrix_b_threshold_grid.pdf"
                    )
                if not self.config.threshold_only:
                    for k in [5, 10, 15]:
                        key = f"hierarchical_{k}"
                        if key in self.clusters_b:
                            self._plot_cluster_membership_grid(
                                self.clusters_b[key],
                                f"Clusters by Mapping Score (Hierarchical k={k})",
                                f"matrix_b_hierarchical_{k}_grid.pdf"
                            )

            # Combined — geometric mean of A & B → "Both Salient Tokens and Mapping Scores"
            if (
                    self.config.use_combined and self.config.use_matrix_a and self.config.use_matrix_b and self.clusters_both):
                if 'threshold' in self.clusters_both:
                    self._plot_cluster_membership_grid(
                        self.clusters_both['threshold'],
                        "Clusters by Both Salient Tokens and Mapping Scores",
                        "both_threshold_grid.pdf"
                    )
                # Intersection method is stricter; you said keep the less strict only → skip plotting 'intersection'.

        except Exception as e:
            logger.warning(f"Error creating visualizations: {e}")

    def run_complete_analysis(self) -> Dict[str, Any]:
        """Run complete clustering analysis"""
        logger.info("Running complete clustering analysis")
        
        # Perform clustering based on configuration
        if self.config.use_matrix_a:
            logger.info("Running clustering on matrix A (token intersection)")
            self.cluster_matrix_a()
        else:
            logger.info("Skipping matrix A clustering")
            self.clusters_a = {}
        
        if self.config.use_matrix_b:
            logger.info("Running clustering on matrix B (mapping alignment)")
            self.cluster_matrix_b()
        else:
            logger.info("Skipping matrix B clustering")
            self.clusters_b = {}
        
        if self.config.use_combined and self.config.use_matrix_a and self.config.use_matrix_b:
            logger.info("Running combined matrix clustering")
            self.find_both_clusters()
        else:
            logger.info("Skipping combined matrix clustering")
            self.clusters_both = {}
        
        # Analyze results
        analysis = self.analyze_clusters()
        
        
        # Add dataset pattern analysis
        logger.info("Adding dataset pattern analysis")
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
    load_model_for_ranking = "--load-model-for-ranking" in sys.argv
    
    # Matrix selection options
    use_matrix_a = not ("--skip-matrix-a" in sys.argv)
    use_matrix_b = not ("--skip-matrix-b" in sys.argv)
    use_combined = not ("--skip-combined" in sys.argv)
    
    # Clustering method options
    threshold_only = "--threshold-only" in sys.argv
    symmetric_matrix = "--symmetric-matrix" in sys.argv
    skip_dataset_analysis = "--skip-dataset-analysis" in sys.argv
    allow_overlap = "--allow-overlap" in sys.argv
    merge_overlaps = "--merge-overlaps" in sys.argv
    oj = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--overlap-jaccard=")), None)
    overlap_jaccard = float(oj) if oj is not None else 0.8

    st = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--similarity-threshold=")), None)
    similarity_threshold = float(st) if st is not None else 0.5

    # If only one matrix is specified explicitly, use only that one
    if "--only-matrix-a" in sys.argv:
        use_matrix_a, use_matrix_b, use_combined = True, False, False
    elif "--only-matrix-b" in sys.argv:
        use_matrix_a, use_matrix_b, use_combined = False, True, False
    
    config = ClusteringConfig(
        model_name=model_name,
        similarity_threshold=similarity_threshold,
        min_cluster_size=2,
        matrices_dir="output",
        output_dir="cluster_results",
        force_regenerate_datasets=force_regenerate,
        skip_model_loading = not load_model_for_ranking,  # Only load model when generating datasets
        use_matrix_a=use_matrix_a,
        use_matrix_b=use_matrix_b,
        use_combined=use_combined,
        threshold_only=threshold_only,
        symmetric_matrix=symmetric_matrix,
        skip_dataset_analysis=skip_dataset_analysis,
        allow_overlap=allow_overlap,
        merge_overlaps=merge_overlaps,
        overlap_jaccard=overlap_jaccard,
    )

    print(f""""
=== Running with the following configurations ===
Model: {model_name}"
Matrix: Matrix A: {use_matrix_a}, Matrix B: {use_matrix_b}
Clustering: Threshold only: {threshold_only} (Overlapping: {allow_overlap})
Matrix symmetrization: {symmetric_matrix}

===================================================""")

    analyzer = HeadClusteringAnalyzer(config)
    
    if generate_datasets:
        # Generate and save all datasets
        analyzer.generate_all_datasets()
        print(f"✅ Generated datasets for all heads in model {model_name}")
        print(f"📁 Saved to: {config.head_data_dir}/{model_name}/dataset/")
        print("💡 Next time you can run clustering without --generate-datasets flag")
        
    
    # Run clustering analysis
    analysis = analyzer.run_complete_analysis()
    
    # Print summary
    print("\n=== Head Clustering Analysis Summary ===")
    print(f"Total heads analyzed: {analysis['summary']['total_heads']}")
    
    if use_matrix_a:
        print(f"Largest cluster (Matrix A): {analysis['summary']['largest_cluster_a']} heads")
    
    if use_matrix_b:
        print(f"Largest cluster (Matrix B): {analysis['summary']['largest_cluster_b']} heads")
    
    if use_combined and use_matrix_a and use_matrix_b:
        print(f"Largest cluster (Both): {analysis['summary']['largest_cluster_both']} heads")
    
    print(f"\nResults saved to: {config.matrices_dir}/{model_name}/{config.output_dir}/")
    
    # Print which matrices were used
    print("\nMatrices used for clustering:")
    if use_matrix_a:
        print("- Matrix A (Token Intersection)")
    if use_matrix_b:
        print("- Matrix B (Mapping Alignment)")
    if use_combined and use_matrix_a and use_matrix_b:
        print("- Combined (Both Matrices)")
    
    # Print clustering methods used
    print("\nClustering methods used:")
    if threshold_only:
        print("- Threshold-based clustering only (skipped hierarchical)")
    else:
        print("- Threshold-based clustering")
        print("- Hierarchical clustering with varying cluster counts")
    
    # Print matrix symmetrization status
    if symmetric_matrix:
        print("\nMatrix symmetrization: Enabled (matrices made symmetric before clustering)")
    else:
        print("\nMatrix symmetrization: Disabled (using original asymmetric matrices)")
        
    # Print dataset analysis status
    if skip_dataset_analysis:
        print("\nDataset analysis: Skipped (for faster processing)")
    else:
        print("\nDataset analysis: Enabled (analyzing token mappings in each cluster)")


if __name__ == "__main__":

    models = ["gemma2", "gpt2", "gpt2-xl"] #, "gpt2"
    thresholds = [0.50, 0.35,0.25] #
    overlaps = [False, True] #

    for model in models:
        for thr in thresholds:
            for overlap in overlaps:
                print("\n" + "="*60)
                print(f">>> Running {model} | threshold={thr} | overlap={overlap}")
                print("="*60)

                # Build sys.argv dynamically
                sys.argv = [
                    sys.argv[0],
                    model,
                    "--load-model-for-ranking",
                    "--threshold-only",
                    "--symmetric-matrix",
                    f"--similarity-threshold={thr}",
                ]
                if overlap:
                    sys.argv += [
                        "--allow-overlap",
                        "--merge-overlaps",
                        "--overlap-jaccard=0.8",
                    ]

                main()

    #
    # # Check if any command-line arguments were provided
    # if len(sys.argv) <= 1:  # Only the script name is present
    #     # Use default arguments
    #     sys.argv = [
    #         sys.argv[0],  # Script name
    #         'gpt2',       # Model name: gemma2, gpt2, gpt2-xl
    #         '--load-model-for-ranking',
    #         '--threshold-only',
    #         '--symmetric-matrix',
    #         '--allow-overlap',
    #         '--merge-overlaps',
    #         '--overlap-jaccard=0.8',
    #         '--similarity-threshold=0.35',
    #     ]
    #
    # main()
 
    