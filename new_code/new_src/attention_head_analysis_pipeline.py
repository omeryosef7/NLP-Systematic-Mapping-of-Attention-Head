from dotenv import load_dotenv

# from new_code.new_src.tmp import cache_dir

load_dotenv()

import os
import sys
import yaml
import json
import torch
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import logging
from huggingface_hub import login
from transformers import AutoTokenizer
import transformer_lens
from tabulate import tabulate
import re
import tqdm
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from itertools import product

# Load root_dir from config.yaml
config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../config.yaml'))
with open(config_path, 'r') as f:
    config_yaml = yaml.safe_load(f)
root_dir = os.path.abspath(config_yaml['root_dir'])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
# Add MAPS_legacy to sys.path using root_dir
maps_legacy = os.path.join(root_dir, 'MAPS_legacy')
if maps_legacy not in sys.path:
    sys.path.insert(0, maps_legacy)

# Add MAPS_legacy to sys.path
maps_legacy = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "MAPS_legacy"))
if maps_legacy not in sys.path:
    sys.path.insert(0, maps_legacy)

from new_code.new_src.pipeline_utils import (save_list_of_lists_to_csv, save_dict_to_csv, GeminiSession,
                                             _load_or_build_head_cache, get_rank_dicts_for_sources)
from src.utils import get_w_vo
from src.maps import MAPS

# Configure logging
logging.basicConfig(level=logging.INFO)
stdout_handler = logging.StreamHandler(sys.stdout)
# Add the handler to the root logger
logging.getLogger().addHandler(stdout_handler)
logger = logging.getLogger(__name__)

RESULTS_CSV_DIR = "results_csv"
Path(RESULTS_CSV_DIR).mkdir(exist_ok=True)


@dataclass
class HeadAnalysisConfig:
    """Configuration for attention head analysis"""
    model_name: str = "gpt2-xl"
    k_salient_tokens: int = 15
    k_mappings: int = 5
    apply_first_mlp: bool = True
    use_gpu: bool = True
    gemini_model: str = 'gemini-2.5-flash'
    output_dir: str = "attention_head_results"
    head_mappings_dir: str = "head_mappings"
    descriptions_dir: str = "descriptions"
    dataset_dir: str = "dataset"
    patterns_dir: str = "patterns"
    save_intermediate: bool = True


class AttentionHeadAnalyzer:
    """Main class for attention head analysis pipeline"""

    def __init__(self, config: HeadAnalysisConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.maps = None
        self.gemini = None
        self.device = None

        # Create output directory
        Path(os.path.join(config.output_dir, config.model_name)).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(config.output_dir, config.model_name, config.head_mappings_dir)).mkdir(parents=True,
                                                                                                 exist_ok=True)
        Path(os.path.join(config.output_dir, config.model_name, config.descriptions_dir)).mkdir(parents=True,
                                                                                                exist_ok=True)
        Path(os.path.join(config.output_dir, config.model_name, config.dataset_dir)).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(config.output_dir, config.model_name, config.patterns_dir)).mkdir(parents=True, exist_ok=True)
        self._setup_environment()
        self._load_model()
        self._setup_llm()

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
            login(token=hf_token)

    def _load_model(self):
        """Load the transformer model and tokenizer"""
        logger.info(f"Loading model: {self.config.model_name}")
        model_name = config_yaml['huggingface_models'][self.config.model_name]
        cache_dir = os.getenv('HF_HOME')  # set cache dir in your .env file
        print(f"Cache dir: {cache_dir}")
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

    def _setup_llm(self):
        """Setup LLM for analysis"""
        try:
            self.gemini = GeminiSession(model_name=self.config.gemini_model)
            logger.info("LLM setup completed")
        except Exception as e:
            logger.warning(f"LLM setup failed: {e}")
            self.gemini = None

    def get_mapping_str(self, tokens, mappings):
        mappings_str = ""
        for ix, token in enumerate(tokens):
            if ix > 0:
                mappings_str += "\n"
            mappings_str += f"{token}: "
            mappings_str += ",".join(mappings[ix])
        return mappings_str

    def _parse_json_codeblock(self, text: str) -> Optional[Dict[str, Any]]:
        m = re.search(r"```json\s*({[\s\S]*?})\s*```", str(text))
        if not m:
            return None
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            return None

    def create_plug_in_prompt(self, tokens, mappings):

        prompt = f"""Below you are given a list of input strings, and a list of mappings: each mapping is between an input string and a list of 5 strings. 
    Mappings are provided in the format "s: t1, t2, t3, t4, t5" where each of s, t1, t2, t3, t4, t5 is a short string, typically corresponding to a single word or a sub-word.
    Your goal is to describe shortly and simply the inputs and the function that produces these mappings. To perform the task, look for semantic and textual patterns. 
    For example, input tokens 'water','ice','freeze' are water-related, and a mapping ('fire':'f') is from a word to its first letter.
    As a final response, suggest the most clear patterns observed or indicate that no clear pattern is visible (write only the word "Unclear").
    Provide at least one example in the format "input -> output" fot the patterns you observed. The input MUST be from the provided inputs and the output MUST be among its mapped targets.
    Your response should be a vaild json, with the following keys: 
    "Reasoning": your reasoning.
    "Input strings": One sentence describing the input strings.
    "Observed pattern": One sentence describing the most clear patterns observed.
    "examples": ["input1 -> output1", "input2 -> output2"]

    If no clear pattern exists return:
    "status": "Unclear"
    
    The input strings are:
    {tokens}

    The mappings are: 
    {self.get_mapping_str(tokens, mappings)}
    """
        return prompt

    def create_analysis_and_mapping_prompt(self, tokens, mappings):

        prompt = """You are given a list of input strings and a list of mappings; each mapping is between an input string and a list of 5 strings. 
Mappings are provided in the format "s: t1, t2, t3, t4, t5" where each of s, t1, t2, t3, t4, t5 is a short string, typically corresponding to a single word or a sub-word.
Your goal is to analyze the set and extract the most prominent **distinct** mappings (return **one or two** mappings total).
- For example, input tokens 'water','ice','freeze' are water-related, and a mapping ('fire':'f') is from a word to its first letter.
- A distinct mapping maps each input to a single, well-defined output type/function.
- Do NOT merge different functions (e.g., "Italian" -> pasta, vs. "Italian" -> Rome are distinct, the first maps between a country and its food and the other between a country and its capital city).
- Mapping names MUST be snake_case (no spaces, use underscores).
- Provide exactly one example in the format "input -> output", and the input MUST be from the provided inputs and the output MUST be among its mapped targets.

Respond **ONLY** with a fenced JSON code block matching exactly one of the following schemas.

If you found 1–2 clear mappings:

{
  "mapping_A_name": {
    "Reasoning": "your reasoning.",
    "Input strings": "One sentence describing the inputs (consistent type/tense/POS/entity).",
    "Observed pattern": "One sentence describing the outputs (consistent type/tense/POS/entity).",
    "example": "input -> output"
  },
  "mapping_B_name": {
    "Reasoning": "your reasoning.",
    "Input strings": "...",
    "Observed pattern": "...",
    "example": "input -> output"
  }
}

If no clear pattern exists return:

{ "status": "Unclear" }

General instructions:
- Trim leading/trailing spaces from all input strings and mappings.
- Return only the JSON code block; no extra text

The input strings are:
%s

The mappings are: 
%s
""" % (tokens, self.get_mapping_str(tokens, mappings))

        return prompt

    def create_dataset_prompt(self):
        prompt = """Now, based on the most clear patterns you observed (chose at most 2 patterns), create a dataset of 200 examples.
Return valid JSON of the form:
{
    "mapping_A_name": [["input_token", "output_token"], ...],
    "mapping_B_name": [["input_token", "output_token"], ...]
}

Requirements:
- Mapping names MUST be snake_case (no spaces, use underscores) and describe a single observed pattern.
- Only use inputs/outputs consistent with the mapping; ensure diversity.
- If you only had one mapping, return a single key (omit the other).
"""
        return prompt

    def extract_head_mappings(self, layer: int, head: int, save=True) -> Tuple[List[str], List[List[str]]]:
        """Extract word mappings for a specific attention head"""
        logger.info(f"Extracting mappings for layer {layer}, head {head}")

        try:
            salient_tokens_decoded, salient_mappings_decoded = self.maps.get_salient_operations(
                layer, head,
                self.config.k_salient_tokens,
                self.config.k_mappings,
                self.config.apply_first_mlp
            )
            # Save to CSV
            if self.config.output_dir and self.config.head_mappings_dir and save:
                output_dir = os.path.join(self.config.output_dir, self.config.model_name, self.config.head_mappings_dir)
                csv_path = os.path.join(output_dir, f"head_{layer}_{head}_mappings.csv")
                save_list_of_lists_to_csv(
                    [[tok] + mapping for tok, mapping in zip(salient_tokens_decoded, salient_mappings_decoded)],
                    header=["Token"] + [f"Mapping_{i + 1}" for i in range(self.config.k_mappings)],
                    filename=csv_path
                )
                logger.info(f"Saved mappings to {csv_path}")
            return salient_tokens_decoded, salient_mappings_decoded

        except Exception as e:
            logger.error(f"Error extracting mappings for layer {layer}, head {head}: {e}")
            return [], []

    def generate_dataset(self, salient_tokens:
    List[str], salient_mappings: List[List[str]], layer, head, save=True) -> Tuple[
        Dict[str, Any], Dict[str, Any]]:
        """
        Generates description and dataset
        """
        if not self.gemini:
            return {"error": "LLM not available"}

        pattern_path = os.path.join(self.config.output_dir, self.config.model_name, self.config.patterns_dir,
                                    f"head_{layer}_{head}_patterns.json")
        description_path = os.path.join(self.config.output_dir, self.config.model_name, self.config.descriptions_dir,
                                        f"head_{layer}_{head}_patterns.json")
        dataset_path = os.path.join(self.config.output_dir, self.config.model_name, self.config.dataset_dir,
                                    f"head_{layer}_{head}_dataset.json")

        if os.path.exists(description_path) and os.path.exists(dataset_path):
            logger.info(f"dataset already exists at {dataset_path}")
            with open(description_path, "r", encoding="utf-8") as f:
                desc = json.load(f)
            with open(dataset_path, "r", encoding="utf-8") as f:
                dataset = json.load(f)
            return desc, dataset   # optionally return existing result

        # Clean tokens (remove quotes)
        clean_tokens = [tok[1:-1] if tok.startswith("'") and tok.endswith("'") else tok
                        for tok in salient_tokens]
        clean_mappings = [[tok[1:-1] if tok.startswith("'") and tok.endswith("'") else tok
                           for tok in mapping] for mapping in salient_mappings]

        desc: Dict[str, Any] = {}
        dataset: Dict[str, Any] = {}

        prompt = self.create_plug_in_prompt(clean_tokens, clean_mappings)
        resp  = self.gemini.send_message(prompt)

        if resp:

            parsed = self._parse_json_codeblock(resp)

            if parsed is None:
                logger.info(f"Could not parse description for layer {layer}, head {head}: {resp}")
                desc = {"raw_response": str(resp)}
            elif parsed.get("status") == "Unclear":
                desc = parsed  # {"status": "Unclear"}
            else:
                desc = parsed

                ds_prompt = self.create_dataset_prompt()
                resp2 = self.gemini.send_message(ds_prompt)
                if resp2:
                    parsed2 = self._parse_json_codeblock(resp2)
                    dataset = parsed2 if parsed2 is not None else {"raw_response": str(resp2)}

        if desc and save:
            os.makedirs(os.path.dirname(description_path), exist_ok=True)
            with open(description_path, "w", encoding="utf-8") as f:
                json.dump(desc, f, ensure_ascii=False, indent=2)

        if dataset and save:
            os.makedirs(os.path.dirname(dataset_path), exist_ok=True)

            with open(dataset_path, "w", encoding="utf-8") as f:
                json.dump(dataset, f, ensure_ascii=False, indent=2)

        return desc, dataset

    def score_head_function(self, layer: int, head: int, target_dataset: List[List[str]], save_csv=True) -> float:
        """Score how well a head implements a target function"""
        logger.info(f"Scoring head {layer}.{head} against target function")

        try:
            # Extract head mappings
            salient_tokens, salient_mappings = self.extract_head_mappings(layer, head, save=False)

            if not salient_tokens or not salient_mappings:
                return 0.0

            # Create mapping dictionary
            head_mappings = {}
            for token, mappings in zip(salient_tokens, salient_mappings):
                clean_token = token[1:-1] if token.startswith("'") and token.endswith("'") else token
                clean_mappings = [m[1:-1] if m.startswith("'") and m.endswith("'") else m
                                  for m in mappings]
                head_mappings[clean_token] = clean_mappings

            # Score based on overlap with target dataset
            score = 0.0
            total_pairs = len(target_dataset)
            score_rows = []
            for input_token, target_output in target_dataset:
                found = 0
                if input_token in head_mappings:
                    head_outputs = head_mappings[input_token]
                    if target_output in head_outputs:
                        score += 1.0
                        found = 1
                    elif any(target_output.lower() in output.lower() or output.lower() in target_output.lower()
                             for output in head_outputs):
                        score += 0.5
                        found = 0.5
                score_rows.append({"Input": input_token, "Target": target_output, "Found": found})
            if save_csv:
                csv_path = os.path.join(RESULTS_CSV_DIR, f"head_{layer}_{head}_score.csv")
                save_dict_to_csv(score_rows, csv_path)
                logger.info(f"Saved score details to {csv_path}")
            return score / total_pairs if total_pairs > 0 else 0.0

        except Exception as e:
            logger.error(f"Error scoring head {layer}.{head}: {e}")
            return 0.0

    def extract_all_head_mappings(self, first_layer: int = None, last_layer: int = None, first_head: int = None,
                                  last_head: int = None) -> Dict:
        """Extract mappings for all attention heads in the model"""
        logger.info("Starting comprehensive head mapping extraction")
        if first_layer is None:
            first_layer = 0
        if last_layer is None:
            last_layer = len(self.model.blocks)
        if first_head is None:
            first_head = 0
        if last_head is None:
            last_head = self.model.blocks[0].attn.W_Q.shape[0]

        for layer, head in tqdm(
                product(range(first_layer, last_layer), range(first_head, last_head)),
                total=(last_layer - first_layer) * (last_head - first_head),
                desc="Processing layer/head"
        ):
                head_key = f"layer_{layer}_head_{head}"
                logger.info(f"Extracting mappings for {head_key}")

                try:
                    salient_tokens, salient_mappings = self.extract_head_mappings(layer, head)

                    if not salient_tokens:
                        logger.warning(f"No salient tokens found for {head_key}, skipping")
                        continue
                    logger.info(f"Found {len(salient_tokens)} salient tokens for {head_key}")
                except Exception as e:
                    logger.error(f"Error extracting mappings for {head_key}: {e}")
                    continue

    def analyze_all_heads(self, max_layers: Optional[int] = None,
                          max_heads: Optional[int] = None) -> Dict:
        """Analyze all attention heads in the model"""
        logger.info("Starting comprehensive head analysis")

        if max_layers is None:
            max_layers = self.model.cfg.n_layers
        if max_heads is None:
            max_heads = self.model.cfg.n_heads

        results = {
            "model_name": self.config.model_name,
            "total_layers": max_layers,
            "total_heads": max_heads,
            "head_analyses": {},
            "summary": {}
        }

        for layer in range(max_layers):
            for head in range(max_heads):
                salient_tokens, salient_mappings = self.extract_head_mappings(layer, head)
                if not salient_tokens:
                    continue

                desc, dset = self.generate_dataset(salient_tokens, salient_mappings, layer, head)
                if isinstance(dset, dict):
                    dataset_size = sum(len(v) for v in dset.values() if isinstance(v, list))
                else:
                    dataset_size = 0

                head_key = f"layer_{layer}_head_{head}"

                results["head_analyses"][head_key] = {
                    "layer": layer,
                    "head": head,
                    "salient_tokens": salient_tokens,
                    "salient_mappings": salient_mappings,
                    "description": desc,
                    "generated_dataset": dset,
                    "dataset_size": dataset_size,
                }

                if self.config.save_intermediate:
                    self._save_intermediate_results(head_key, results["head_analyses"][head_key])

        # Generate summary
        results["summary"] = self._generate_analysis_summary(results["head_analyses"])

        # Save final results
        self._save_final_results(results)

        return results

    def _save_intermediate_results(self, head_key: str, analysis: Dict):
        """Save intermediate results for a single head"""
        output_file = Path(self.config.output_dir) / self.config.model_name / f"{head_key}_analysis.json"
        with open(output_file, 'w') as f:
            json.dump(analysis, f, indent=2)

    def _save_final_results(self, results: Dict):
        """Save final comprehensive results"""
        output_file = Path(self.config.output_dir) / self.config.model_name / "comprehensive_analysis.json"

        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

        # Also save as CSV for easy analysis
        summary_data = []
        for head_key, analysis in results["head_analyses"].items():
            summary_data.append({
                "head_key": head_key,
                "layer": analysis["layer"],
                "head": analysis["head"],
                "pattern": analysis["description"].get("Observed pattern", "Unknown"),
                "dataset_size": analysis["dataset_size"],
                "input_type": analysis["description"].get("Input strings", "Unknown")
            })

        df = pd.DataFrame(summary_data)
        csv_file = Path(self.config.output_dir) / self.config.model_name / "head_analysis_summary.csv"
        df.to_csv(csv_file, index=False)

        logger.info(f"Results saved to {self.config.output_dir}")

    def _generate_analysis_summary(self, head_analyses: Dict) -> Dict:
        """Generate summary statistics from head analyses"""
        total_heads = len(head_analyses)
        patterns = {}
        dataset_sizes = []

        for analysis in head_analyses.values():
            desc = analysis.get("description", {})
            if isinstance(desc, dict) and "status" not in desc:
                # count each mapping name (top-level keys)
                for k in desc.keys():
                    patterns[k] = patterns.get(k, 0) + 1
            else:
                patterns["Unknown"] = patterns.get("Unknown", 0) + 1
            dataset_sizes.append(analysis.get("dataset_size", 0))

        return {
            "total_heads_analyzed": total_heads,
            "pattern_distribution": patterns,
            "avg_dataset_size": sum(dataset_sizes) / len(dataset_sizes) if dataset_sizes else 0,
            "max_dataset_size": max(dataset_sizes) if dataset_sizes else 0,
            "min_dataset_size": min(dataset_sizes) if dataset_sizes else 0
        }

    def find_best_heads_for_function(self, target_dataset: List[List[str]],
                                     top_k: int = 10) -> List[Tuple[str, float]]:
        """Find the best heads for implementing a specific function"""
        logger.info(f"Finding best heads for target function with {len(target_dataset)} examples")

        head_scores = []

        for layer in range(self.model.cfg.n_layers):
            for head in range(self.model.cfg.n_heads):
                score = self.score_head_function(layer, head, target_dataset)
                if score > 0:
                    head_key = f"layer_{layer}_head_{head}"
                    head_scores.append((head_key, score))

        # Sort by score and return top k
        head_scores.sort(key=lambda x: x[1], reverse=True)
        return head_scores[:top_k]

    @torch.no_grad()
    def build_head_similarity_matrices(
            self,
            apply_first_mlp: bool = True,
            n_input_tokens: int = 200, # for silent token intersection metrics
            n_other_tokens: int = 200, # for silent token intersection metrics
            # Note: if n_input_tokens == n_other_tokens, we will get a symmetric matrix

            n_input_tokens_mapping=200,  # number of source tokens per input head for mapping metrics
            k_input_tokens_mapping=10,  # number of target tokens per source token (from the input head)
            k_maps_top: int = 100,  # ranking cutoff for target tokens in current heads
            save_dir: Optional[str] = None,
            output_metrics: Optional[str] = None,  # None, "intersection", or "mapping"
    ) -> Dict[str, Any]:
        """
        For every 'INPUT head' (h_in), compute scores vs every other 'current head' (h_cur):

        Matrix A (token-intersection):
            |Top-`n_input_tokens` INPUT tokens ∩ Top-`n_other_tokens` CURRENT tokens| / n_input_tokens
            (normalized to [0,1])

        Matrix B (mapping-alignment):
            - For each INPUT head, take its top-`n_input_tokens_mapping` source tokens.
            - For each source token, collect its top-`k_input_tokens_mapping` mapped target tokens.
            - For every CURRENT head, get its top-`k_maps_top` mapping list for those same source tokens.
            - For each (src, tgt) pair, if tgt is within the top-`k_maps_top` list at rank r (0-based),
              add a score proportional to (k_maps_top - r)/k_maps_top; else 0.
            - The final score is the mean across all pairs. In [0,1).

        Args:
            output_metrics: Controls which metrics to compute and return:
                - None: Compute both metrics (default)
                - "intersection": Compute only token intersection
                - "mapping": Compute only mapping alignment
                - Any other value will raise ValueError

        Returns dict with matrices and meta; also saves (.npy, .csv) + heatmaps (.png).
        """
        # Validate output_metrics parameter
        valid_metrics = [None, "intersection", "mapping"]
        if output_metrics not in valid_metrics:
            raise ValueError(f"output_metrics must be one of {valid_metrics}, got '{output_metrics}'")
            
        # Determine which metrics to compute
        compute_intersection = output_metrics is None or output_metrics == "intersection"
        compute_mapping = output_metrics is None or output_metrics == "mapping"
        model = self.model
        maps = self.maps
        L, H = model.cfg.n_layers, model.cfg.n_heads
        Htot = L * H

        if compute_intersection and (n_input_tokens > 1000 or n_other_tokens > 1000):
            raise ValueError("Intersection uses cached top-1000 only; reduce n_input_tokens/n_other_tokens ≤ 1000.")

        if compute_mapping and (n_input_tokens_mapping > 1000 or k_input_tokens_mapping > 10):
            raise ValueError(
                "Mapping uses cached (1000,10) only; reduce n_input_tokens_mapping ≤ 1000 and k_input_tokens_mapping ≤ 10.")

        # Storage
        token_intersection = np.zeros((Htot, Htot), dtype=np.float32) if compute_intersection else None
        mapping_alignment = np.zeros((Htot, Htot), dtype=np.float32) if compute_mapping else None

        # 1) Precompute all token sets and mapping pairs
        prep_pbar = tqdm(total=Htot, desc="Precomputing tokens and mappings", leave=False)
        

        top_input_tokens_mapping = np.zeros((Htot, n_input_tokens_mapping), dtype=np.int32) if compute_mapping else None

        # Token caches - convert to numpy arrays for vectorization
        top_in_tokens = np.zeros((Htot, n_input_tokens), dtype=np.int32) if compute_intersection else None
        top_other_tokens = np.zeros((Htot, n_other_tokens), dtype=np.int32) if compute_intersection else None
        all_pairs = {} if compute_mapping else None  # h_in -> list of (src_tok, tgt_tok)
        
        for layer in range(L):
            for head in range(H):
                h = layer * H + head

                # Get tokens for the metrics that need to be computed
                # NEW: always load (or build) the per-head cache once
                cache = _load_or_build_head_cache(self.config.output_dir, self.config.model_name,
                          self.maps, layer, head, apply_first_mlp)
                cached_tokens = cache["tokens"]  # (1000,)
                cached_map10 = cache["map10"]  # (1000,10)

                # (a) For intersection: slice from cached_tokens
                if compute_intersection:
                    # rename-friendly arrays you created earlier
                    top_in_tokens[h] = cached_tokens[:n_input_tokens]
                    top_other_tokens[h] = cached_tokens[:n_other_tokens]

                # (b) For mapping: slice tokens + map10
                if compute_mapping:
                    # source tokens for mapping metric
                    chosen_src = cached_tokens[:n_input_tokens_mapping]
                    top_input_tokens_mapping[h] = chosen_src

                    # Build (src, tgt) pairs using cached map10, sliced to k_input_tokens_mapping
                    pairs = []
                    # We need to align chosen_src indices with cached_tokens
                    src_index = {tok: idx for idx, tok in enumerate(cached_tokens.tolist())}
                    for src_tok in chosen_src.tolist():
                        i = src_index[src_tok]
                        tgt_row = cached_map10[i, :k_input_tokens_mapping]
                        pairs.extend((int(src_tok), int(t)) for t in tgt_row.tolist())
                    all_pairs[h] = pairs

                prep_pbar.update(1)
        prep_pbar.close()

        # 2) Vectorized token intersection computation
        if compute_intersection:
            intersection_pbar = tqdm(total=Htot, desc="Computing token intersections", leave=False)
            
            # Create boolean matrices for fast intersection
            vocab_size = max(np.max(top_in_tokens), np.max(top_other_tokens)) + 1
            top_in_bool = np.zeros((Htot, vocab_size), dtype=bool)
            top_other_bool = np.zeros((Htot, vocab_size), dtype=bool)

            for h in range(Htot):
                top_in_bool[h, top_in_tokens[h]] = True
                top_other_bool[h, top_other_tokens[h]] = True
                intersection_pbar.update(1)
            intersection_pbar.close()
            
            # Vectorized intersection computation
            intersection_pbar = tqdm(total=Htot, desc="Computing intersection matrix", leave=False)
            for h_in in range(Htot):
                # Broadcast: top100_bool[h_in] & top1000_bool for all h_cur at once
                intersections = np.sum(top_in_bool[h_in] & top_other_bool, axis=1)
                token_intersection[h_in, :] = intersections / float(n_input_tokens)
                intersection_pbar.update(1)
            intersection_pbar.close()

        # 3) Pre-compute all mapping rankings (cache-aware, top-k where k=k_maps_top)
        if compute_mapping:
            # Group requests by CURRENT head to minimize file I/O
            requests_by_head = {}  # (layer_cur, head_cur) -> set(src_tok)
            for h_in in range(Htot):
                pairs = all_pairs[h_in]
                if not pairs:
                    continue
                srcs = {int(s) for (s, _) in pairs}
                for layer_cur in range(L):
                    for head_cur in range(H):
                        requests_by_head.setdefault((layer_cur, head_cur), set()).update(srcs)

            total_keys = sum(len(v) for v in requests_by_head.values())
            mapping_prep_pbar = tqdm(total=total_keys, desc="Ensuring map100 cache + ranking", leave=False)

            mapping_cache = {}
            for (layer_cur, head_cur), src_set in requests_by_head.items():
                # Ensure we have top-k rows for all these source tokens
                rank_dicts = get_rank_dicts_for_sources(
                    self.config.output_dir, self.config.model_name,
                    maps, layer_cur, head_cur, list(src_set),
                    apply_first_mlp=apply_first_mlp,  # only if your helper still expects it
                    k=k_maps_top
                )
                # Store into mapping_cache with 3-key addressing
                for s_tok, rdict in rank_dicts.items():
                    mapping_cache[(layer_cur, head_cur, int(s_tok))] = rdict
                    mapping_prep_pbar.update(1)
            mapping_prep_pbar.close()

            # 4) Vectorized mapping alignment computation
            alignment_pbar = tqdm(total=Htot, desc="Computing mapping alignment", leave=False)
            
            for h_in in range(Htot):
                pairs = all_pairs[h_in]
                
                if not pairs:
                    alignment_pbar.update(1)
                    continue
                    
                # Pre-compute scores for all current heads at once
                h_cur_scores = np.zeros(Htot)
                
                for h_cur in range(Htot):
                    layer_cur, head_cur = h_cur // H, h_cur % H
                    
                    scores = []
                    for src_tok, tgt_tok in pairs:
                        rank_dict = mapping_cache[(layer_cur, head_cur, src_tok)]
                        rank = rank_dict.get(tgt_tok)  # 0-based or None
                        score = min((k_maps_top + k_input_tokens_mapping -1 - rank) / float(k_maps_top),1) if rank is not None else 0.0
                        scores.append(score)
                    
                    h_cur_scores[h_cur] = np.mean(scores)
                
                mapping_alignment[h_in, :] = h_cur_scores
                alignment_pbar.update(1)
            alignment_pbar.close()

        # 4) Save results
        outdir = Path(save_dir or Path(self.config.output_dir) / self.config.model_name / "similarity_results")
        outdir.mkdir(parents=True, exist_ok=True)

        # Define paths for saving data
        paths = {
            "dir": str(outdir),
        }

        # Save and create paths for token_intersection if computed
        # Intersection
        if compute_intersection:
            np.save(outdir / "token_intersection.npy", token_intersection)
            pd.DataFrame(token_intersection).to_csv(outdir / "token_intersection.csv", index=False)
            paths.update({
                "npy_intersection": str(outdir / "token_intersection.npy"),
                "csv_intersection": str(outdir / "token_intersection.csv"),
            })
            logger.info(f"Saved token intersection matrix to {outdir / 'token_intersection.csv'}")

        # Mapping
        if compute_mapping:
            np.save(outdir / "mapping_alignment.npy", mapping_alignment)
            pd.DataFrame(mapping_alignment).to_csv(outdir / "mapping_alignment.csv", index=False)
            paths.update({
                "npy_alignment": str(outdir / "mapping_alignment.npy"),
                "csv_alignment": str(outdir / "mapping_alignment.csv"),
            })
            logger.info(f"Saved mapping alignment matrix to {outdir / 'mapping_alignment.csv'}")

        if compute_intersection:
            nonsym = np.linalg.norm(token_intersection - token_intersection.T, 'fro')
            print(f"Non-symmetry (Frobenius norm) of token intersection: {nonsym:.4f}")

        if compute_mapping:
            nonsym = np.linalg.norm(mapping_alignment - mapping_alignment.T, 'fro')
            print(f"Non-symmetry (Frobenius norm) of mapping alignment: {nonsym:.4f}")

        def _plot(mat: np.ndarray, title: str, fname: str):
            # Compute sizes
            L, H = model.cfg.n_layers, model.cfg.n_heads

            # --- NEW: hide the main diagonal and compute color limits from off-diagonal entries ---
            m = mat.copy()
            np.fill_diagonal(m, np.nan)  # remove diagonal from the visualization
            vmin = np.nanmin(m)  # scale from off-diagonal only
            vmax = np.nanmax(m)

            plt.figure(figsize=(8, 7))
            # im = plt.imshow(m, aspect='auto', vmin=vmin, vmax=vmax)
            im = plt.imshow(m, aspect='auto', vmin=vmin, vmax=vmax, cmap="plasma")

            plt.title(title)
            plt.xlabel("CURRENT head (flattened)")
            plt.ylabel("INPUT head (flattened)")
            plt.colorbar(im)

            # Thin grid lines separating layers
            for g in range(1, L):
                pos = g * H - 0.5
                plt.axhline(pos, linewidth=0.5, color='r', alpha=0.4)
                plt.axvline(pos, linewidth=0.5, color='r', alpha=0.4)

            plt.tight_layout()
            # --- CHANGED: save as PDF instead of PNG ---
            plt.savefig(outdir / fname)
            plt.close()

        # Plot only the matrices that were actually computed
        if compute_intersection and token_intersection is not None:
            _plot(token_intersection,
                  f"Token Intersection (|Top-{n_input_tokens} ∩ Top-{n_other_tokens}| / {n_input_tokens})",
                  "token_intersection.pdf")

        if compute_mapping and mapping_alignment is not None:
            _plot(mapping_alignment,
                  f"Mapping Alignment (mean over {n_input_tokens_mapping}×{k_input_tokens_mapping} pairs; top-{k_maps_top} ranks)",
                  "mapping_alignment.pdf")

        # Prepare return dictionary
        result = {
            "meta": {
                "n_layers": L,
                "n_heads_per_layer": H,
                "flatten_rule": "h = layer*n_heads + head",
                "n_input_tokens": n_input_tokens,
                "n_other_tokens": n_other_tokens,
                "k_maps_top": k_maps_top,
                "apply_first_mlp": apply_first_mlp,
                "output_metrics": output_metrics,
                "paths": paths,
            },
        }
        
        # Add computed metrics to the result
        if compute_intersection:
            result["token_intersection"] = token_intersection
        if compute_mapping:
            result["mapping_alignment"] = mapping_alignment
            
        return result


def run_full_analysis_one_head(config, layer, head):
    """Example usage of the attention head analysis pipeline"""

    # Initialize analyzer
    analyzer = AttentionHeadAnalyzer(config)

    # Example 1: Analyze a specific head
    salient_tokens, salient_mappings = analyzer.extract_head_mappings(layer, head, save=False)

    print(f"Head {layer}.{head} mappings:")
    table = list(zip(salient_tokens, [", ".join(m) for m in salient_mappings]))
    print(tabulate(table, headers=["Token", "Mappings"], tablefmt="plain"))

    # Example 2: Generate dataset
    description, dataset = analyzer.generate_dataset(salient_tokens, salient_mappings, layer, head, save=False)
    print(f"\nDescription: {json.dumps(description, indent=2)}")
    print(f"\nDataset: {json.dumps(dataset, indent=2)}")

    # Example 3: Score against target function
    target_dataset = [["will", "tomorrow"], ["was", "yesterday"], ["is", "now"]]
    score = analyzer.score_head_function(layer, head, target_dataset)
    print(f"\nScore for temporal function: {score:.3f}")

    # Example 4: Find best heads for a function
    best_heads = analyzer.find_best_heads_for_function(target_dataset, top_k=5)
    print(f"\nBest heads for temporal function:")
    for head_key, score in best_heads:
        print(f"  {head_key}: {score:.3f}")



def main():

    # Configuration
    config = HeadAnalysisConfig(
        model_name="gpt2",
        use_gpu=True,
        output_dir="output",
        head_mappings_dir="head_mappings"
    )

    analyzer = AttentionHeadAnalyzer(config)

    # Build and save both matrices (default behavior)
    results = analyzer.build_head_similarity_matrices(
        
        apply_first_mlp=True,  # same default you used elsewhere
        n_input_tokens=200,
        n_other_tokens=200,
        n_input_tokens_mapping=100,
        k_input_tokens_mapping=10,
        k_maps_top=100,
        # save_dir=os.path.join("output", config.model_name),  # defaults to output/<model_name>
        # output_metrics="intersection",  # Compute both metrics (default)
        #     output_metrics: Optional[str] = None,  #
    )
    print("Saved both matrices to:", results["meta"]["paths"]["dir"])

    # analyzer.extract_all_head_mappings()

    # layer, head = 22, 4
    # run_full_analysis_one_head(config, layer, head)


if __name__ == "__main__":
    main()
