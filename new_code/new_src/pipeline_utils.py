import csv
from dotenv import load_dotenv
import google.generativeai as genai
import os
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle

logger = logging.getLogger(__name__)
# Load environment variables
load_dotenv()

# Set Gemini API key from environment
gemini_api_key = os.getenv("GEMINI_API_KEY")
if gemini_api_key:
    os.environ["GEMINI_API_KEY"] = gemini_api_key
else:
    logger.warning("GEMINI_API_KEY not found in environment variables")

def save_list_of_lists_to_csv(data, header, filename):
    with open(filename, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        writer.writerows(data)

def save_dict_to_csv(data, filename):
    if not data:
        return
    with open(filename, "w", newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        writer.writeheader()
        writer.writerows(data)

def load_mappings_from_csv(file_path):
    """Load mappings from CSV file and return (tokens, list of mappings)"""
    df = pd.read_csv(file_path)
    tokens = df.iloc[:, 0].tolist()
    mappings = df.iloc[:, 1:].fillna("").values.tolist()
    mappings = [[str(m) for m in row if m != ""] for row in mappings]
    return tokens, mappings

def load_descriptions_from_csv(file_path):
    """
        Load description info from a CSV and return (reasoning, input_strings, observed_pattern),
        each as a list of strings (one item per row).
        """
    df = pd.read_csv(file_path)
    # Normalize column names just in case
    df.columns = [c.strip() for c in df.columns]

    required = ["Reasoning", "Input strings", "Observed pattern"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    reasoning = df["Reasoning"].fillna("").astype(str).tolist()
    input_strings = df["Input strings"].fillna("").astype(str).tolist()
    observed_pattern = df["Observed pattern"].fillna("").astype(str).tolist()

    return reasoning, input_strings, observed_pattern

# ---- Cache helpers ----
def _head_cache_dir(output_dir, model_name) -> Path:
    # output/<model_name>/new_head_mappings/
    d = Path(output_dir) / model_name / "new_head_mappings"
    d.mkdir(parents=True, exist_ok=True)
    return d

def _head_cache_path(output_dir, model_name, layer: int, head: int) -> Path:
    return _head_cache_dir(output_dir, model_name) / f"layer_{layer}_head_{head}.npz"

def _load_or_build_head_cache(output_dir, model_name, maps, layer: int, head: int, apply_first_mlp: bool | None = None):
    """
    Returns:
      {'tokens': (1000,) int32, 'map10': (1000,10) int32}
    NOTE: path ignores apply_first_mlp; the arg is only used if we compute with the model.
    """
    cache_p = _head_cache_path(output_dir, model_name, layer, head)
    if cache_p.exists():
        z = np.load(cache_p, allow_pickle=False)
        return {"tokens": z["tokens"], "map10": z["map10"]}

    # Build once then save (only if maps is provided)
    if maps is None:
        raise FileNotFoundError(f"Missing head cache at {cache_p} and no model/maps to build it.")

    top1000_ids = maps.get_top_token_ids(layer, head, 1000, apply_first_mlp).cpu().numpy().astype(np.int32)
    mapped = np.zeros((top1000_ids.shape[0], 10), dtype=np.int32)
    for i, src_tok in enumerate(top1000_ids.tolist()):
        dst_ids = maps.get_token_mapping_ids(layer, head, int(src_tok), k=10, apply_first_mlp=apply_first_mlp)
        mapped[i, :len(dst_ids)] = dst_ids.cpu().numpy().astype(np.int32)

    np.savez_compressed(cache_p, tokens=top1000_ids, map10=mapped)
    return {"tokens": top1000_ids, "map10": mapped}

# -------- map100 (rank rows) cache --------
def _map100_cache_dir(output_dir: str, model_name: str) -> Path:
    d = Path(output_dir) / model_name / "map100_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _map100_cache_path(output_dir, model_name, layer: int, head: int) -> Path:
    return _map100_cache_dir(output_dir, model_name) / f"layer_{layer}_head_{head}.npz"

def _load_map100_cache(output_dir, model_name, layer: int, head: int):
    """
    Returns (src_ids:int32[M], dst_top100:int32[M,100]); M can be 0.
    """
    p = _map100_cache_path(output_dir, model_name, layer, head)
    if not p.exists():
        return np.empty((0,), dtype=np.int32), np.empty((0, 100), dtype=np.int32)
    with np.load(p, allow_pickle=False, mmap_mode="r") as z:
        return z["src_ids"].astype(np.int32, copy=False), z["dst_top100"].astype(np.int32, copy=False)


def _save_map100_cache_atomic(path: Path, src_ids: np.ndarray, dst_top100: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")  # e.g., ".../layer_0_head_0.npz.tmp"
    with open(tmp, "wb") as f:                    # pass a handle, not a string path
        np.savez_compressed(
            f,
            src_ids=src_ids.astype(np.int32, copy=False),
            dst_top100=dst_top100.astype(np.int32, copy=False),
        )
    os.replace(tmp, path)

def _ensure_map100_rows(output_dir, model_name, maps, layer: int, head: int, src_ids_needed,
                        apply_first_mlp: bool | None = None, k: int = 100):
    """
    Ensure cache has rows for all requested sources. If missing and 'maps' is provided,
    compute once and append. Returns: {src_id: np.ndarray[int32, shape=(k,)]}
    """
    src_ids_needed = np.asarray(list({int(s) for s in src_ids_needed}), dtype=np.int32)
    cache_path = _map100_cache_path(output_dir, model_name, layer, head)
    cur_src_ids, cur_dst100 = _load_map100_cache(output_dir, model_name, layer, head)

    idx = {int(tok): i for i, tok in enumerate(cur_src_ids.tolist())}
    missing = [int(s) for s in src_ids_needed.tolist() if s not in idx]

    if missing and maps is not None:
        print(f"{cache_path.name}: need {len(missing)} rank rows but maps is None → returning cached-only ({len(idx)} rows present).")
        desc = f"Build rank rows k={k} L{layer}H{head}"
        new_rows = []
        with tqdm(total=len(missing), desc=desc, leave=False) as pbar:
            for s in missing:
                dst = maps.get_token_mapping_ids(layer, head, int(s), k=k, apply_first_mlp=apply_first_mlp)
                new_rows.append(dst.cpu().numpy().astype(np.int32))
                pbar.update(1)

        new_src = np.asarray(missing, dtype=np.int32)
        new_dst = np.stack(new_rows, axis=0) if new_rows else np.empty((0, k), dtype=np.int32)

        if cur_src_ids.size == 0:
            cur_src_ids, cur_dst100 = new_src, new_dst
        else:
            cur_src_ids = np.concatenate([cur_src_ids, new_src], axis=0)
            cur_dst100  = np.concatenate([cur_dst100,  new_dst], axis=0)

        _save_map100_cache_atomic(cache_path, cur_src_ids, cur_dst100)
        idx = {int(tok): i for i, tok in enumerate(cur_src_ids.tolist())}

    elif missing:
        print(f"{cache_path.name}: filling {len(missing)} rank rows (k={k})")

    else:
        pass
        # print(f"{cache_path.name}: all {len(src_ids_needed)} rows already cached.")

    out = {}
    for s in src_ids_needed.tolist():
        s = int(s)
        if s in idx:
            out[s] = cur_dst100[idx[s]]
    return out

def get_rank_dicts_for_sources(output_dir, model_name, maps, layer: int, head: int, src_ids,
                               apply_first_mlp: bool | None = None, k: int = 100):
    """
    Return {src_id: {tgt_id: rank}}. Path ignores apply_first_mlp; it’s only used
    if we need to query the model to fill missing rows.
    """
    rows = _ensure_map100_rows(output_dir, model_name, maps, layer, head, src_ids, apply_first_mlp, k=k)
    rank_dicts = {s: {int(tok): i for i, tok in enumerate(row.tolist())} for s, row in rows.items()}
    return rank_dicts


class GeminiSession:
    """Wrapper for Gemini API interactions"""
    def __init__(self, api_key=None, model_name='gemini-2.5-flash'):
        load_dotenv()
        genai.configure(api_key=api_key or os.getenv("GEMINI_API_KEY"))
        self.model = genai.GenerativeModel(model_name)
        self.chat = self.model.start_chat(history=[])
    
    def send_message(self, message):
        """Send a query and return response while maintaining context"""
        try:
            response = self.chat.send_message(message)
            return response.text
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return None
    
    def get_history_length(self):
        """Get number of messages in conversation"""
        return len(self.chat.history)

