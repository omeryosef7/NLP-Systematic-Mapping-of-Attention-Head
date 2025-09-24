import os
import json
import csv
import random
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Any
from collections import Counter

try:
    from pipeline_utils import GeminiSession  # as provided by the user
except Exception:
    GeminiSession = None  # type: ignore

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# -------------------------------------------------------------
# Helpers
# -------------------------------------------------------------
def visible_token(tok: str) -> str:
    """Render control chars visibly, e.g. NUL -> '\\x00'."""
    if tok is None:
        return ""
    out = []
    for ch in tok:
        c = ord(ch)
        if c < 32 or c == 127:  # ASCII controls + DEL
            out.append(f"\\x{c:02x}")
        else:
            out.append(ch)
    return "".join(out)


def _ensure_csv_with_header(csv_path: Path, header: List[str]) -> None:
    _ensure_dir(csv_path.parent)
    if not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=header,
                quoting=csv.QUOTE_ALL,      # was QUOTE_MINIMAL
                quotechar='"',
                doublequote=True,
                lineterminator="\n",
            )
            writer.writeheader()


def collect_gaps(models: List[str], overlaps: List[str], thrs: List[str]):
    """
    Return a dict gaps[(model, slug)][name] = {
        'missing_file': bool,
        'missing_clusters': set[str],
        'expected': set[str],
        'csv_path': Path,
        'matrix_a': Path,
        'matrix_b': Path,
    }
    where name in {'salient_concepts','salient_datasets','mapping_functions','mappings_datasets'}
    """
    gaps = {}
    for model_name in models:
        for overlap in overlaps:
            for thr in thrs:
                slug = f"threshold__overlap_{overlap}__thr_{thr}"
                base = Path(f"output/{model_name}/gemini_sessions")
                files = {
                    "salient_concepts":   base / "salient_concepts"   / f"{slug}.csv",
                    "salient_datasets":   base / "salient_datasets"   / f"{slug}.csv",
                    "mapping_functions":  base / "mapping_functions"  / f"{slug}.csv",
                    "mappings_datasets":  base / "mappings_datasets"  / f"{slug}.csv",
                }
                matrix_a = Path(f"output/{model_name}/cluster_results/{slug}/matrix_a_clusters_dataset_patterns.json")
                matrix_b = Path(f"output/{model_name}/cluster_results/{slug}/matrix_b_clusters_dataset_patterns.json")
                exp_a = _collect_cluster_ids_from_json(matrix_a, ["common_sources"]) if matrix_a.exists() else set()
                exp_b = _collect_cluster_ids_from_json(matrix_b, ["common_pairs_ids","common_pairs"]) if matrix_b.exists() else set()
                expect = {
                    "salient_concepts":  exp_a,
                    "salient_datasets":  exp_a,
                    "mapping_functions": exp_b,
                    "mappings_datasets": exp_b,
                }

                key = (model_name, slug)
                gaps[key] = {}
                for name, csv_p in files.items():
                    want = expect[name]
                    if not csv_p.exists():
                        gaps[key][name] = {
                            "missing_file": True,
                            "missing_clusters": set(want),  # everything missing
                            "expected": set(want),
                            "csv_path": csv_p,
                            "matrix_a": matrix_a,
                            "matrix_b": matrix_b,
                        }
                    else:
                        have = _read_csv_cluster_ids(csv_p)
                        gaps[key][name] = {
                            "missing_file": False,
                            "missing_clusters": set(want - have),
                            "expected": set(want),
                            "csv_path": csv_p,
                            "matrix_a": matrix_a,
                            "matrix_b": matrix_b,
                        }
    return gaps

def _collect_cluster_ids_from_json(json_path: Path, fields: List[str]) -> set[str]:
    data = GeminiClusterSessions._load_json(json_path)  # staticmethod, safe to call
    ids: set[str] = set()
    # reuse your nested-shape logic
    for field in fields:
        for cid, cinfo in _iter_clusters_with_field(data, field=field):
            ids.add(str(cid))
    return ids

def _read_csv_cluster_ids(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return { (row.get("cluster_id") or "").strip() for row in reader if (row.get("cluster_id") or "").strip() }

def _read_csv_cluster_stats(csv_path: Path) -> tuple[set[str], dict[str, int]]:
    """
    Returns (have_ids, duplicates_dict) where duplicates_dict maps cluster_id -> count (>1 only).
    """
    if not csv_path.exists():
        return set(), {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        ids = [(row.get("cluster_id") or "").strip() for row in reader]
    counts = Counter([cid for cid in ids if cid])
    dups = {cid: cnt for cid, cnt in counts.items() if cnt > 1}
    return set(counts.keys()), dups


def verify_gemini_session_outputs(models: List[str], overlaps: List[str], thrs: List[str]) -> None:
    missing_files: list[str] = []
    missing_clusters: list[str] = []
    extra_clusters: list[str] = []
    duplicate_clusters: list[str] = []

    for model_name in models:
        for overlap in overlaps:
            for thr in thrs:
                slug = f"threshold__overlap_{overlap}__thr_{thr}"

                matrix_a = Path(f"output/{model_name}/cluster_results/{slug}/matrix_a_clusters_dataset_patterns.json")
                matrix_b = Path(f"output/{model_name}/cluster_results/{slug}/matrix_b_clusters_dataset_patterns.json")
                exp_a = _collect_cluster_ids_from_json(matrix_a, ["common_sources"]) if matrix_a.exists() else set()
                exp_b = _collect_cluster_ids_from_json(matrix_b, ["common_pairs_ids", "common_pairs"]) if matrix_b.exists() else set()

                base = Path(f"output/{model_name}/gemini_sessions")
                files = {
                    "salient_concepts":   base / "salient_concepts"   / f"{slug}.csv",
                    "salient_datasets":   base / "salient_datasets"   / f"{slug}.csv",
                    "mapping_functions":  base / "mapping_functions"  / f"{slug}.csv",
                    "mappings_datasets":  base / "mappings_datasets"  / f"{slug}.csv",
                }
                expectations = {
                    "salient_concepts":  exp_a,
                    "salient_datasets":  exp_a,
                    "mapping_functions": exp_b,
                    "mappings_datasets": exp_b,
                }

                for name, path in files.items():
                    if not path.exists():
                        missing_files.append(f"{model_name} | {slug} | {name}: {path}")
                        continue

                    have, dups = _read_csv_cluster_stats(path)
                    want = expectations[name]

                    miss = sorted(want - have)
                    extra = sorted(have - want)
                    if miss:
                        missing_clusters.append(f"{model_name} | {slug} | {name}: missing {len(miss)} -> {miss[:10]}{' ...' if len(miss)>10 else ''}")
                    if extra:
                        extra_clusters.append(f"{model_name} | {slug} | {name}: extra {len(extra)} -> {extra[:10]}{' ...' if len(extra)>10 else ''}")
                    if dups:
                        dup_rows = sum(cnt - 1 for cnt in dups.values())  # number of extra rows beyond 1 per id
                        preview = sorted(dups.items())[:10]
                        preview_str = ", ".join([f"{cid}×{cnt}" for cid, cnt in preview])
                        duplicate_clusters.append(f"{model_name} | {slug} | {name}: duplicates {dup_rows} rows across {len(dups)} clusters -> {preview_str}{' ...' if len(dups)>10 else ''}")

    print("\n=== VERIFY GEMINI SESSION OUTPUTS ===")
    print(f"Missing files: {len(missing_files)}")
    for line in missing_files:
        print("  -", line)

    print(f"\nCSV cluster mismatches (missing): {len(missing_clusters)}")
    for line in missing_clusters:
        print("  -", line)

    print(f"\nCSV cluster mismatches (extra): {len(extra_clusters)}")
    for line in extra_clusters:
        print("  -", line)

    print(f"\nCSV duplicate rows (cluster_id appearing >1 time): {len(duplicate_clusters)}")
    for line in duplicate_clusters:
        print("  -", line)



def _iter_clusters_with_any_field(data: Dict[str, Any], fields: List[str]):
    seen = set()
    for field in fields:
        for cid, cinfo in _iter_clusters_with_field(data, field=field):
            if cid in seen:
                continue
            seen.add(cid)
            yield cid, cinfo

def _parse_answer_and_conf_from_text(txt: str, field: str) -> tuple[Optional[str], Optional[int]]:
    """Extract (field, confidence) from a Gemini JSON reply. Works if the JSON is wrapped in text/code fences too."""
    try:
        obj = json.loads(txt)
    except Exception:
        start, end = txt.find("{"), txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                obj = json.loads(txt[start:end + 1])
            except Exception:
                return None, None
        else:
            return None, None
    if not isinstance(obj, dict):
        return None, None
    val = obj.get(field)
    if not isinstance(val, str):
        val = None
    else:
        val = val.strip()
    conf = obj.get("confidence")
    try:
        conf_int = int(conf)
    except Exception:
        conf_int = None
    return val, conf_int


def _iter_clusters_with_field(data: Dict[str, Any], field: str):
    """
    Yield (cluster_id, cluster_info) for every dict that contains `field`.
    Supports two shapes:
      A) { "<id>": { field: ... }, ... }
      B) { "<section>": { "<id>": { field: ... }, ... }, ... }
    """
    for k, v in data.items():
        if isinstance(v, dict) and field in v:
            # Shape A
            yield str(k), v
        elif isinstance(v, dict):
            # Maybe shape B
            for sk, sv in v.items():
                if isinstance(sv, dict) and field in sv:
                    # Compose a stable id that includes the section
                    yield f"{k}/{sk}", sv


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _write_row_with_header(csv_path: Path, header: List[str], row: Dict[str, Any]) -> None:
    """Append a row to CSV, writing header if file does not exist."""
    _ensure_dir(csv_path.parent)
    file_exists = csv_path.exists()
    safe_row = {k: ("" if v is None else v) for k, v in row.items()}
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=header,
            quoting=csv.QUOTE_ALL,        # was QUOTE_MINIMAL
            quotechar='"',
            doublequote=True,
            lineterminator="\n",
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(safe_row)

def _infer_model_name_from_path(json_path: Path) -> Optional[str]:
    parts = list(json_path.parts)
    if "output" in parts:
        i = parts.index("output")
        if i + 1 < len(parts):
            return parts[i + 1]
    return None


def _parse_common_pairs_key(k: str) -> Tuple[str, str]:
    if "->" not in k:
        return (k, "")
    src, tgt = k.split("->", 1)
    return src, tgt


def _default_decoder(x: str) -> str:
    return x


def _shuffle_inplace(xs: List[Any], seed: Optional[int] = None) -> None:
    rng = random.Random(seed)
    rng.shuffle(xs)


def _is_unused(tok: str) -> bool:
    return tok.startswith("<unused") and tok.endswith(">")


# -------------------------------------------------------------
# Core class
# -------------------------------------------------------------

class GeminiClusterSessions:
    """
    Utilities to run Gemini sessions over cluster result JSONs and save outputs to CSVs.

    Parameters
    ----------
    model_name: str
    cluster_params_slug: str
    output_root: str | Path
    session: GeminiSession
    token_decoder: Callable[[str], str]
    strict: bool
    stateless: bool
    """

    def __init__(
            self,
            model_name: Optional[str],
            cluster_params_slug: str,
            session: "GeminiSession",
            output_root: Path | str = "output",
            token_decoder: Optional[Callable[[str], str]] = None,
            strict: bool = True,
            stateless: bool = True,
    ) -> None:
        self.model_name = model_name
        self.cluster_params_slug = cluster_params_slug
        self.session = session
        self.output_root = Path(output_root)
        self.decode_token: Callable[[str], str] = token_decoder or _default_decoder
        self.strict = strict
        self.stateless = stateless

    # --------------------------- Paths ---------------------------

    def _sessions_dir(self, subdir: str) -> Path:
        if self.model_name is None:
            raise ValueError("model_name is not set. Provide it in ctor or call methods that infer it.")
        return self.output_root / self.model_name / "gemini_sessions" / subdir

    def _csv_path(self, subdir: str) -> Path:
        return self._sessions_dir(subdir) / f"{self.cluster_params_slug}.csv"

    # --------------------------- Prompts ---------------------------

    @staticmethod
    def _prompt_concept_from_tokens(tokens: List[str]) -> str:
        return (
                "You are given a list of words. Each item must be a SINGLE word.\n"
                "Task: propose ONE concise concept (1-6 words) that best describes the shared theme across\n"
                "MOST of these words, ignoring obvious noise/outliers.\n\n"
                "Words (random order):\n- "
                + "\n- ".join(tokens)
                + "\n\n"
                  "Respond in STRICT JSON: {\"concept\": string, \"confidence\": integer 0-100}.\n"
                  "No extra text."
        )

    @staticmethod
    def _prompt_function_from_pairs(pairs: List[Tuple[str, str]]) -> str:
        pairs_str = [f"{s} -> {t}" for s, t in pairs]
        return (
                "You are given mapping EXAMPLES (source -> target). Each side must be a SINGLE word.\n"
                "Task: describe in ONE short phrase what function these mappings perform (e.g., pluralization, possessive suffix, transliteration, prefix removal, from country name to its capital city).\n"
                "Ignore occasional noisy pairs.\n\n"
                "Mappings (random order):\n- "
                + "\n- ".join(pairs_str)
                + "\n\n"
                  "Respond in STRICT JSON: {\"function\": string, \"confidence\": integer 0-100}.\n"
                  "No extra text."
        )

    @staticmethod
    def _prompt_tokens_from_concept(concept_description: str, m: int) -> str:
        return (
            "Given the concept description, generate DISTINCT example items that are SINGLE words/numbers.\n"
            "Avoid duplicates and keep them diverse.\n\n"
            f"Concept: {concept_description}\n"
            f"Quantity: {m}\n\n"
            "Respond in STRICT JSON with a single key: {\"tokens\": [string, ...]} with exactly the requested count.\n"
            "No extra text."
        )

    @staticmethod
    def _prompt_pairs_from_function(function_description: str, x: int) -> str:
        return (
            "Given a function description, produce DISTINCT source->target PAIRS of SINGLE words/numbers.\n"
            "Avoid duplicates; ensure variety of examples consistent with the function.\n\n"
            f"Function: {function_description}\n"
            f"Quantity: {x}\n\n"
            "Respond in STRICT JSON with a single key: {\"pairs\": [[src, tgt], ...]} with exactly the requested count.\n"
            "No extra text."
        )

    # --------------------------- JSON IO ---------------------------

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _dump_json(data: Dict[str, Any], path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        tmp.replace(path)

    # --------------------------- Core methods ---------------------------

    def _send(self, prompt: str) -> str:
        if self.stateless and hasattr(self.session, "model"):
            self.session.chat = self.session.model.start_chat(history=[])
        out = self.session.send_message(prompt)
        if out is None:
            raise SystemExit("Gemini call failed (likely quota/rate limit). Stopping run.")
        return out

    def describe_salient_concepts(
            self,
            clusters_json_path: Path | str,
            n: int,
            random_seed: Optional[int] = None,
            update_json_in_place: bool = True,
            only_clusters: Optional[set[str]] = None,
    ) -> None:
        json_path = Path(clusters_json_path)
        data = self._load_json(json_path)

        if self.model_name is None:
            self.model_name = _infer_model_name_from_path(json_path)
            if self.model_name is None:
                raise ValueError("Could not infer model_name from path.")

        csv_path = self._csv_path("salient_concepts")
        header = ["cluster_id", "input_tokens", "concept", "confidence"]
        _ensure_csv_with_header(csv_path, header)
        existing_ids = _read_csv_cluster_ids(csv_path)

        for cid, cinfo in _iter_clusters_with_field(data, field="common_sources"):

            if only_clusters is not None and cid not in only_clusters:
                continue

            if cid in existing_ids:  # ensure no duplicate rows
                continue

            common_sources: Dict[str, int] = cinfo.get("common_sources", {})
            # filter unused
            common_sources = {t: c for t, c in common_sources.items() if not _is_unused(str(t))}
            if len(common_sources) < n:
                msg = f"Cluster {cid}: requested {n} tokens but only {len(common_sources)} available."
                if self.strict:
                    raise ValueError(msg)
                logger.warning(msg)
                continue

            top_ids = sorted(common_sources.items(), key=lambda kv: kv[1], reverse=True)[:n]
            tok_ids = [tid for tid, _ in top_ids]
            decoded = [self.decode_token(str(t)) for t in tok_ids]  # raw tokens (keep for logic if needed)
            display = [visible_token(t) for t in decoded]  # safe for prompt/CSV
            _shuffle_inplace(display, seed=random_seed)

            prompt = self._prompt_concept_from_tokens(display)
            resp = self._send(prompt)
            concept, conf = _parse_answer_and_conf_from_text(resp or "", field="concept")

            row = {
                "cluster_id": cid,
                "input_tokens": " | ".join(t.replace("\n", " ") for t in display),
                "concept": (concept or "").replace("\n", " "),
                "confidence": conf if isinstance(conf, int) else "",
            }

            _write_row_with_header(csv_path, header, row)

            if update_json_in_place and concept:
                cinfo["concept"] = concept

        if update_json_in_place:
            self._dump_json(data, json_path)

    def describe_mapping_functions(
            self,
            clusters_json_path: Path | str,
            k: int,
            random_seed: Optional[int] = None,
            update_json_in_place: bool = True,
            only_clusters: Optional[set[str]] = None,
    ) -> None:
        json_path = Path(clusters_json_path)
        data = self._load_json(json_path)

        if self.model_name is None:
            self.model_name = _infer_model_name_from_path(json_path)
            if self.model_name is None:
                raise ValueError("Could not infer model_name from path.")

        csv_path = self._csv_path("mapping_functions")
        header = ["cluster_id", "input_mappings", "function", "confidence"]
        _ensure_csv_with_header(csv_path, header)
        existing_ids = _read_csv_cluster_ids(csv_path)

        for cid, cinfo in _iter_clusters_with_any_field(data, ["common_pairs_ids", "common_pairs"]):

            if only_clusters is not None and cid not in only_clusters:
                continue

            if cid in existing_ids:  # ensure no duplicate rows
                continue

            common_pairs_ids: Dict[str, int] = (
                    cinfo.get("common_pairs_ids")
                    or cinfo.get("common_pairs")
                    or {}
            )
            # filter out pairs with <unused..>
            filtered_pairs = {}
            for key, count in common_pairs_ids.items():
                s, t = _parse_common_pairs_key(key)
                if _is_unused(str(s)) or _is_unused(str(t)):
                    continue
                filtered_pairs[key] = count

            if len(filtered_pairs) < k:
                msg = f"Cluster {cid}: requested {k} pairs but only {len(filtered_pairs)} available."
                if self.strict:
                    raise ValueError(msg)
                logger.warning(msg)
                continue

            # trust the JSON order we saved
            rank_order_keys = []
            if "common_pairs" in cinfo and isinstance(cinfo["common_pairs"], dict):
                # json.load preserves insertion order in Py3.7+, so this is our rank order
                rank_order_keys = list(cinfo["common_pairs"].keys())
            rank_pos = {k: i for i, k in enumerate(rank_order_keys)}

            # sort: primary = count (desc), secondary = better rank (smaller index)
            pairs_list = [(k, v) for k, v in filtered_pairs.items()]
            pairs_list.sort(key=lambda kv: (-kv[1], rank_pos.get(kv[0], 10 ** 9)))

            top_pairs = pairs_list[:k]

            pairs_text = []
            for pair_key, _ in top_pairs:
                s, t = _parse_common_pairs_key(pair_key)
                s_dec = self.decode_token(str(s))
                t_dec = self.decode_token(str(t))
                pairs_text.append((s_dec, t_dec))  # raw (keep if you ever need)
            pairs_display = [(visible_token(s), visible_token(t)) for s, t in pairs_text]
            _shuffle_inplace(pairs_display, seed=random_seed)

            prompt = self._prompt_function_from_pairs(pairs_display)
            resp = self._send(prompt)
            func, conf = _parse_answer_and_conf_from_text(resp or "", field="function")

            row = {
                "cluster_id": cid,
                "input_mappings": " | ".join(
                    "{}->{}".format(s.replace("\n", " "), t.replace("\n", " ")) for s, t in pairs_display),
                "function": (func or "").replace("\n", " "),
                "confidence": conf if isinstance(conf, int) else "",
            }

            _write_row_with_header(csv_path, header, row)

            if update_json_in_place and func:
                cinfo["function"] = func

        if update_json_in_place:
            self._dump_json(data, json_path)

    def synthesize_tokens_from_concept(
            self,
            concept_description: str,
            m: int,
            cluster_id: str | int | None = None,
    ) -> List[str]:
        if self.model_name is None:
            raise ValueError("model_name must be set for output paths.")

        prompt = self._prompt_tokens_from_concept(concept_description, m)
        resp = self._send(prompt)

        tokens = []
        if resp:
            parsed = self._safe_json_parse(resp)
            if isinstance(parsed, dict) and isinstance(parsed.get("tokens"), list):
                tokens = [str(x) for x in parsed["tokens"]]

        csv_path = self._csv_path("salient_datasets")
        header = ["cluster_id", "input_concept", "tokens"]

        _ensure_csv_with_header(csv_path, header)
        if str(cluster_id) in _read_csv_cluster_ids(csv_path):  # skip duplicates
            return tokens

        row = {
            "cluster_id": str(cluster_id) if cluster_id is not None else "",
            "input_concept": concept_description,
            # store the array itself (as JSON) — NOT {"tokens": ...}
            "tokens": json.dumps(tokens, ensure_ascii=False),
        }
        _write_row_with_header(csv_path, header, row)
        return tokens

    def synthesize_pairs_from_function(
            self,
            function_description: str,
            x: int,
            cluster_id: str | int | None = None,
    ) -> List[Tuple[str, str]]:
        if self.model_name is None:
            raise ValueError("model_name must be set for output paths.")

        prompt = self._prompt_pairs_from_function(function_description, x)
        resp = self._send(prompt)

        pairs: List[Tuple[str, str]] = []
        if resp:
            parsed = self._safe_json_parse(resp)
            arr = parsed.get("pairs") if isinstance(parsed, dict) else None
            if isinstance(arr, list):
                for item in arr:
                    if (
                            isinstance(item, (list, tuple))
                            and len(item) == 2
                            and all(isinstance(z, str) for z in item)
                    ):
                        pairs.append((item[0], item[1]))

        csv_path = self._csv_path("mappings_datasets")
        # SAVE AS A LIST like salient_datasets does
        header = ["cluster_id", "input_function", "pairs"]

        _ensure_csv_with_header(csv_path, header)
        if str(cluster_id) in _read_csv_cluster_ids(csv_path):  # skip duplicates
            return pairs

        row = {
            "cluster_id": str(cluster_id) if cluster_id is not None else "",
            "input_function": function_description.replace("\n", " "),
            # store just the array, serialized (no wrapper object)
            "pairs": json.dumps(pairs, ensure_ascii=False),
        }
        _write_row_with_header(csv_path, header, row)
        return pairs

    @staticmethod
    def _safe_json_parse(txt: str) -> Dict[str, Any]:
        try:
            return json.loads(txt)
        except Exception:
            start = txt.find("{")
            end = txt.rfind("}")
            if start != -1 and end != -1 and end > start:
                snippet = txt[start: end + 1]
                try:
                    return json.loads(snippet)
                except Exception:
                    return {}
            return {}

    def _extract_field_from_json(self, txt: str, key: str) -> Optional[str]:
        parsed = self._safe_json_parse(txt)
        val = parsed.get(key) if isinstance(parsed, dict) else None
        if isinstance(val, str):
            clean = val.strip()
            if clean and clean.lower() not in {"unclear", "unknown", "n/a"}:
                return clean
        return None


def read_concepts_from_csv(csv_path: Path) -> Dict[str, str]:
    """Read concept descriptions per cluster_id from salient_concepts CSV.
    Prefers 'concept' column; falls back to parsing gemini_answer_json if present (back-compat).
    """
    concepts: Dict[str, str] = {}
    if not csv_path.exists():
        logger.warning(f"Concepts CSV not found: {csv_path}")
        return concepts
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("cluster_id", "")
            concept = (row.get("concept") or "").strip()
            if concept:
                concepts[cid] = concept
                continue
            ans = row.get("gemini_answer_json", "")
            try:
                parsed = json.loads(ans)
                if isinstance(parsed, dict) and isinstance(parsed.get("concept"), str):
                    concepts[cid] = parsed["concept"].strip()
            except Exception:
                continue
    return concepts


def read_functions_from_csv(csv_path: Path) -> Dict[str, str]:
    """Read function descriptions per cluster_id from mapping_functions CSV.
    Prefers 'function' column; falls back to parsing gemini_answer_json if present (back-compat).
    """
    functions: Dict[str, str] = {}
    if not csv_path.exists():
        logger.warning(f"Functions CSV not found: {csv_path}")
        return functions
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("cluster_id", "")
            func = (row.get("function") or "").strip()
            if func:
                functions[cid] = func
                continue
            ans = row.get("gemini_answer_json", "")
            try:
                parsed = json.loads(ans)
                if isinstance(parsed, dict) and isinstance(parsed.get("function"), str):
                    functions[cid] = parsed["function"].strip()
            except Exception:
                continue
    return functions


# -------------------------------------------------------------
# Example main usage
# -------------------------------------------------------------
if __name__ == "__main__":

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key is None:
        raise RuntimeError("Please set GEMINI_API_KEY in your environment.")
    gs = GeminiSession(api_key=api_key, model_name="gemini-2.5-flash")

    MODELS = ["gemma2", "gpt2", "gpt2-xl"] #
    OVERLAP = ["true", "false"]
    THRS = ["0.50", "0.35", "0.25"]

    # 1) Verify first (prints a summary)
    verify_gemini_session_outputs(models=MODELS, overlaps=OVERLAP, thrs=THRS)

    # 2) Collect gaps to fill
    gaps = collect_gaps(models=MODELS, overlaps=OVERLAP, thrs=THRS)

    # 3) Fill missing files/rows
    for (model_name, slug), info in gaps.items():
        runner = GeminiClusterSessions(
            model_name=model_name,
            cluster_params_slug=slug,
            session=gs,
            strict=False,
            stateless=True,
        )
        matrix_a = info["salient_concepts"]["matrix_a"]
        matrix_b = info["mapping_functions"]["matrix_b"]

        # 3a) Concepts (Matrix-A)
        g_sc = info["salient_concepts"]
        if matrix_a.exists() and (g_sc["missing_file"] or g_sc["missing_clusters"]):
            need = g_sc["expected"] if g_sc["missing_file"] else g_sc["missing_clusters"]
            try:
                runner.describe_salient_concepts(matrix_a, n=30, only_clusters=set(need))
                print(f"[filled] salient_concepts for {model_name} | {slug}: +{len(need)}")
            except Exception as e:
                logger.error(f"fill salient_concepts failed: {e}")

        # 3b) Mapping functions (Matrix-B)
        g_mf = info["mapping_functions"]
        if matrix_b.exists() and (g_mf["missing_file"] or g_mf["missing_clusters"]):
            need = g_mf["expected"] if g_mf["missing_file"] else g_mf["missing_clusters"]
            try:
                runner.describe_mapping_functions(matrix_b, k=30, only_clusters=set(need))
                print(f"[filled] mapping_functions for {model_name} | {slug}: +{len(need)}")
            except Exception as e:
                logger.error(f"fill mapping_functions failed: {e}")

        # 3c) Salient datasets (needs concepts)
        concepts_csv = runner._csv_path("salient_concepts")
        concepts_map = read_concepts_from_csv(concepts_csv) if concepts_csv.exists() else {}
        sd_csv = runner._csv_path("salient_datasets")
        sd_have = _read_csv_cluster_ids(sd_csv) if sd_csv.exists() else set()
        g_sd = info["salient_datasets"]
        if g_sd["expected"]:  # only if matrix_a existed
            need_ids = g_sd["expected"] if g_sd["missing_file"] else g_sd["missing_clusters"]
            # also make sure we actually have a concept for each id
            need_ids = [cid for cid in need_ids if cid in concepts_map and cid not in sd_have]
            for cid in need_ids:
                try:
                    runner.synthesize_tokens_from_concept(concepts_map[cid], m=50, cluster_id=cid)
                except Exception as e:
                    logger.error(f"synthesize tokens failed for {model_name} | {slug} | {cid}: {e}")
            if need_ids:
                print(f"[filled] salient_datasets for {model_name} | {slug}: +{len(need_ids)}")

        # 3d) Mappings datasets (needs functions)
        functions_csv = runner._csv_path("mapping_functions")
        functions_map = read_functions_from_csv(functions_csv) if functions_csv.exists() else {}
        md_csv = runner._csv_path("mappings_datasets")
        md_have = _read_csv_cluster_ids(md_csv) if md_csv.exists() else set()
        g_md = info["mappings_datasets"]
        if g_md["expected"]:  # only if matrix_b existed
            need_ids = g_md["expected"] if g_md["missing_file"] else g_md["missing_clusters"]
            need_ids = [cid for cid in need_ids if cid in functions_map and cid not in md_have]
            for cid in need_ids:
                try:
                    runner.synthesize_pairs_from_function(functions_map[cid], x=50, cluster_id=cid)
                except Exception as e:
                    logger.error(f"synthesize pairs failed for {model_name} | {slug} | {cid}: {e}")
            if need_ids:
                print(f"[filled] mappings_datasets for {model_name} | {slug}: +{len(need_ids)}")

    # 4) Re-verify and print final summary
    print("\n--- Re-verify after fill ---")
    verify_gemini_session_outputs(models=MODELS, overlaps=OVERLAP, thrs=THRS)

    ############################################################################################################################
    # cluster_params = "threshold__overlap_true__thr_0.50"
    # model_name = "gpt2-xl"
    #
    # runner = GeminiClusterSessions(
    #     model_name=model_name,
    #     cluster_params_slug=cluster_params,
    #     session=gs,
    #     strict=False,
    #     stateless=True,
    # )
    #
    # matrix_a_path = Path(
    #     f"output/{model_name}/cluster_results/{cluster_params}/matrix_a_clusters_dataset_patterns.json")
    # matrix_b_path = Path(
    #     f"output/{model_name}/cluster_results/{cluster_params}/matrix_b_clusters_dataset_patterns.json")
    #
    # # Describe salient concepts from Matrix A
    # runner.describe_salient_concepts(matrix_a_path, n=30)
    # print("Salient concepts CSV written.")
    #
    # # Describe mapping functions from Matrix B
    # runner.describe_mapping_functions(matrix_b_path, k=30)
    # print("Mapping functions CSV written.")
    #
    # # Read concepts back from CSV
    # concepts_csv = runner._csv_path("salient_concepts")
    # print(concepts_csv)
    # concepts = read_concepts_from_csv(concepts_csv)
    #
    # for id, concept in concepts.items():
    #     # Synthesize tokens from a concept description
    #     tokens = runner.synthesize_tokens_from_concept(concept, m=50, cluster_id=id)
    #     print("Generated tokens:", tokens)
    #
    # # Read functions back from CSV
    # functions_csv = runner._csv_path("mapping_functions")
    # functions = read_functions_from_csv(functions_csv)
    #
    # for id, function in functions.items():
    #     # Synthesize pairs from a function description
    #     pairs = runner.synthesize_pairs_from_function(function, x=50, cluster_id=id)
    #     print("Generated pairs:", pairs)
