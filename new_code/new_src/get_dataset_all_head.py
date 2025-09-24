import os
import sys
import yaml
import argparse
from pathlib import Path
import re
from tqdm import tqdm
import time


os.environ["HF_HOME"] = "/home/morg/students/clarasuslik/models" # change to your cache
os.environ["TRANSFORMERS_CACHE"] = "/home/morg/students/clarasuslik/models" # change to your cache

config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../config.yaml'))
with open(config_path, 'r') as f:
    config_yaml = yaml.safe_load(f)

root_dir = os.path.abspath(config_yaml['root_dir'])
if root_dir not in sys.path:
    sys.path.append(root_dir)

from new_code.new_src.attention_head_analysis_pipeline import AttentionHeadAnalyzer, HeadAnalysisConfig
from new_code.new_src.pipeline_utils import load_mappings_from_csv, load_descriptions_from_csv

def main(model_name='gpt2'):
    """Example usage of the attention head analysis pipeline"""
    parser = argparse.ArgumentParser(description="Simple argument parsing example.")
    parser.add_argument("--model_name", help="Your model name",default="gpt2")
    args = parser.parse_args()
    model_name  = args.model_name
    config = HeadAnalysisConfig(
        model_name=model_name,
        k_salient_tokens=15,
        k_mappings=5,
        use_gpu=True,
        output_dir="output",
        descriptions_dir="descriptions",
        dataset_dir="dataset",
        inputs_dir="inputs"
    )
    descriptions_dir = os.path.join("output", model_name, "descriptions")
    dataset_dir = os.path.join("output", model_name, "dataset")

    if model_name == 'gpt2_xl':
        model_name = 'gpt2-xl'
    mapping_dir = os.path.join("output", model_name, "head_mappings")

    # Initialize analyzer
    analyzer = AttentionHeadAnalyzer(config)

    head_files = sorted(Path(mapping_dir).glob("head_*_*_mappings.csv"))
    # description_files = sorted(Path(descriptions_dir).glob("head_*_descriptions.csv"))

    req_counter = 0

    # Example 2: Generate description per head mapping
    for mapping_file in tqdm(head_files, desc="Generating datasets"):
    # for file in sorted(Path(mapping_dir).glob("head_*_*_mappings.csv")):
        match = re.match(r"head_(\d+)_(\d+)_mappings\.csv", mapping_file.name)
        if not match:
            print(f"inspect this {mapping_file.name}")
            return
        layer, head = int(match.group(1)), int(match.group(2))

        desc_path = Path(descriptions_dir) / f"head_{layer}_{head}_description.csv"
        if not desc_path.exists():
            print(f"head {layer}.{head} — description doesn't exists.")
            continue

        print(f"Generating dataset for head {layer}.{head}")

        try:
            tokens, mappings = load_mappings_from_csv(mapping_file)
            reasoning, input_strings, observed_pattern = load_descriptions_from_csv(desc_path)
            name_inputs, dataset = analyzer.extract_dataset(tokens, mappings, input_strings, observed_pattern, layer, head)
            req_counter += 2
        except Exception as e:
            print(f"Failed to generate dataset for head {layer}.{head}: {e}")

        if req_counter % 10 == 0 and req_counter > 0:
            print("Sleeping for 20 seconds to respect rate limits...")
            time.sleep(20)

    print("Finished!")


if __name__ == "__main__":
    model_name = 'gpt2'
    main(model_name)