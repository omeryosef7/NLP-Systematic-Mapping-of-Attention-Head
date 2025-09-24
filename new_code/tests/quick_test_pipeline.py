#!/usr/bin/env python3
"""
Quick test script for the attention head analysis pipeline.
This script demonstrates the basic functionality without requiring GPU.
"""

import os
import sys
import csv

# Set comprehensive CPU-only environment variables BEFORE importing ANY libraries
# This must be done before any PyTorch or transformers imports to prevent CUDA initialization
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TRANSFORMERS_NO_CUDA"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ""

# Additional variables to prevent CUDA usage
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "0"

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from new_code.new_src.attention_head_analysis_pipeline import AttentionHeadAnalyzer, HeadAnalysisConfig

RESULTS_CSV_DIR = "results_csv"
Path(RESULTS_CSV_DIR).mkdir(exist_ok=True)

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

def quick_test():
    """Run a quick test of the pipeline"""
    print("🚀 Quick Test of Attention Head Analysis Pipeline")
    print("=" * 50)
    
    # Check CUDA availability
    import torch
    cuda_available = torch.cuda.is_available()
    print(f"🔍 CUDA available: {cuda_available}")
    
    # Configuration for testing
    config = HeadAnalysisConfig(
        model_name="gpt2",  # Smaller model for faster testing
        k_salient_tokens=10,
        k_mappings=3,
        use_gpu=cuda_available,  # Use GPU only if available
        output_dir="quick_test_results",
        save_intermediate=False
    )
    
    print(f"📋 Configuration:")
    print(f"   Model: {config.model_name}")
    print(f"   Device: {'GPU' if config.use_gpu else 'CPU'}")
    print(f"   Output: {config.output_dir}")
    
    try:
        # Initialize analyzer
        print("\n🔧 Initializing analyzer...")
        analyzer = AttentionHeadAnalyzer(config)
        print("✅ Analyzer initialized successfully!")
        
        # Test 1: Extract mappings
        print("\n📊 Test 1: Extracting word mappings...")
        layer, head = 0, 0  # First layer, first head
        tokens, mappings = analyzer.extract_head_mappings(layer, head)
        
        if tokens and mappings:
            print(f"✅ Extracted {len(tokens)} tokens with mappings")
            print("Sample mappings:")
            for i, (token, mapping) in enumerate(zip(tokens[:3], mappings[:3])):
                print(f"   {token}: {', '.join(mapping)}")
            # Save mappings to CSV
            csv_path = os.path.join(RESULTS_CSV_DIR, f"quicktest_head_{layer}_{head}_mappings.csv")
            save_list_of_lists_to_csv(
                [[tok] + mapping for tok, mapping in zip(tokens, mappings)],
                header=["Token"] + [f"Mapping_{i+1}" for i in range(config.k_mappings)],
                filename=csv_path
            )
            print(f"Mappings saved to {csv_path}")
        else:
            print("❌ No mappings extracted")
            return
        
        # Test 2: Generate description (if LLM available)
        print("\n🤖 Test 2: Generating description...")
        description = analyzer.generate_mapping_description(tokens, mappings, layer, head)
        
        if description and "error" not in description:
            print("✅ Description generated:")
            if "Observed pattern" in description:
                print(f"   Pattern: {description['Observed pattern']}")
            if "Input strings" in description:
                print(f"   Input: {description['Input strings']}")
            # Save description to CSV
            csv_path = os.path.join(RESULTS_CSV_DIR, f"quicktest_head_{layer}_{head}_description.csv")
            import pandas as pd
            pd.DataFrame([description]).to_csv(csv_path, index=False)
            print(f"Description saved to {csv_path}")
        else:
            print("⚠️  LLM not available or failed - skipping description generation")
        
        # Test 3: Score against simple function
        print("\n🎯 Test 3: Scoring against target function...")
        target_dataset = [["the", "a"], ["is", "was"], ["in", "on"]]
        score = analyzer.score_head_function(layer, head, target_dataset, save_csv=True)
        print(f"✅ Score: {score:.3f}")
        # Save score summary to CSV
        csv_path = os.path.join(RESULTS_CSV_DIR, f"quicktest_head_{layer}_{head}_score_summary.csv")
        save_list_of_lists_to_csv([["Score", score]], header=["Metric", "Value"], filename=csv_path)
        print(f"Score summary saved to {csv_path}")
        
        # Test 4: Find best heads
        print("\n🔍 Test 4: Finding best heads for function...")
        best_heads = analyzer.find_best_heads_for_function(target_dataset, top_k=3)
        if best_heads:
            print("✅ Best heads found:")
            for i, (head_key, score) in enumerate(best_heads):
                print(f"   {i+1}. {head_key}: {score:.3f}")
            # Save best heads to CSV
            csv_path = os.path.join(RESULTS_CSV_DIR, f"quicktest_best_heads.csv")
            save_list_of_lists_to_csv(
                [[head_key, score] for head_key, score in best_heads],
                header=["Head", "Score"],
                filename=csv_path
            )
            print(f"Best heads saved to {csv_path}")
        else:
            print("❌ No heads found")
        
        print("\n🎉 All tests completed successfully!")
        print(f"📁 Results saved to: {RESULTS_CSV_DIR}")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    quick_test() 