#!/usr/bin/env python3
"""
Simple test script that bypasses transformer_lens and uses HuggingFace transformers directly.
This should work better on CPU-only systems.
"""

import os
import sys

# Set comprehensive CPU-only environment variables BEFORE importing ANY libraries
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TRANSFORMERS_NO_CUDA"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ""
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "0"


import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dotenv import load_dotenv
from huggingface_hub import login

def simple_test():
    """Test basic model loading without transformer_lens"""
    print("🚀 Simple Test - Direct HuggingFace Usage")
    print("=" * 50)
    
    try:
        # Load environment variables
        load_dotenv()
        
        # Login to HuggingFace
        hf_token = os.getenv('HF_TOKEN')
        if hf_token:
            login(token=hf_token)
        
        print("📋 Loading model directly with HuggingFace...")
        
        # Load model and tokenizer directly
        model_name = "gpt2"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="cpu",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        
        print("✅ Model loaded successfully!")
        print(f"   Model type: {type(model)}")
        print(f"   Device: {next(model.parameters()).device}")
        print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Test basic inference
        print("\n🧪 Testing basic inference...")
        text = "Hello world"
        inputs = tokenizer(text, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        print("✅ Inference successful!")
        print(f"   Input: {text}")
        print(f"   Output shape: {outputs.logits.shape}")
        
        print("\n🎉 All tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    simple_test() 