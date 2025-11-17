#!/usr/bin/env python3
"""
Script to download Qwen model to local cache directory.
This allows the model to be used offline or without internet access during inference.
"""
import os
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import snapshot_download, login

# Configuration
MODEL_ID = os.getenv('LOCAL_MODEL_ID', 'Qwen/Qwen-7B')
CACHE_DIR = "/bigwork/nhgnmoh2/qwen-7b-offline"

def download_model(use_token=True):
    """Download the model to the specified cache directory."""
    print(f"Downloading model: {MODEL_ID}")
    print(f"Target directory: {CACHE_DIR}")
    
    # Check for Hugging Face token
    hf_token = os.getenv('HF_TOKEN') or os.getenv('HUGGINGFACE_TOKEN')
    if use_token and hf_token:
        print("Using Hugging Face token from environment variable...")
        login(token=hf_token, add_to_git_credential=False)
    elif use_token:
        print("No HF_TOKEN found in environment. Attempting to use cached credentials...")
        # Will use cached token if available from huggingface-cli login
    
    # Create directory if it doesn't exist
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    try:
        # Method 1: Use snapshot_download (downloads everything)
        print("\n[Method 1] Downloading full model snapshot...")
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=CACHE_DIR,
            local_dir_use_symlinks=False,  # Copy files instead of symlinks
            resume_download=True,  # Resume if interrupted
        )
        print(f"✓ Model downloaded successfully to {CACHE_DIR}")
        
    except Exception as e:
        print(f"Error with snapshot_download: {e}")
        print("\n[Method 2] Trying alternative method with from_pretrained...")
        
        try:
            # Method 2: Use from_pretrained (downloads and caches)
            print("Downloading config...")
            config = AutoConfig.from_pretrained(
                MODEL_ID,
                cache_dir=CACHE_DIR,
                trust_remote_code=True
            )
            
            print("Downloading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(
                MODEL_ID,
                cache_dir=CACHE_DIR,
                trust_remote_code=True
            )
            
            print("Downloading model (this may take a while)...")
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                cache_dir=CACHE_DIR,
                trust_remote_code=True,
                device_map="auto"
            )
            
            # Save to the target directory
            print(f"Saving model to {CACHE_DIR}...")
            config.save_pretrained(CACHE_DIR)
            tokenizer.save_pretrained(CACHE_DIR)
            model.save_pretrained(CACHE_DIR)
            
            print(f"✓ Model downloaded and saved successfully to {CACHE_DIR}")
            
        except Exception as e2:
            print(f"Error with from_pretrained: {e2}")
            raise RuntimeError(f"Failed to download model. Please check:\n"
                             f"1. Model ID is correct: {MODEL_ID}\n"
                             f"2. You have internet access\n"
                             f"3. You're authenticated: huggingface-cli login\n"
                             f"4. You have write permissions to {CACHE_DIR}") from e2

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Download Qwen model to local cache')
    parser.add_argument('--model-id', type=str, default=None,
                       help='Model ID to download (default: from LOCAL_MODEL_ID env or Qwen/Qwen-7B)')
    parser.add_argument('--cache-dir', type=str, default=None,
                       help='Cache directory (default: /bigwork/nhgnmoh2/qwen-7b-offline)')
    parser.add_argument('--no-token', action='store_true',
                       help='Skip token authentication (for public models)')
    
    args = parser.parse_args()
    
    if args.model_id:
        MODEL_ID = args.model_id
    if args.cache_dir:
        CACHE_DIR = args.cache_dir
    
    download_model(use_token=not args.no_token)

