# Hugging Face CLI Configuration Guide

This guide explains how to configure Hugging Face CLI to download models.

## Method 1: Using huggingface-cli login (Recommended)

1. **Install huggingface-hub** (if not already installed):
   ```bash
   pip install huggingface_hub
   ```

2. **Login to Hugging Face**:
   ```bash
   huggingface-cli login
   ```
   
   This will prompt you for your Hugging Face token. You can get one from:
   - Go to https://huggingface.co/settings/tokens
   - Create a new token (read access is enough for public models)
   - Copy the token and paste it when prompted

3. **Verify login**:
   ```bash
   huggingface-cli whoami
   ```
   This should display your username if logged in correctly.

4. **Download the model**:
   ```bash
   python download_qwen_model.py
   ```

## Method 2: Using Environment Variable

If you prefer not to use the CLI login, you can set the token as an environment variable:

1. **Get your Hugging Face token** from https://huggingface.co/settings/tokens

2. **Set the environment variable**:
   ```bash
   export HF_TOKEN="your_token_here"
   # or
   export HUGGINGFACE_TOKEN="your_token_here"
   ```

3. **Run the download script**:
   ```bash
   python download_qwen_model.py
   ```

## Method 3: For Public Models (No Authentication)

If the model is public and doesn't require authentication, you can skip token authentication:

```bash
python download_qwen_model.py --no-token
```

## Method 4: Direct CLI Download

You can also download directly using the CLI:

```bash
huggingface-cli download Qwen/Qwen-7B --local-dir /bigwork/nhgnmoh2/qwen-7b-offline --local-dir-use-symlinks False
```

## Troubleshooting

### Issue: "You must be logged in to use this model"
- **Solution**: Run `huggingface-cli login` or set `HF_TOKEN` environment variable

### Issue: "Model not found"
- **Solution**: Check if the model ID is correct. Try:
  - `Qwen/Qwen-7B`
  - `Qwen/Qwen-7B-Chat`
  - `Qwen/Qwen2-7B`
  - Visit https://huggingface.co/Qwen to see available models

### Issue: "Permission denied" for cache directory
- **Solution**: Make sure you have write permissions to `/bigwork/nhgnmoh2/qwen-7b-offline` or use a different directory:
  ```bash
  python download_qwen_model.py --cache-dir /path/to/your/directory
  ```

### Issue: "Connection timeout" or network errors
- **Solution**: 
  - Check your internet connection
  - Try using a VPN if you're in a restricted network
  - Use `--resume-download` flag (already enabled in the script)

## Checking Your Configuration

To verify your Hugging Face setup:

```bash
# Check if you're logged in
huggingface-cli whoami

# Check your token location
ls ~/.cache/huggingface/token

# Test downloading a small file
huggingface-cli download Qwen/Qwen-7B --include "config.json" --local-dir /tmp/test
```

## Notes

- The token is stored in `~/.cache/huggingface/token` after login
- You only need to login once (unless you revoke the token)
- For private models, you need a token with appropriate access
- Public models can be downloaded without authentication, but login is recommended for rate limits






