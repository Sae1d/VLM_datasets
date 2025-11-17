import os
import json
import re
import numpy as np
import pandas as pd
from PIL import Image
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
bnb_config = BitsAndBytesConfig(load_in_4bit=True)
try:
    import tiktoken
except ImportError:
    raise RuntimeError("Missing package 'tiktoken'. Please install with: pip install tiktoken")

LLM_BACKEND = os.getenv('LLM_BACKEND', 'local')
LOCAL_DEVICE = 'CUDA'
LOCAL_MODEL_ID = os.getenv('LOCAL_MODEL_ID', 'Qwen/Qwen-7B')
# LOCAL_MODEL_ID = os.getenv('LOCAL_MODEL_ID', 'Qwen/Qwen2.5-7B-Instruct')
def extract_json(raw: str) -> str:
    """
    Find the first {...} in raw and return it.
    Handles nested braces and uses <END_JSON> marker if present.
    Raises ValueError if no JSON object is found.
    """
    # First, try to use <END_JSON> marker if present
    if "<END_JSON>" in raw:
        end_marker_pos = raw.find("<END_JSON>")
        # Find the last opening brace before the marker
        start_pos = raw.rfind("{", 0, end_marker_pos)
        if start_pos != -1:
            json_candidate = raw[start_pos:end_marker_pos].strip()
            # Validate it's valid JSON
            try:
                json.loads(json_candidate)
                return json_candidate
            except json.JSONDecodeError:
                pass  # Fall through to regex method
    
    # Fallback: Use regex with balanced brace matching
    # Find all potential JSON objects
    brace_count = 0
    start_pos = -1
    for i, char in enumerate(raw):
        if char == '{':
            if brace_count == 0:
                start_pos = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and start_pos != -1:
                json_candidate = raw[start_pos:i+1]
                # Validate it's valid JSON
                try:
                    json.loads(json_candidate)
                    return json_candidate
                except json.JSONDecodeError:
                    # Continue searching
                    start_pos = -1
    
    # Last resort: try the original regex method
    match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", raw, flags=re.DOTALL)
    if match:
        json_candidate = match.group(0)
        try:
            json.loads(json_candidate)
            return json_candidate
        except json.JSONDecodeError:
            pass
    
    raise ValueError(f"No valid JSON object found in model output:\n{raw!r}")
if LLM_BACKEND == 'openai':
    import openai
    openai.api_key = os.getenv('OPENAI_API_KEY')
else:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    _hf_tokenizer = None
    _hf_model = None

def generate_queries_for_image(image_path, label_path, seg_cls):
    mask = np.array(Image.open(label_path).convert("L"))
    mask_bool = mask >= 128
    total, covered = mask_bool.size, int(mask_bool.sum())
    if covered == 0:
        return []
    
    pct = (covered / total) * 100.0
    coords = np.argwhere(mask_bool)
    min_r, min_c = coords.min(axis=0)
    max_r, max_c = coords.max(axis=0)
    
    return [{
        'class_name': seg_cls,
        'percentage': round(pct, 2),
        'bbox': (int(min_r), int(min_c), int(max_r), int(max_c))
    }]


def _init_hf_model():
    global _hf_tokenizer, _hf_model
    # Return cached model if already initialized
    if _hf_tokenizer is not None and _hf_model is not None:
        return _hf_tokenizer, _hf_model
    
    # Check CUDA availability
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"[HF INIT] CUDA available - Device: {torch.cuda.get_device_name(0)}")
            print(f"[HF INIT] CUDA Memory - Total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            print(f"[HF INIT] WARNING: CUDA not available, will use CPU (very slow!)")
    except ImportError:
        print(f"[HF INIT] WARNING: PyTorch not available, cannot verify CUDA")
        cuda_available = False
    
    # point to your local folder
    LOCAL_CACHE = "/bigwork/nhgnmoh2/Qwen-7B"
    # LOCAL_CACHE = "/bigwork/nhgnmoh2/Qwen2.5-7B-Instruct"
    # Prefer local cache on cluster; fall back to HF Hub if path missing
    if os.path.exists(LOCAL_CACHE):
        model_source = LOCAL_CACHE
        local_only = True
        print(f"[HF INIT] Using local model cache at: {LOCAL_CACHE}")
    else:
        model_source = os.getenv('LOCAL_MODEL_ID', 'Qwen/Qwen2.5-7B-Instruct') # The Hugging Face model ID (remote source)
        local_only = False
        print(f"[HF INIT] Local cache not found. Falling back to Hub: {model_source}")

    try:
        # 1) Load the config and explicitly allow custom code
        config = AutoConfig.from_pretrained(
            model_source,
            trust_remote_code=True,
            local_files_only=local_only,
            cache_dir=LOCAL_CACHE if not local_only else None,
        )

        # 2) Initialize tokenizer with that config
        tokenizer = AutoTokenizer.from_pretrained(
            model_source,
            config=config,
            trust_remote_code=True,
            local_files_only=local_only,
            cache_dir=LOCAL_CACHE if not local_only else None,
        )

        # 3) Initialize model with the same config
        # Enable quantization by default for 16GB GPUs (can be disabled with USE_QUANTIZATION=false)
        # use_quantization = os.getenv('USE_QUANTIZATION', 'true').lower() == 'true'
        use_quantization = False 

        if use_quantization:
            print(f"[HF INIT] Using 4-bit quantization to fit model in GPU memory (~4-5GB instead of ~15GB)")
            quantization_cfg = bnb_config
        else:
            print(f"[HF INIT] Loading model in full precision (may cause OOM on 16GB GPUs)")
            quantization_cfg = None
        
        model = AutoModelForCausalLM.from_pretrained(
            model_source,
            config=config,
            device_map="auto",  # Automatically places model on available GPU(s)
            trust_remote_code=True,
            local_files_only=local_only,
            cache_dir=LOCAL_CACHE if not local_only else None,
            quantization_config=quantization_cfg,  # 4-bit quantization enabled by default
        )
        model.config.use_cache = False
        
        # Verify model device placement
        try:
            import torch
            if hasattr(model, 'device'):
                model_device = model.device
            elif hasattr(model, 'hf_device_map'):
                # For models with device_map, check first parameter
                first_param = next(model.parameters())
                model_device = first_param.device
            else:
                first_param = next(model.parameters())
                model_device = first_param.device
            
            print(f"[HF INIT] Model loaded on device: {model_device}")
            if str(model_device).startswith('cuda'):
                print(f"[HF INIT] ✓ Model is on GPU: {model_device}")
            elif str(model_device) == 'cpu':
                print(f"[HF INIT] ⚠ WARNING: Model is on CPU! This will be very slow.")
                if torch.cuda.is_available():
                    print(f"[HF INIT] ⚠ CUDA is available but model not on GPU. Check device_map='auto' behavior.")
            else:
                print(f"[HF INIT] Model device: {model_device}")
        except Exception as e:
            print(f"[HF INIT] Could not verify model device: {e}")

        _hf_tokenizer, _hf_model = tokenizer, model
        return _hf_tokenizer, _hf_model
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model from {model_source}. "
            f"Error: {e}\n"
            f"Please check:\n"
            f"1. Model ID is correct (current: {model_source})\n"
            f"2. You have internet access (if using Hub)\n"
            f"3. You're authenticated with Hugging Face (huggingface-cli login)\n"
            f"4. Local cache path exists (if using local: {LOCAL_CACHE})"
        ) from e


def generate_qa_via_llm(class_name, percentage, bbox, image_path, img_cls):
    img = Image.open(image_path)
    image_width, image_height = img.size
    image_name = os.path.basename(image_path)

    system_prompt = (
        "You are an expert Ophthalmologist and eye surgeon. "
        "Generate one image-grounded question and a detailed answer, "
        "referring to the class label, Patient's condition AND its position in the image."
        ""
    )

    example = {
        "observation": {
            "image": "drishtiGS_001.png",
            "class": "Optic Cup",
            "patient_condition": "Normal",
            "coverage": "15.3%",
            "location": "rows 100–300, cols 400–600 (south-east quadrant)"
        },
        "output": {
            "question": "In the south-east quadrant region where the Optic Cup covers 15.3% of the image in a Normal patient without any disease, what clinical significance does this cup-to-disc ratio indicate, and what follow-up monitoring should be recommended?",
            "answer": "A cup-to-disc ratio of approximately 15.3% in a normal patient without any disease is within healthy parameters, typically indicating no signs of glaucomatous optic neuropathy. I recommend annual comprehensive eye exams with visual field testing and optic nerve head photography to monitor for any changes over time."
        }
    }

    min_r, min_c, max_r, max_c = bbox
    h_mid = image_height // 2
    w_mid = image_width // 2
    region = (
        "north-west" if min_r < h_mid and min_c < w_mid else
        "north-east" if min_r < h_mid else
        "south-west" if min_c < w_mid else
        "south-east"
    )

    user_prompt = (
        f"Observation:\n"
        f" • Image: {image_name}\n"
        f" • Class: {class_name}\n"
        f" • Patient's condition: {img_cls}\n"
        f" • Coverage: {percentage:.2f}% of image\n"
        f" • Location: between rows {min_r}–{max_r}, cols {min_c}–{max_c} (approximately the {region} quadrant)\n\n"
        f"IMPORTANT: Output your response as a valid JSON object with exactly two keys: 'question' and 'answer'. "
        f"No more than 150 words in total for the question and answer combined. "
        f"Do not include any text before or after the JSON object. "
        f"Append the token <END_JSON> immediately after the closing brace.\n"
        f"Format:\n"
        "{\n  \"question\": \"your question here\",\n  \"answer\": \"your answer here\"\n}<END_JSON>"
    )

    full_prompt = "\n".join([
        system_prompt,
        "\n# Example:\n",
        json.dumps(example, indent=2),
        "\n# Now you:\n",
        user_prompt
    ])

    if LLM_BACKEND == 'openai':
        resp = openai.ChatCompletion.create(
            model=os.getenv('OPENAI_MODEL', 'gpt-4o-mini'),
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt}
            ],
            temperature=0.7,
            max_tokens=300
        )
        raw = resp.choices[0].message.content
    else:
        tokenizer, model = _init_hf_model()
        
        # print("\n==== RAW full_prompt ====\n")
        # print(full_prompt)
        # print("==========================\n")
        inputs = tokenizer(full_prompt, return_tensors='pt')
        
        # Move inputs to the same device as the model
        try:
            import torch
            # Get model device (handle different model architectures)
            if hasattr(model, 'device'):
                model_device = model.device
            else:
                first_param = next(model.parameters())
                model_device = first_param.device
            
            # Move inputs to model device
            if str(model_device).startswith('cuda'):
                inputs = {k: v.to(model_device) for k, v in inputs.items()}
                print(f"[INFERENCE] Inputs moved to GPU: {model_device}")
            else:
                inputs = {k: v.to(model_device) for k, v in inputs.items()}
                print(f"[INFERENCE] ⚠ Inputs on CPU: {model_device} (slow!)")
        except Exception as e:
            print(f"[INFERENCE] Warning: Could not move inputs to model device: {e}")
            # Fallback: try model.device if it exists
            if hasattr(model, 'device'):
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # More conservative generation parameters
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,  # Reduced tokens
            do_sample=True,
            temperature=0.3,     # Lower temperature
            top_p=0.9,          # Add top_p for better control
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=False,
            repetition_penalty=1.1  # Prevent repetition
        )
        # Diagnostics: confirm generation produced new tokens
        try:
            input_len = inputs['input_ids'].shape[1]
            output_len = outputs.shape[1]
            print(f"[INFERENCE] Token lengths - input: {input_len}, output: {output_len}, new: {output_len - input_len}")
        except Exception as e:
            print(f"[INFERENCE] Token length check failed: {e}")

        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"[INFERENCE] Decoded text: {text}")
        if not text:
            print("[INFERENCE] ⚠ Decoded text empty with skip_special_tokens=True; retrying without skipping specials.")
            text = tokenizer.decode(outputs[0], skip_special_tokens=False)
            print(f"[INFERENCE] Decoded text length (no skip): {len(text)}")
        raw = text[len(full_prompt):].strip()
        # Remove <END_JSON> marker if present (helps with extraction)
        # if raw.endswith("<END_JSON>"):
        #     raw = raw[:-10].strip()
        # elif "<END_JSON>" in raw:
        #     raw = raw.split("<END_JSON>")[0].strip()
        if not raw:
            print("[INFERENCE] ⚠ Empty raw after prompt stripping; falling back to full decoded text.")

    # print("\n==== RAW MODEL OUTPUT ====\n")
    # print(raw)
    # print("==========================\n")


    try:
        # strip out everything but the {...}
        json_blob = extract_json(raw)
        qa = json.loads(json_blob)
        
        # Validate required keys exist
        if 'question' not in qa:
            raise ValueError(f"JSON missing 'question' key. Keys found: {list(qa.keys())}")
        if 'answer' not in qa:
            raise ValueError(f"JSON missing 'answer' key. Keys found: {list(qa.keys())}")
        
        return qa['question'], qa['answer']
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Failed to parse JSON from LLM output.\n"
            f"Extracted JSON blob: {json_blob if 'json_blob' in locals() else 'N/A'}\n"
            f"Raw output:\n{raw}\n\n"
            f"JSON decode error: {e}"
        )
    except (ValueError, KeyError) as e:
        raise RuntimeError(
            f"Failed to extract or validate JSON from LLM output.\n"
            f"Raw output:\n{raw}\n\n"
            f"Error: {e}"
        )
    except Exception as e:
        raise RuntimeError(
            f"Unexpected error parsing JSON from LLM output.\n"
            f"Raw output:\n{raw}\n\n"
            f"Error type: {type(e).__name__}\n"
            f"Error message: {e}"
        )

def generate_tuning_dataset(image_path, label_path, seg_cls, img_cls):
    samples = []
    image_name = os.path.basename(image_path)
    for info in generate_queries_for_image(image_path, label_path, seg_cls):
        question, answer = generate_qa_via_llm(
            info['class_name'], info['percentage'], info['bbox'], image_path, img_cls
        )
        samples.append({
            'image': image_name,
            'prompt': question,
            'text': answer
        })
    return samples

if __name__ == '__main__':
    # --- USER CONFIGURATION ---
    IMAGE_DIR = "/bigwork/nhgnmoh2/train/images"
    LABEL_ROOT = "/bigwork/nhgnmoh2/train/labels"
    CSV_FILE = "/bigwork/nhgnmoh2/train/labels/Notching___Image__level_decisions.xlsx"
    OUTPUT_FILE = "/bigwork/nhgnmoh2/drishtiGS_tuning_data.jsonl"
    # ---------------------------
    class_list = pd.read_excel(CSV_FILE)['Normal/Glaucomal']
    img_list = os.listdir(IMAGE_DIR)
    # exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

    # Ensure the output directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    # Segmentation class mapping
    SEG_CLASSES = ["Optic Cup", "Optic Disc"]
    
    # Open output file once and stream results as we go
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as out_f:
        for img, cls in zip(img_list, class_list):
            # Determine patient condition
            img_cls = 'Normal' if cls == 'N' else 'Glaucoma Disease'
            img_path = os.path.join(IMAGE_DIR, img)
            img_stem = os.path.splitext(img)[0]
            
            # Build label paths for both segmentation classes
            label_paths = [
                os.path.join(LABEL_ROOT, img_stem, "SoftMap", f"{img_stem}_cupsegSoftmap.png"),
                os.path.join(LABEL_ROOT, img_stem, "SoftMap", f"{img_stem}_ODsegSoftmap.png")
            ]
            
            # Process each segmentation class
            for label_path, seg_cls in zip(label_paths, SEG_CLASSES):
                print(f"========== Processing: {img} - {seg_cls} ==========")
                try:
                    # Generate QA samples for this image and segmentation class
                    samples = generate_tuning_dataset(img_path, label_path, seg_cls, img_cls)
                    # Write each sample immediately to JSONL
                    for entry in samples:
                        # Update the image path if needed by BLIP2
                        entry['image'] = os.path.join(IMAGE_DIR, entry['image'])
                        out_f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                    # Flush to ensure data is on disk
                    out_f.flush()
                except Exception as e:
                    print(f"Error processing {img_path} ({seg_cls}): {e}")

    print(f"Finished writing tuning data to {OUTPUT_FILE}")