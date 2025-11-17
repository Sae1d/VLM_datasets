import os, json
from PIL import Image
import numpy as np
from genrate_and_save_LLM_all import generate_queries_for_image

base = os.path.abspath('tmp_test')
img_dir = os.path.join(base, 'images')
label_root = os.path.join(base, 'labels')
os.makedirs(img_dir, exist_ok=True)
os.makedirs(label_root, exist_ok=True)

# Create an image
img_path = os.path.join(img_dir, 'sample.jpg')
Image.fromarray(np.zeros((64,64,3), dtype=np.uint8)).save(img_path)

# Create one class mask folder and mask
cls = 'water_logging'
cls_dir = os.path.join(label_root, cls)
os.makedirs(cls_dir, exist_ok=True)
mask = np.zeros((64,64), dtype=np.uint8)
mask[16:48, 20:60] = 255
Image.fromarray(mask).save(os.path.join(cls_dir, 'sample.png'))

entries = generate_queries_for_image(img_path, label_root)
print(json.dumps(entries, indent=2))
