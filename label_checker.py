import cv2
import numpy as np
import os
import sys

def get_image_details_and_unique_values(image_path):
    """
    Reads an image using OpenCV, prints its size and channels, 
    and then calculates and prints the unique intensity values for each channel.
    """
    if not os.path.exists(image_path):
        print(f"Error: File not found at '{image_path}'")
        sys.exit(1)

    # Read the image (default is BGR for color, or 2D array for grayscale)
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not read image at '{image_path}'. Check file format/corruption.")
        sys.exit(1)

    # Determine image shape and channels
    # --- Part 1: Capture Image Info ---
    info = {
        "file": image_path,
        "shape": img.shape,
        "channels": img.shape[2],
        "dtype": str(img.dtype)
    }

    # --- Part 2: Find Unique Values Per Channel ---
    unique_values = {}

    if img.ndim == 2:
        unique_values[0] = np.unique(img)

    else:
        # For multi-channel images (e.g., RGB/BGR), split the array
        channel_arrays = cv2.split(img)
        
        for idx, arr in enumerate(channel_arrays):
            unique_values[idx] = np.unique(arr)

    return info, unique_values

# --- Example Usage ---
# IMPORTANT: Replace 'path/to/your/image.jpg' with your actual file path
# Example: If you saved the download from your previous step and unzipped it:
file_path = "/Users/saeidardalan/Downloads/drishtiGS_001_cupsegSoftmap.png"

details, uniques = get_image_details_and_unique_values(file_path)
print("--- Image Details ---")
print(details)
print("\n--- Unique Values Per Channel ---")
for channel, values in uniques.items():
    print(f"[Channel {channel} ({len(values)} unique values)]")
    to_show = values if len(values) <= 100 else values[:100]
    print(to_show)