import pydicom
import numpy as np
from PIL import Image
import os

def dicom_to_numpy(ds):
    """Converts DICOM pixel data to a normalized numpy array."""
    img = ds.pixel_array.astype(float)
    # Normalize pixel values to 0-255
    rescaled_img = (np.maximum(img, 0) / img.max()) * 255
    final_img = np.uint8(rescaled_img)
    return final_img

def save_dicom_as_png(dicom_path, output_path):
    """Helper to preview a DICOM file by saving it as PNG."""
    ds = pydicom.dcmread(dicom_path)
    img_array = dicom_to_numpy(ds)
    img = Image.fromarray(img_array)
    img.save(output_path)
    print(f"Saved: {output_path}")

