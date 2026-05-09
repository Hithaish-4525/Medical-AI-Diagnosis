import os
import torch
from torchvision import datasets, transforms

# 1. Path to your data (Double check this folder exists!)
# It should be in a folder named 'data' then 'train'
data_dir = 'data/train' 

# 2. Define the transformation
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# 3. Try to load the dataset
try:
    dataset = datasets.ImageFolder(root=data_dir, transform=data_transform)
    
    # 4. Print the results
    print("-" * 30)
    print("SUCCESS!")
    print(f"Total images found: {len(dataset)}")
    print(f"Classes detected: {dataset.classes}")
    print("-" * 30)

except Exception as e:
    print("-" * 30)
    print("ERROR DETECTED:")
    print(e)
    print("\nCheck if your 'data/train' folder is in the right place!")
    print("-" * 30)