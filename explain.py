import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
from torchvision import models, transforms
import matplotlib.pyplot as plt

def generate_heatmap(image_path, model_path):
    # 1. Load Model
    model = models.resnet18(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()

    # 2. Setup Hook to get gradients from the last layer
    features = []
    def hook_feature(module, input, output):
        features.append(output.data.cpu().numpy())

    # We attach to 'layer4', the last convolutional block of ResNet
    model.layer4.register_forward_hook(hook_feature)

    # 3. Preprocess Image
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img).unsqueeze(0)

    # 4. Forward Pass
    output = model(input_tensor)
    idx = torch.argmax(output).item()
    
    # 5. Get weights of the prediction
    params = list(model.parameters())
    weight_softmax = np.squeeze(params[-2].data.numpy())

    # 6. Generate Heatmap
    feature_map = features[0]
    cam = weight_softmax[idx].dot(feature_map[0].reshape((512, 7*7)))
    cam = cam.reshape(7, 7)
    cam = cam - np.min(cam)
    cam_img = cam / np.max(cam)
    cam_img = np.uint8(255 * cam_img)
    
    # Resize to original image size
    heatmap = cv2.applyColorMap(cv2.resize(cam_img, (224, 224)), cv2.COLORMAP_JET)
    
    # Overlay heatmap on image
    original_img = cv2.resize(np.array(img), (224, 224))
    result = heatmap * 0.3 + original_img * 0.5
    
    plt.imshow(result.astype('uint8'))
    plt.title("AI Explainability: Why the model diagnosed this")
    plt.show()

# Run it
# --- TRIPLE CHECK PATHS ---
import os

# 1. Path to your image (Make sure this filename is exactly correct in your folder!)
img_path = '../data/test/PNEUMONIA/person100_bacteria_475.jpeg'

# 2. Check where the model is (Root or Models folder?)
if os.path.exists('../models/pneumonia_model.pth'):
    m_path = '../models/pneumonia_model.pth'
elif os.path.exists('../pneumonia_model.pth'):
    m_path = '../pneumonia_model.pth'
else:
    print("ERROR: I cannot find pneumonia_model.pth anywhere!")
    m_path = None

if m_path and os.path.exists(img_path):
    generate_heatmap(img_path, m_path)
else:
    if not os.path.exists(img_path):
        print(f"ERROR: Cannot find image at {img_path}")
        