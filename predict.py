import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import os

# 1. Setup Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load the Model Architecture
model = models.resnet18()
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)

# 3. Load the "Brain" (adjust path if you moved the file)
# If the file is in the 'models' folder, use 'models/pneumonia_model.pth'
model_path = 'models/pneumonia_model.pth' 
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# 4. Preprocessing for the image
def predict_diagnosis(image_path):
    # Transformation must match training
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Open and transform image
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    # Prediction
    with torch.no_grad():
        output = model(input_tensor)
        _, predicted = torch.max(output, 1)
        
    classes = ['NORMAL (Healthy)', 'PNEUMONIA (Infected)']
    diagnosis = classes[predicted.item()]
    
    # Show the result
    plt.imshow(image)
    plt.title(f"AI Diagnosis: {diagnosis}")
    plt.axis('off')
    plt.show()
    
    print(f"File: {os.path.basename(image_path)}")
    print(f"Diagnosis: {diagnosis}")

# 5. TEST ON A RANDOM IMAGE
# Pick an image from your test folder. Copy the path of any image from 'data/test/PNEUMONIA'
test_file = 'data/test/PNEUMONIA/person100_bacteria_475.jpeg' 

if os.path.exists(test_file):
    predict_diagnosis(test_file)
else:
    print(f"Error: The file {test_file} was not found. Please check the filename!")