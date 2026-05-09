from fastapi import FastAPI, File, UploadFile
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import os

app = FastAPI()

# 1. Load the Model (The Brain)
DEVICE = torch.device("cpu")
model = models.resnet18()
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)

# Adjust this path to where your model is
MODEL_PATH = "../models/pneumonia_model.pth"
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# 2. Image Preprocessing
def transform_image(image_bytes):
    my_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return my_transforms(image).unsqueeze(0)

# 3. The API Endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read uploaded file
    image_bytes = await file.read()
    tensor = transform_image(image_bytes)
    
    # Run AI
    outputs = model(tensor)
    _, y_hat = torch.max(outputs, 1)
    
    classes = ['NORMAL', 'PNEUMONIA']
    prediction = classes[y_hat.item()]
    
    return {
        "filename": file.filename,
        "prediction": prediction,
        "status": "Success"
    }

@app.get("/")
def home():
    return {"message": "Medical AI Backend is Running!"}