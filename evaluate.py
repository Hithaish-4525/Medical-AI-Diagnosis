import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision import models
import torch.nn as nn

# 1. Setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Evaluating on: {DEVICE}")

# 2. Load Test Data
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_dataset = datasets.ImageFolder('data/test', test_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 3. Load the Trained Model
model = models.resnet18()
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
# Load the weights we saved earlier
model.load_state_dict(torch.load('models/pneumonia_model.pth', map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# 4. Evaluation Loop
correct = 0
total = 0

print("Testing the model on unseen data...")
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Final Accuracy on Test Set: {accuracy:.2f}%")
