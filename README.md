# AI-Powered Medical Diagnostic Assistant (Chest X-Ray)

An advanced Deep Learning system for automated pneumonia detection from chest X-rays.

##  Features
- **Core AI:** ResNet18 model trained with Transfer Learning (Accuracy: 82.5%).
- **Explainability:** Grad-CAM heatmaps to visualize infection zones.
- **Backend:** High-performance REST API built with FastAPI.
- **Frontend:** Interactive web dashboard built with Gradio.

##  Tech Stack
- **Language:** Python
- **DL Framework:** PyTorch
- **API:** FastAPI & Uvicorn
- **UI:** Gradio
- **Image Processing:** OpenCV, PIL

##  Project Structure
- `/backend`: FastAPI server logic.
- `/frontend`: Gradio web interface.
- `/utils`: Explainability (Grad-CAM) scripts.
- `/models`: Trained weights (.pth files).