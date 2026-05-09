import gradio as gr
import requests

# This frontend talks to the Backend you just started
API_URL = "http://127.0.0.1:8000/predict"

def diagnose_image(image_path):
    # 1. Prepare the image file
    with open(image_path, "rb") as f:
        files = {"file": f}
        # 2. Send it to the Backend
        response = requests.post(API_URL, files=files)
    
    if response.status_code == 200:
        data = response.json()
        return f"Diagnosis: {data['prediction']}"
    else:
        return "Error: Could not connect to Backend."

# Create a beautiful UI
demo = gr.Interface(
    fn=diagnose_image,
    inputs=gr.Image(type="filepath", label="Upload Chest X-Ray"),
    outputs=gr.Textbox(label="AI Result"),
    title="Medical AI Diagnostic Assistant",
    description="Upload a chest X-ray image to detect signs of Pneumonia. This system uses a ResNet18 Deep Learning model.",
    theme="soft"
)

if __name__ == "__main__":
    demo.launch()