# app.py - Streamlit CAPTCHA Recognition Web App

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import numpy as np

# -----------------------------
# CONFIGURATION
# -----------------------------
CAPTCHA_LENGTH = 5
CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

char_to_label = {char: idx for idx, char in enumerate(CHARS)}
label_to_char = {idx: char for char, idx in char_to_label.items()}

def labels_to_text(labels):
    return ''.join([label_to_char[label] for label in labels])

# -----------------------------
# MODEL DEFINITION
# -----------------------------
class CaptchaModel(nn.Module):
    def __init__(self):
        super(CaptchaModel, self).__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 12 * 25, 1024),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(1024, CAPTCHA_LENGTH * len(CHARS))
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, CAPTCHA_LENGTH, len(CHARS))

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict(model, image_tensor):
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)
        output = model(image_tensor)
        predicted_labels = torch.argmax(output, 2).squeeze(0)
        return labels_to_text(predicted_labels.cpu().numpy())

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    model = CaptchaModel().to(DEVICE)
    model.load_state_dict(torch.load("captcha_model.pth", map_location=DEVICE))
    return model

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(page_title="🔐 CAPTCHA Recognition", layout="centered")

st.markdown("""
    <div style="text-align:center">
        <h1 style="color:#4CAF50;">🔐 CAPTCHA Recognition System</h1>
        <p>Upload a CAPTCHA image (PNG), and let AI decode it instantly.</p>
    </div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📤 Upload your CAPTCHA image", type=["png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded CAPTCHA Image", use_container_width=True)

    transform = transforms.Compose([
        transforms.Resize((50, 100)),
        transforms.ToTensor(),
    ])
    image_tensor = transform(image)

    if st.button("🚀 Predict CAPTCHA"):
        with st.spinner("Analyzing image..."):
            model = load_model()
            prediction = predict(model, image_tensor)

        st.markdown(f"""
            <div style="text-align:center; padding:20px; border:2px solid #4CAF50; border-radius:10px;">
                <h2 style="color:#4CAF50;">🎯 Predicted Text: <code>{prediction}</code></h2>
            </div>
        """, unsafe_allow_html=True)

else:
    st.info("👈 Please upload a .png image to begin.")

# -----------------------------
# FOOTER / NOTES
# -----------------------------
st.markdown("---")
st.caption("© 2025 CAPTCHA Recognizer | Built with ❤️ using PyTorch + Streamlit")
