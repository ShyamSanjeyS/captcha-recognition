
# app.py - Professional CAPTCHA Recognition Web App

import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os
import hashlib
from datetime import datetime
from pathlib import Path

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
            nn.Linear(1024, 5 * 36)  # 5 = CAPTCHA_LENGTH, 36 = len(CHARS)
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, 5, 36)  # Adjust based on CAPTCHA_LENGTH and len(CHARS)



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
# AUTHENTICATION
# -----------------------------
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = hashlib.sha256("admin123".encode()).hexdigest()

def check_login(username, password):
    return username == ADMIN_USERNAME and hashlib.sha256(password.encode()).hexdigest() == ADMIN_PASSWORD

# -----------------------------
# GUI START
# -----------------------------
st.set_page_config(page_title="🔐 CAPTCHA Pro", layout="wide")
st.markdown("<h1 style='text-align:center;color:#4CAF50;'>🔐 CAPTCHA Pro Recognition Tool</h1>", unsafe_allow_html=True)

menu = st.sidebar.radio("Navigate", ["📤 Predict CAPTCHA", "🛠️ Admin Panel", "🧩 CAPTCHA Generator", "ℹ️ About"])

# -----------------------------
# PREDICT CAPTCHA
# -----------------------------
if menu == "📤 Predict CAPTCHA":
    uploaded_file = st.file_uploader("Upload your CAPTCHA image (.png)", type=["png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("L")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        transform = transforms.Compose([
            transforms.Resize((50, 100)),
            transforms.ToTensor(),
        ])
        image_tensor = transform(image)

        if st.button("🚀 Predict"):
            with st.spinner("Analyzing..."):
                model = load_model()
                prediction = predict(model, image_tensor)

            st.success(f"🎯 Predicted CAPTCHA: `{prediction}`")

            correction = st.text_input("Not correct? Enter the correct CAPTCHA:")
            if correction:
                save_path = Path("uploads")
                save_path.mkdir(exist_ok=True)
                filename = datetime.now().strftime("%Y%m%d%H%M%S") + ".png"
                image.save(save_path / filename)
                with open("logs/corrections.txt", "a") as f:
                    f.write(f"{filename},{correction}\n")
                st.info("Correction saved for future training.")

# -----------------------------
# CAPTCHA GENERATOR
# -----------------------------
elif menu == "🧩 CAPTCHA Generator":
    from captcha.image import ImageCaptcha
    import random

    length = st.slider("Length of CAPTCHA", 4, 6, 5)
    if st.button("🎨 Generate CAPTCHA"):
        generator = ImageCaptcha(width=160, height=60)
        text = ''.join(random.choices(CHARS, k=length))
        img = generator.generate_image(text)

        st.image(img, caption=f"Generated: {text}")
        save_path = Path("generated_captchas")
        save_path.mkdir(exist_ok=True)
        img.save(save_path / f"{text}.png")

# -----------------------------
# ADMIN PANEL
# -----------------------------
elif menu == "🛠️ Admin Panel":
    st.subheader("Admin Login")

    if "admin_logged_in" not in st.session_state:
        st.session_state.admin_logged_in = False

    if not st.session_state.admin_logged_in:
        with st.form("admin_login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")

        if submit:
            if check_login(username, password):
                st.session_state.admin_logged_in = True
                st.success("✅ Logged in successfully.")
                st.rerun()  # Refresh the page to show admin content
            else:
                st.error("❌ Invalid credentials. Try again.")
    else:
        st.success("👋 Welcome, Admin!")
        st.write("### 📁 Upload Labeled Training Images")

        uploaded_imgs = st.file_uploader("Upload CAPTCHA images", type=["png"], accept_multiple_files=True)
        label = st.text_input("Enter correct label for all uploaded images")

        if uploaded_imgs and label and len(label) == CAPTCHA_LENGTH:
            Path("training_data").mkdir(exist_ok=True)
            for file in uploaded_imgs:
                file_path = Path("training_data") / f"{label}_{file.name}"
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
            st.success(f"📥 Saved {len(uploaded_imgs)} image(s) labeled `{label}`")

        if st.button("🔓 Logout"):
            st.session_state.admin_logged_in = False
            st.rerun()


# -----------------------------
# ABOUT
# -----------------------------
elif menu == "ℹ️ About":
    st.markdown("""
    ## 📌 About CAPTCHA Pro
    CAPTCHA Pro is an AI-powered tool to recognize and decode CAPTCHA images.

    ### Features:
    - Upload and decode CAPTCHA images.
    - Admin portal to upload training data.
    - CAPTCHA image generator.
    - Future support for real-time model training.

    Created with ❤️ using PyTorch and Streamlit.
    """)
