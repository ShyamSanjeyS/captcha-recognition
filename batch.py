# captcha_pro.py - Ultimate CAPTCHA Recognition App

import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os
import random
import hashlib
from datetime import datetime
from pathlib import Path
import base64
from captcha.image import ImageCaptcha

# -----------------------------
# CONFIGURATION
# -----------------------------
CAPTCHA_LENGTH = 5
CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ADMIN_CREDENTIALS = {"admin": hashlib.sha256("admin123".encode()).hexdigest()}

# Label mappings
char_to_label = {c: i for i, c in enumerate(CHARS)}
label_to_char = {i: c for c, i in char_to_label.items()}

# -----------------------------
# MODEL
# -----------------------------
class CaptchaModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 12 * 25, 1024), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(1024, CAPTCHA_LENGTH * len(CHARS))
        )

    def forward(self, x):
        x = self.conv_layer(x).view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, CAPTCHA_LENGTH, len(CHARS))

@st.cache_resource
def load_model():
    model = CaptchaModel().to(DEVICE)
    model.load_state_dict(torch.load("captcha_model.pth", map_location=DEVICE))
    return model

def labels_to_text(labels): return ''.join(label_to_char[i] for i in labels)

def transform_image(img):
    transform = transforms.Compose([transforms.Resize((50, 100)), transforms.ToTensor()])
    return transform(img.convert("L"))

def predict(model, img_tensor):
    model.eval()
    with torch.no_grad():
        img_tensor = img_tensor.unsqueeze(0).to(DEVICE)
        out = model(img_tensor)
        softmax = nn.Softmax(dim=2)
        probs = softmax(out)
        preds = torch.argmax(probs, 2).squeeze(0)
        conf = torch.max(probs, 2).values.squeeze(0).cpu().numpy()
        return labels_to_text(preds.cpu().numpy()), conf

# -----------------------------
# AUTH
# -----------------------------
def check_login(username, password):
    return ADMIN_CREDENTIALS.get(username) == hashlib.sha256(password.encode()).hexdigest()

# -----------------------------
# UI SETUP
# -----------------------------
st.set_page_config(page_title="CAPTCHA Pro", layout="wide")
st.sidebar.title("🔐 CAPTCHA Pro")
menu = st.sidebar.radio("📌 Navigation", ["🧠 Predict", "📁 Batch", "🎨 Generate", "🛠 Admin", "ℹ️ About"])

model = load_model()

# -----------------------------
# PREDICTION (Single)
# -----------------------------
if menu == "🧠 Predict":
    st.header("🔍 Predict a CAPTCHA")
    file = st.file_uploader("Upload a .png CAPTCHA image", type=["png"])

    if file:
        img = Image.open(file)
        st.image(img, caption="CAPTCHA", use_container_width=True)
        tensor = transform_image(img)

        if st.button("🚀 Predict"):
            pred, conf = predict(model, tensor)
            st.success(f"Predicted Text: `{pred}`")
            st.caption("Confidence per character: " + ', '.join(f"{c:.2f}" for c in conf))

            correction = st.text_input("Correction (if wrong):")
            if correction:
                Path("uploads").mkdir(exist_ok=True)
                filename = datetime.now().strftime("%Y%m%d%H%M%S") + ".png"
                img.save(f"uploads/{filename}")
                with open("corrections.txt", "a") as f:
                    f.write(f"{filename},{correction}\n")
                st.info("✅ Correction saved.")

# -----------------------------
# BATCH
# -----------------------------
elif menu == "📁 Batch":
    st.header("📦 Batch CAPTCHA Prediction")
    files = st.file_uploader("Upload multiple images", type=["png"], accept_multiple_files=True)

    if files:
        results = []
        for f in files:
            img = Image.open(f)
            tensor = transform_image(img)
            pred, _ = predict(model, tensor)
            results.append((f.name, pred))

        st.table({"File": [r[0] for r in results], "Prediction": [r[1] for r in results]})

        output = "\n".join(f"{f},{p}" for f, p in results)
        b64 = base64.b64encode(output.encode()).decode()
        href = f'<a href="data:file/txt;base64,{b64}" download="batch_predictions.txt">📥 Download Results</a>'
        st.markdown(href, unsafe_allow_html=True)

# -----------------------------
# GENERATOR
# -----------------------------
elif menu == "🎨 Generate":
    st.header("🧩 CAPTCHA Generator")
    length = st.slider("CAPTCHA Length", 4, 6, 5)

    if st.button("🎨 Generate CAPTCHA"):
        text = ''.join(random.choices(CHARS, k=length))
        generator = ImageCaptcha(width=160, height=60)
        img = generator.generate_image(text)
        st.image(img, caption=f"Generated: {text}")

        Path("generated").mkdir(exist_ok=True)
        img.save(f"generated/{text}.png")
        st.success(f"Saved as: {text}.png")

# -----------------------------
# ADMIN
# -----------------------------
elif menu == "🛠 Admin":
    st.header("🔐 Admin Panel")

    if "admin_logged" not in st.session_state:
        st.session_state.admin_logged = False

    if not st.session_state.admin_logged:
        with st.form("Login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            s = st.form_submit_button("Login")

        if s and check_login(u, p):
            st.session_state.admin_logged = True
            st.success("Logged in!")
            st.rerun()
        elif s:
            st.error("Invalid credentials")
    else:
        st.success("Welcome, Admin!")
        imgs = st.file_uploader("Upload Labeled CAPTCHA Images", type=["png"], accept_multiple_files=True)
        label = st.text_input("Label for uploaded images (length must be 5)")

        if imgs and len(label) == CAPTCHA_LENGTH:
            Path("training_data").mkdir(exist_ok=True)
            for f in imgs:
                fname = f"{label}_{f.name}"
                with open(f"training_data/{fname}", "wb") as out:
                    out.write(f.getbuffer())
            st.success(f"Saved {len(imgs)} image(s)")

        if st.button("🔓 Logout"):
            st.session_state.admin_logged = False
            st.rerun()

# -----------------------------
# ABOUT
# -----------------------------
elif menu == "ℹ️ About":
    st.markdown("""
    ## 🔍 CAPTCHA Pro
    AI-powered system for recognizing and generating CAPTCHA images.

    **Features:**
    - Single & batch CAPTCHA prediction
    - Confidence scores per character
    - Admin-only training data uploads
    - CAPTCHA generator tool
    - Secure login & session
    - Built with PyTorch & Streamlit

    **Author**: Shyam Sanjey 💡
    """)

st.markdown("---")
st.caption("© 2025 CAPTCHA Pro | Made with ❤️ using PyTorch + Streamlit")
