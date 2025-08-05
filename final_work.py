# captcha_pro_ultimate.py - Professional CAPTCHA Recognition System (Fixed Version)

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sqlite3
import random
import hashlib
import jwt
import uuid
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import base64
from captcha.image import ImageCaptcha
import io
import zipfile
import logging
import time
import threading
import queue
import streamlit as st

# -----------------------------
# CONFIGURATION & CONSTANTS
# -----------------------------
CAPTCHA_LENGTH = 5
CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
JWT_SECRET = "your-secret-key-change-in-production"  # Change in production!
DEFAULT_DATASET_PATH = r"D:\Placements\projects\capcha\Captcha-Recognition-using-CRNN\captcha_images_v2\captcha_images_v2"
DEFAULT_MODEL_PATH = r"D:\Placements\projects\capcha\Captcha-Recognition-using-CRNN\captcha_model.pth"

# Label mappings
char_to_label = {c: i for i, c in enumerate(CHARS)}
label_to_char = {i: c for c, i in char_to_label.items()}

# -----------------------------
# LOGGING SETUP
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('captcha_app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# -----------------------------
# DATABASE SETUP
# -----------------------------
def init_database():
    """Initialize SQLite database for user management and logging"""
    try:
        conn = sqlite3.connect('captcha_app.db', timeout=10)
        cursor = conn.cursor()
        
        # Check if tables exist before dropping
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
        if cursor.fetchone():
            # Tables exist, no need to reinitialize
            conn.close()
            return
        
        # Create tables with the new schema
        cursor.execute('''
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                corrections_count INTEGER DEFAULT 0
            )
        ''')
        
        # Add default admin if not exists
        salt = os.urandom(16).hex()
        password_hash = hashlib.pbkdf2_hmac('sha256', 'admin123'.encode(), salt.encode(), 100000).hex()
        try:
            cursor.execute(
                "INSERT INTO users (username, password_hash, salt, role) VALUES (?, ?, ?, ?)",
                ('admin', password_hash, salt, 'admin')
            )
        except sqlite3.IntegrityError:
            pass  # Admin already exists
        
        # Create other tables
        cursor.execute('''
            CREATE TABLE activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                action TEXT NOT NULL,
                details TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                original_prediction TEXT,
                corrected_text TEXT,
                user_id TEXT,
                confidence_scores TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE training_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                epoch INTEGER,
                loss REAL,
                accuracy REAL,
                val_loss REAL,
                val_accuracy REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
    except sqlite3.Error as e:
        logger.error(f"Database initialization error: {str(e)}")
        st.error(f"Database error: {str(e)}")

# Initialize database on startup
init_database()

# -----------------------------
# AUTHENTICATION & SECURITY
# -----------------------------
class AuthManager:
    @staticmethod
    def hash_password(password: str, salt: str) -> str:
        """Securely hash password with salt"""
        return hashlib.pbkdf2_hmac('sha256', password.encode(), salt.encode(), 100000).hex()
    
    @staticmethod
    def generate_token(username: str, role: str) -> str:
        """Generate JWT token for authenticated user"""
        payload = {
            'username': username,
            'role': role,
            'exp': datetime.now(timezone.utc) + timedelta(hours=24)
        }
        return jwt.encode(payload, JWT_SECRET, algorithm='HS256')
    
    @staticmethod
    def verify_token(token: str) -> dict:
        """Verify JWT token and return payload if valid"""
        try:
            payload = jwt.decode(token, JWT_SECRET, algorithms=['HS256'])
            return payload
        except jwt.ExpiredSignatureError:
            logger.warning("Expired token attempt")
            return None
        except jwt.InvalidTokenError:
            logger.warning("Invalid token attempt")
            return None
    
    @staticmethod
    def authenticate_user(username: str, password: str) -> tuple:
        """Authenticate user against database"""
        conn = sqlite3.connect('captcha_app.db')
        cursor = conn.cursor()
        cursor.execute(
            "SELECT username, password_hash, salt, role FROM users WHERE username = ?",
            (username,)
        )
        result = cursor.fetchone()
        conn.close()
        
        if not result:
            return False, None, None
        
        db_username, db_hash, salt, role = result
        input_hash = AuthManager.hash_password(password, salt)
        
        if db_hash == input_hash:
            # Update last login
            conn = sqlite3.connect('captcha_app.db')
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE username = ?",
                (username,)
            )
            conn.commit()
            conn.close()
            
            return True, role, AuthManager.generate_token(username, role)
        return False, None, None
    
    @staticmethod
    def create_user(username: str, password: str, role: str = "user") -> bool:
        """Create new user with secure password hashing"""
        if not username or not password:
            return False
        
        salt = os.urandom(16).hex()
        password_hash = AuthManager.hash_password(password, salt)
        
        conn = sqlite3.connect('captcha_app.db')
        cursor = conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO users (username, password_hash, salt, role) VALUES (?, ?, ?, ?)",
                (username, password_hash, salt, role))
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False
        finally:
            conn.close()
    
    @staticmethod
    def log_activity(user_id: str, action: str, details: str = ""):
        """Log user activity to database"""
        conn = sqlite3.connect('captcha_app.db')
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO activity_logs (user_id, action, details) VALUES (?, ?, ?)",
            (user_id, action, details))
        conn.commit()
        conn.close()

# -----------------------------
# MODEL ARCHITECTURE
# -----------------------------
class CaptchaModel(nn.Module):
    def __init__(self):
        super(CaptchaModel, self).__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 6 * 12, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, CAPTCHA_LENGTH * len(CHARS))
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, CAPTCHA_LENGTH, len(CHARS))

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
@st.cache_resource
def load_model():
    """Load trained model with error handling and caching"""
    try:
        model = CaptchaModel().to(DEVICE)
        
        # Try to load the default model path
        if os.path.exists(DEFAULT_MODEL_PATH):
            try:
                model.load_state_dict(torch.load(DEFAULT_MODEL_PATH, map_location=DEVICE))
                logger.info(f"Successfully loaded model from {DEFAULT_MODEL_PATH}")
                model.eval()
                return model
            except Exception as e:
                logger.warning(f"Error loading {DEFAULT_MODEL_PATH}: {str(e)}")
        
        # If default model not found or error loading
        logger.error("No valid model file found")
        st.error("""
        ❌ No trained model found! 
        Please train a model first using the 'Train Model' page.
        """)
        return None
        
    except Exception as e:
        logger.error(f"Model loading failed: {str(e)}")
        st.error(f"""
        ❌ Model loading failed!
        Error: {str(e)}
        Please check the logs for more details.
        """)
        return None

def add_noise(image, noise_level=0.1):
    """Add Gaussian noise to image"""
    img_array = np.array(image)
    noise = np.random.normal(0, noise_level * 255, img_array.shape)
    noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_img)

def add_distortion(image, distortion_level=0.1):
    """Add perspective distortion"""
    img_array = np.array(image)
    h, w = img_array.shape[:2]
    
    # Random perspective transformation
    pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    offset = int(distortion_level * min(h, w))
    pts2 = np.float32([
        [random.randint(0, offset), random.randint(0, offset)],
        [w - random.randint(0, offset), random.randint(0, offset)],
        [random.randint(0, offset), h - random.randint(0, offset)],
        [w - random.randint(0, offset), h - random.randint(0, offset)]
    ])
    
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    distorted = cv2.warpPerspective(img_array, matrix, (w, h))
    return Image.fromarray(distorted)

def generate_pdf_report(predictions, images, confidences):
    """Generate PDF report of predictions"""
    buffer = io.BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    
    # Title
    p.setFont("Helvetica-Bold", 16)
    p.drawString(50, height - 50, "CAPTCHA Recognition Report")
    
    # Timestamp
    p.setFont("Helvetica", 12)
    p.drawString(50, height - 80, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    y_position = height - 120
    
    for i, (pred, conf) in enumerate(zip(predictions, confidences)):
        if y_position < 100:
            p.showPage()
            y_position = height - 50
        
        p.setFont("Helvetica-Bold", 12)
        p.drawString(50, y_position, f"Image {i+1}:")
        p.setFont("Helvetica", 10)
        p.drawString(150, y_position, f"Prediction: {pred}")
        p.drawString(300, y_position, f"Avg Confidence: {np.mean(conf):.3f}")
        
        y_position -= 30
    
    p.save()
    buffer.seek(0)
    return buffer.getvalue()

def apply_custom_css():
    """Apply custom CSS styling for the entire app"""
    st.markdown("""
    <style>
        :root {
            --primary-color: #2c3e50;
            --secondary-color: #3498db;
            --accent-color: #2ecc71;
            --danger-color: #e74c3c;
            --warning-color: #f39c12;
            --background-color: #f5f7fa;
            --card-bg: #ffffff;
            --text-color: #333333;
            --light-text: #ffffff;
            --border-color: #e0e0e0;
            --shadow-color: rgba(0,0,0,0.1);
        }
        
        /* Main layout */
        .main {
            background-color: var(--background-color);
        }
        
        /* Headers */
        .main-header {
            background: linear-gradient(135deg, var(--primary-color) 0%, var(--secondary-color) 100%);
            padding: 1.5rem;
            border-radius: 10px;
            color: var(--light-text);
            text-align: center;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 6px var(--shadow-color);
        }
        
        .section-header {
            color: var(--primary-color);
            border-bottom: 2px solid var(--secondary-color);
            padding-bottom: 0.5rem;
            margin-top: 1.5rem;
            margin-bottom: 1rem;
        }
        
        /* Cards and containers */
        .card {
            background-color: var(--card-bg);
            border-radius: 10px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 2px 8px var(--shadow-color);
            border: 1px solid var(--border-color);
        }
        
        .login-container {
            background: var(--card-bg);
            border-radius: 10px;
            padding: 2rem;
            box-shadow: 0 4px 12px var(--shadow-color);
            max-width: 600px;
            margin: 0 auto;
        }
        
        /* Buttons */
        .stButton>button {
            background: linear-gradient(135deg, var(--secondary-color) 0%, var(--primary-color) 100%);
            color: var(--light-text);
            border: none;
            border-radius: 8px;
            padding: 0.6rem 1.2rem;
            font-weight: 500;
            transition: all 0.3s ease;
            width: 100%;
        }
        
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px var(--shadow-color);
            opacity: 0.9;
        }
        
        .stButton>button:active {
            transform: translateY(0);
        }
        
        .danger-button {
            background: linear-gradient(135deg, var(--danger-color) 0%, #c0392b 100%) !important;
        }
        
        .success-button {
            background: linear-gradient(135deg, var(--accent-color) 0%, #27ae60 100%) !important;
        }
        
        .warning-button {
            background: linear-gradient(135deg, var(--warning-color) 0%, #d35400 100%) !important;
        }
        
        /* File uploader */
        .file-uploader {
            border: 2px dashed var(--secondary-color);
            border-radius: 10px;
            padding: 2rem;
            text-align: center;
            margin-bottom: 1.5rem;
            background: rgba(52, 152, 219, 0.05);
        }
        
        /* Progress bars */
        .progress-container {
            width: 100%;
            background-color: #f0f0f0;
            border-radius: 10px;
            height: 20px;
            margin: 1rem 0;
            overflow: hidden;
        }
        
        .progress-fill {
            height: 100%;
            border-radius: 10px;
            background: linear-gradient(135deg, var(--accent-color) 0%, #27ae60 100%);
            transition: width 0.5s ease;
        }
        
        /* Confidence bars */
        .confidence-bar {
            height: 20px;
            background: #f0f0f0;
            border-radius: 10px;
            margin: 0.5rem 0;
            overflow: hidden;
        }
        
        .confidence-fill {
            height: 100%;
            border-radius: 10px;
            background: linear-gradient(90deg, var(--accent-color) 0%, #8BC34A 100%);
            transition: width 0.5s ease;
        }
        
        /* Sidebar */
        .sidebar .sidebar-content {
            background: linear-gradient(180deg, var(--primary-color) 0%, var(--secondary-color) 100%);
            color: var(--light-text);
        }
        
        .user-info-card {
            padding: 1rem;
            background: rgba(255,255,255,0.1);
            border-radius: 8px;
            margin-bottom: 1.5rem;
        }
        
        /* Tables */
        .dataframe {
            width: 100%;
            border-collapse: collapse;
        }
        
        .dataframe th {
            background-color: var(--primary-color);
            color: var(--light-text);
            font-weight: 500;
        }
        
        .dataframe tr:nth-child(even) {
            background-color: rgba(52, 152, 219, 0.1);
        }
        
        .dataframe tr:hover {
            background-color: rgba(52, 152, 219, 0.2);
        }
        
        /* Messages */
        .error-message {
            color: var(--danger-color);
            background-color: rgba(231, 76, 60, 0.1);
            padding: 1rem;
            border-radius: 8px;
            border-left: 4px solid var(--danger-color);
            margin: 1rem 0;
        }
        
        .success-message {
            color: var(--accent-color);
            background-color: rgba(46, 204, 113, 0.1);
            padding: 1rem;
            border-radius: 8px;
            border-left: 4px solid var(--accent-color);
            margin: 1rem 0;
        }
        
        .warning-message {
            color: var(--warning-color);
            background-color: rgba(243, 156, 18, 0.1);
            padding: 1rem;
            border-radius: 8px;
            border-left: 4px solid var(--warning-color);
            margin: 1rem 0;
        }
        
        /* Form elements */
        .stTextInput>div>div>input,
        .stNumberInput>div>div>input,
        .stSelectbox>div>div>select {
            border-radius: 8px !important;
            border: 1px solid var(--border-color) !important;
            padding: 0.5rem 1rem !important;
        }
        
        /* Tabs */
        .stTabs [role="tablist"] {
            margin-bottom: 1rem;
        }
        
        .stTabs [role="tab"] {
            padding: 0.75rem 1.5rem;
            border-radius: 8px 8px 0 0;
            background-color: #f0f0f0;
            color: var(--text-color);
            transition: all 0.3s ease;
        }
        
        .stTabs [role="tab"][aria-selected="true"] {
            background-color: var(--secondary-color);
            color: var(--light-text);
            font-weight: 500;
        }
        
        /* Demo credentials box */
        .demo-credentials {
            background-color: rgba(46, 204, 113, 0.1);
            border-radius: 8px;
            padding: 1.2rem;
            margin-top: 1.5rem;
            border-left: 4px solid var(--accent-color);
        }
        
        /* Spacing utilities */
        .mb-1 { margin-bottom: 0.5rem !important; }
        .mb-2 { margin-bottom: 1rem !important; }
        .mb-3 { margin-bottom: 1.5rem !important; }
        .mb-4 { margin-bottom: 2rem !important; }
        .mt-1 { margin-top: 0.5rem !important; }
        .mt-2 { margin-top: 1rem !important; }
        .mt-3 { margin-top: 1.5rem !important; }
        .mt-4 { margin-top: 2rem !important; }
        .p-1 { padding: 0.5rem !important; }
        .p-2 { padding: 1rem !important; }
        .p-3 { padding: 1.5rem !important; }
        .p-4 { padding: 2rem !important; }
    </style>
    """, unsafe_allow_html=True)

# -----------------------------
# STREAMLIT UI COMPONENTS
# -----------------------------
def setup_page():
    """Configure Streamlit page settings"""
    st.set_page_config(
        page_title="CAPTCHA Pro - Professional Recognition System",
        page_icon="🔐",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Apply custom CSS
    apply_custom_css()

def login_page():
    """Render login page with professional UI"""
    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0;font-size:2.5rem;">🔐 CAPTCHA Pro</h1>
        <p style="margin:0;font-size:1.2rem;">Professional CAPTCHA Recognition System</p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.container():
        st.markdown('<div class="login-container">', unsafe_allow_html=True)
        st.markdown('<h2 class="section-header" style="text-align:center;">🔑 User Login</h2>', unsafe_allow_html=True)
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username", key="username_input")
            password = st.text_input("Password", type="password", placeholder="Enter your password", key="password_input")
            
            col_login, col_demo = st.columns(2)
            with col_login:
                login_button = st.form_submit_button("🚀 Login", use_container_width=True)
            with col_demo:
                demo_button = st.form_submit_button("👤 Demo Mode", use_container_width=True)
            
            if login_button:
                if username and password:
                    authenticated, role, token = AuthManager.authenticate_user(username, password)
                    if authenticated:
                        st.session_state.user_authenticated = True
                        st.session_state.user_token = token
                        st.session_state.user_info = {"username": username, "role": role}
                        AuthManager.log_activity(username, "login", "Successful login")
                        st.success("✅ Login successful!")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("❌ Invalid username or password")
                else:
                    st.error("❌ Please enter both username and password")
            
            if demo_button:
                st.session_state.user_authenticated = True
                st.session_state.user_info = {"username": "demo", "role": "viewer"}
                st.success("✅ Demo mode activated!")
                time.sleep(1)
                st.rerun()
        
        st.markdown("""
        <div class="demo-credentials">
            <h4>🔍 Demo Credentials</h4>
            <p><b>Admin:</b> username: <code>admin</code> | password: <code>admin123</code></p>
            <p><b>User:</b> username: <code>user</code> | password: <code>user123</code></p>
            <p><b>Viewer:</b> username: <code>viewer</code> | password: <code>viewer123</code></p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

def prediction_page(model):
    """Render CAPTCHA prediction page with professional UI"""
    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0;font-size:2.2rem;">🔍 CAPTCHA Recognition</h1>
        <p style="margin:0;font-size:1.1rem;">Upload images for automated recognition</p>
    </div>
    """, unsafe_allow_html=True)
    
    # File uploader with drag and drop
    with st.container():
        st.markdown('<div class="file-uploader">', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload CAPTCHA images (PNG, JPG, JPEG)", 
            type=["png", "jpg", "jpeg"], 
            accept_multiple_files=True,
            label_visibility="collapsed"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    if uploaded_files:
        st.session_state.uploaded_files = uploaded_files
        
        # Preview uploaded images
        with st.expander("📷 Preview Uploaded Images", expanded=True):
            st.markdown('<div class="card">', unsafe_allow_html=True)
            cols = st.columns(4)
            for i, uploaded_file in enumerate(uploaded_files):
                with cols[i % 4]:
                    st.image(uploaded_file, caption=uploaded_file.name, width=150)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Prediction button
        if st.button("🚀 Predict CAPTCHAs", use_container_width=True):
            st.session_state.predictions = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    # Update progress
                    progress = int((i + 1) / len(uploaded_files) * 100)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing {i+1}/{len(uploaded_files)}: {uploaded_file.name}")
                    
                    # Process image
                    image = Image.open(uploaded_file)
                    image_tensor = transform_image(image)
                    
                    # Predict
                    prediction, confidence = predict_captcha(model, image_tensor)
                    
                    # Store results
                    st.session_state.predictions.append({
                        "filename": uploaded_file.name,
                        "image": image,
                        "prediction": prediction,
                        "confidence": confidence,
                        "difficulty": calculate_difficulty(image)[0]
                    })
                    
                except Exception as e:
                    logger.error(f"Error processing {uploaded_file.name}: {str(e)}")
                    st.session_state.predictions.append({
                        "filename": uploaded_file.name,
                        "error": str(e)
                    })
            
            progress_bar.empty()
            status_text.empty()
            st.success(f"✅ Completed predictions for {len(uploaded_files)} images!")
    
    # Display results
    if "predictions" in st.session_state and st.session_state.predictions:
        st.markdown("### 📊 Prediction Results")
        
        # Export options
        col_export1, col_export2, col_export3 = st.columns(3)
        with col_export1:
            if st.button("📝 Export as CSV", use_container_width=True):
                df = pd.DataFrame([{
                    "Filename": p["filename"],
                    "Prediction": p.get("prediction", "Error"),
                    "Confidence": np.mean(p.get("confidence", [0])),
                    "Difficulty": p.get("difficulty", "Unknown")
                } for p in st.session_state.predictions])
                
                csv = df.to_csv(index=False)
                st.download_button(
                    label="⬇️ Download CSV",
                    data=csv,
                    file_name="captcha_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        with col_export2:
            if st.button("📊 Export as PDF", use_container_width=True):
                pdf_data = generate_pdf_report(
                    [p.get("prediction", "Error") for p in st.session_state.predictions],
                    [p.get("image") for p in st.session_state.predictions if "image" in p],
                    [p.get("confidence", [0]) for p in st.session_state.predictions]
                )
                
                st.download_button(
                    label="⬇️ Download PDF",
                    data=pdf_data,
                    file_name="captcha_report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
        
        with col_export3:
            if st.button("🗑️ Clear Results", use_container_width=True, key="clear_results"):
                st.session_state.predictions = []
                st.rerun()
        
        # Display each prediction
        for pred in st.session_state.predictions:
            with st.container():
                if "error" in pred:
                    st.error(f"Error processing {pred['filename']}: {pred['error']}")
                else:
                    st.markdown(f'<div class="card">', unsafe_allow_html=True)
                    
                    col_img, col_pred = st.columns([1, 2])
                    with col_img:
                        st.image(pred["image"], caption=pred["filename"], width=200)
                    
                    with col_pred:
                        st.markdown(f"**Prediction:** `{pred['prediction']}`")
                        st.markdown(f"**Difficulty:** {pred['difficulty']}")
                        
                        # Confidence bars for each character
                        st.markdown("**Confidence per character:**")
                        for i, conf in enumerate(pred["confidence"]):
                            st.markdown(f"Character {i+1}:")
                            st.markdown(
                                f'<div class="confidence-bar"><div class="confidence-fill" style="width: {conf*100}%"></div></div>',
                                unsafe_allow_html=True
                            )
                            st.markdown(f"{conf:.1%}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)

def statistics_page():
    """Render statistics and analytics page with professional UI"""
    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0;font-size:2.2rem;">📊 Performance Analytics</h1>
        <p style="margin:0;font-size:1.1rem;">Model metrics and system statistics</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Fetch training metrics
    conn = sqlite3.connect('captcha_app.db')
    try:
        metrics_df = pd.read_sql_query("SELECT * FROM training_metrics ORDER BY epoch", conn)
        leaderboard_df = pd.read_sql_query(
            "SELECT username, role, corrections_count FROM users WHERE corrections_count > 0 ORDER BY corrections_count DESC LIMIT 10", 
            conn
        )
        activity_df = pd.read_sql_query(
            "SELECT action, COUNT(*) as count FROM activity_logs GROUP BY action ORDER BY count DESC LIMIT 5",
            conn
        )
    except sqlite3.Error as e:
        st.error(f"Database error: {str(e)}")
        return
    finally:
        conn.close()
    
    # Training metrics visualization
    if not metrics_df.empty:
        st.markdown("### 📈 Training Progress")
        
        tab1, tab2 = st.tabs(["Interactive Chart", "Data Table"])
        
        with tab1:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            
            # Add training metrics
            fig.add_trace(
                go.Scatter(
                    x=metrics_df["epoch"], 
                    y=metrics_df["loss"], 
                    name="Training Loss",
                    line=dict(color='#3498db', width=3)
                ),
                secondary_y=False,
            )
            
            fig.add_trace(
                go.Scatter(
                    x=metrics_df["epoch"], 
                    y=metrics_df["accuracy"], 
                    name="Training Accuracy",
                    line=dict(color='#2ecc71', width=3)
                ),
                secondary_y=True,
            )
            
            # Add validation metrics if available
            if 'val_loss' in metrics_df.columns and 'val_accuracy' in metrics_df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=metrics_df["epoch"], 
                        y=metrics_df["val_loss"], 
                        name="Validation Loss",
                        line=dict(color='#e74c3c', width=3, dash='dot')
                    ),
                    secondary_y=False,
                )
                
                fig.add_trace(
                    go.Scatter(
                        x=metrics_df["epoch"], 
                        y=metrics_df["val_accuracy"], 
                        name="Validation Accuracy",
                        line=dict(color='#f39c12', width=3, dash='dot')
                    ),
                    secondary_y=True,
                )
            
            fig.update_layout(
                title="Training Metrics Over Epochs",
                xaxis_title="Epoch",
                yaxis_title="Loss",
                yaxis2_title="Accuracy",
                template="plotly_white",
                height=500,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                )
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.dataframe(
                metrics_df.style.format({
                    "loss": "{:.4f}",
                    "accuracy": "{:.2%}",
                    "val_loss": "{:.4f}",
                    "val_accuracy": "{:.2%}",
                    "timestamp": lambda x: pd.to_datetime(x).strftime("%Y-%m-%d %H:%M")
                }),
                use_container_width=True
            )
    else:
        st.warning("No training metrics available yet. Train a model first.")
    
    # Leaderboard
    st.markdown("### 🏆 Top Contributors")
    if not leaderboard_df.empty:
        st.dataframe(
            leaderboard_df.style.format({
                "corrections_count": "{:,}"
            }).bar(subset=['corrections_count'], color='#3498db'),
            use_container_width=True
        )
    else:
        st.info("No correction data available for leaderboard.")
    
    # Activity stats
    st.markdown("### 📊 System Activity")
    if not activity_df.empty:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = px.pie(activity_df, values='count', names='action', 
                         color_discrete_sequence=px.colors.sequential.Blues_r,
                         title="Activity Distribution")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.dataframe(
                activity_df.style.format({
                    "count": "{:,}"
                }),
                use_container_width=True
            )
    else:
        st.info("No activity data available yet.")

def tools_page():
    """Render CAPTCHA tools page with professional UI"""
    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0;font-size:2.2rem;">🛠️ CAPTCHA Tools</h1>
        <p style="margin:0;font-size:1.1rem;">Generate and analyze CAPTCHAs</p>
    </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["Generate CAPTCHAs", "Analyze CAPTCHA"])
    
    with tab1:
        st.markdown("### 🖼️ Generate CAPTCHA Images")
        
        # Input fields outside the form
        col_gen1, col_gen2 = st.columns(2)
        with col_gen1:
            num_captchas = st.number_input("Number of CAPTCHAs", min_value=1, max_value=100, value=10)
            captcha_text = st.text_input("Specific Text (leave blank for random)", max_chars=CAPTCHA_LENGTH)
        
        with col_gen2:
            noise_level = st.slider("Noise Level", 0.0, 1.0, 0.3)
            distortion_level = st.slider("Distortion Level", 0.0, 1.0, 0.2)
        
        if st.button("Generate CAPTCHAs", key="generate_captchas", use_container_width=True):
            with st.spinner("Generating CAPTCHAs..."):
                # Create a zip file in memory
                zip_buffer = io.BytesIO()
                with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zip_file:
                    for i in range(num_captchas):
                        # Generate text
                        text = captcha_text if captcha_text else "".join(random.choices(CHARS, k=CAPTCHA_LENGTH))
                        
                        # Create image
                        image = ImageCaptcha(width=200, height=100)
                        img = image.generate_image(text)
                        
                        # Apply noise and distortion
                        if noise_level > 0:
                            img = add_noise(img, noise_level)
                        if distortion_level > 0:
                            img = add_distortion(img, distortion_level)
                        
                        # Save to zip
                        img_bytes = io.BytesIO()
                        img.save(img_bytes, format="PNG")
                        zip_file.writestr(f"captcha_{text}_{i}.png", img_bytes.getvalue())
                
                zip_buffer.seek(0)
                
                # Download button (outside the form)
                st.download_button(
                    label="⬇️ Download CAPTCHAs",
                    data=zip_buffer,
                    file_name="generated_captchas.zip",
                    mime="application/zip",
                    use_container_width=True
                )
    
    with tab2:
        st.markdown("### 🔍 CAPTCHA Analysis")
        
        uploaded_file = st.file_uploader("Upload a CAPTCHA image to analyze", type=["png", "jpg", "jpeg"], key="analyze_captcha")
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(image, caption="Uploaded CAPTCHA", width=300)
                
                # Calculate difficulty
                difficulty, score = calculate_difficulty(image)
                st.metric("Difficulty Level", difficulty, f"Score: {score:.2f}")
            
            with col2:
                st.markdown("#### Edge Detection")
                img_array = np.array(image.convert('L'))
                edges = cv2.Canny(img_array, 100, 200)
                st.image(edges, caption="Edge Detection", use_container_width=True)

def train_page():
    """Render model training page with professional UI"""
    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0;font-size:2.2rem;">🤖 Model Training</h1>
        <p style="margin:0;font-size:1.1rem;">Train and improve CAPTCHA recognition</p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.expander("⚙️ Training Settings", expanded=True):
        col_train1, col_train2 = st.columns(2)
        with col_train1:
            epochs = st.number_input("Epochs", min_value=1, max_value=100, value=10)
            learning_rate = st.number_input("Learning Rate", min_value=1e-5, max_value=1e-1, value=0.001, format="%.5f")
        
        with col_train2:
            batch_size = st.number_input("Batch Size", min_value=8, max_value=128, value=32)
            data_dir = st.text_input("Training Data Directory", value=DEFAULT_DATASET_PATH)
    
    if st.button("🚀 Start Training", use_container_width=True):
        if not os.path.exists(data_dir):
            st.error("Training directory does not exist!")
        else:
            # Placeholder for training progress
            progress_bar = st.progress(0)
            status_text = st.empty()
            metrics_placeholder = st.empty()
            
            def update_progress(epoch, total_epochs, loss, accuracy, val_loss=None, val_accuracy=None):
                progress = int(epoch / total_epochs * 100)
                progress_bar.progress(progress)
                
                status_text.markdown(f"""
                **Epoch {epoch}/{total_epochs}**  
                Training Loss: `{loss:.4f}` | Accuracy: `{accuracy:.2%}`  
                {f"Validation Loss: `{val_loss:.4f}` | Accuracy: `{val_accuracy:.2%}`" if val_loss is not None else ""}
                """)
                
                # Update metrics plot
                conn = sqlite3.connect('captcha_app.db')
                metrics_df = pd.read_sql_query("SELECT * FROM training_metrics ORDER BY epoch", conn)
                conn.close()
                
                if not metrics_df.empty:
                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    
                    fig.add_trace(
                        go.Scatter(
                            x=metrics_df["epoch"], 
                            y=metrics_df["loss"], 
                            name="Training Loss",
                            line=dict(color='#3498db', width=3)
                        ),
                        secondary_y=False,
                    )
                    
                    fig.add_trace(
                        go.Scatter(
                            x=metrics_df["epoch"], 
                            y=metrics_df["accuracy"], 
                            name="Training Accuracy",
                            line=dict(color='#2ecc71', width=3)
                        ),
                        secondary_y=True,
                    )
                    
                    if 'val_loss' in metrics_df.columns and 'val_accuracy' in metrics_df.columns:
                        fig.add_trace(
                            go.Scatter(
                                x=metrics_df["epoch"], 
                                y=metrics_df["val_loss"], 
                                name="Validation Loss",
                                line=dict(color='#e74c3c', width=3, dash='dot')
                            ),
                            secondary_y=False,
                        )
                        
                        fig.add_trace(
                            go.Scatter(
                                x=metrics_df["epoch"], 
                                y=metrics_df["val_accuracy"], 
                                name="Validation Accuracy",
                                line=dict(color='#f39c12', width=3, dash='dot')
                            ),
                            secondary_y=True,
                        )
                    
                    fig.update_layout(
                        title="Training Progress",
                        xaxis_title="Epoch",
                        yaxis_title="Loss",
                        yaxis2_title="Accuracy",
                        template="plotly_white",
                        height=400,
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="right",
                            x=1
                        )
                    )
                    metrics_placeholder.plotly_chart(fig, use_container_width=True)
            
            # Start training in a separate thread to prevent blocking
            def train_thread():
                try:
                    model, metrics = train_model(
                        data_dir,
                        epochs=epochs,
                        learning_rate=learning_rate,
                        batch_size=batch_size,
                        progress_callback=update_progress
                    )
                    
                    if model:
                        st.session_state.current_model = model
                        st.session_state.model_loaded = True
                        st.success("✅ Training completed successfully!")
                        AuthManager.log_activity(st.session_state.user_info["username"], "train_model", f"Trained for {epochs} epochs")
                except Exception as e:
                    st.error(f"Training failed: {str(e)}")
                    logger.error(f"Training error: {str(e)}")
            
            threading.Thread(target=train_thread).start()

def user_management_page():
    """Render user management page with professional UI"""
    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0;font-size:2.2rem;">👥 User Management</h1>
        <p style="margin:0;font-size:1.1rem;">Manage system users and permissions</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Display current users
    conn = sqlite3.connect('captcha_app.db')
    try:
        users_df = pd.read_sql_query("SELECT username, role, created_at, last_login, corrections_count FROM users", conn)
    except sqlite3.Error as e:
        st.error(f"Database error: {str(e)}")
        return
    finally:
        conn.close()
    
    st.dataframe(
        users_df.style.format({
            "created_at": lambda x: pd.to_datetime(x).strftime("%Y-%m-%d"),
            "last_login": lambda x: pd.to_datetime(x).strftime("%Y-%m-%d %H:%M") if x else "Never",
            "corrections_count": "{:,}"
        }),
        use_container_width=True
    )
    
    # Add new user
    with st.expander("➕ Add New User", expanded=True):
        with st.form("add_user_form"):
            new_username = st.text_input("Username", placeholder="Enter username")
            new_password = st.text_input("Password", type="password", placeholder="Enter password")
            confirm_password = st.text_input("Confirm Password", type="password", placeholder="Confirm password")
            new_role = st.selectbox("Role", ["admin", "user", "viewer"])
            
            if st.form_submit_button("Add User", use_container_width=True):
                if new_username and new_password and confirm_password:
                    if new_password != confirm_password:
                        st.error("Passwords do not match!")
                    else:
                        success = AuthManager.create_user(new_username, new_password, new_role)
                        if success:
                            st.success(f"User {new_username} added successfully!")
                            AuthManager.log_activity(st.session_state.user_info["username"], "add_user", f"Added user {new_username}")
                        else:
                            st.error("Username already exists")
                else:
                    st.error("All fields are required")
    
    # Activity logs
    with st.expander("📝 View Activity Logs"):
        conn = sqlite3.connect('captcha_app.db')
        try:
            logs_df = pd.read_sql_query(
                "SELECT a.timestamp, u.username, a.action, a.details FROM activity_logs a LEFT JOIN users u ON a.user_id = u.username ORDER BY a.timestamp DESC LIMIT 100", 
                conn
            )
        except sqlite3.Error as e:
            st.error(f"Database error: {str(e)}")
            return
        finally:
            conn.close()
        
        st.dataframe(
            logs_df.style.format({
                "timestamp": lambda x: pd.to_datetime(x).strftime("%Y-%m-%d %H:%M:%S")
            }),
            use_container_width=True
        )

# -----------------------------
# DATA PROCESSING
# -----------------------------
class CaptchaDataset(Dataset):
    """Dataset loader for CAPTCHA images"""
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
        
        for img_file in self.data_dir.glob("*.png"):
            # Extract label from filename (format: label_*.png)
            label_part = img_file.stem.split('_')[0]
            if len(label_part) == CAPTCHA_LENGTH and all(c in CHARS for c in label_part):
                self.samples.append((img_file, label_part))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('L')
        
        if self.transform:
            image = self.transform(image)
        
        # Convert label to tensor
        label_indices = [char_to_label[c] for c in label]
        label_tensor = torch.tensor(label_indices, dtype=torch.long)
        
        return image, label_tensor

def transform_image(img):
    """Standard image transformation for prediction"""
    transform = transforms.Compose([
        transforms.Resize((50, 100)),
        transforms.ToTensor(),
    ])
    return transform(img.convert("L"))

# -----------------------------
# MODEL TRAINING
# -----------------------------
def train_model(data_dir, epochs=10, learning_rate=0.001, batch_size=32, progress_callback=None):
    """Train CAPTCHA recognition model"""
    # Data loading
    transform = transforms.Compose([
        transforms.Resize((50, 100)),
        transforms.ToTensor(),
    ])
    
    try:
        dataset = CaptchaDataset(data_dir, transform=transform)
    except FileNotFoundError as e:
        logger.error(str(e))
        return None, str(e)
    
    if len(dataset) == 0:
        error_msg = "No valid training data found in directory"
        logger.error(error_msg)
        return None, error_msg
    
    # Split into training and validation sets
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Model setup
    model = CaptchaModel().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    training_metrics = []
    best_accuracy = 0.0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        # Training loop
        for images, labels in train_dataloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # Calculate loss for each character position
            loss = 0
            for i in range(CAPTCHA_LENGTH):
                loss += criterion(outputs[:, i, :], labels[:, i])
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # Calculate accuracy
            predictions = torch.argmax(outputs, dim=2)
            train_correct += (predictions == labels).all(dim=1).sum().item()
            train_total += labels.size(0)
        
        avg_train_loss = train_loss / len(train_dataloader)
        train_accuracy = train_correct / train_total
        
        # Validation loop
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_dataloader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                
                # Calculate loss for each character position
                loss = 0
                for i in range(CAPTCHA_LENGTH):
                    loss += criterion(outputs[:, i, :], labels[:, i])
                
                val_loss += loss.item()
                
                # Calculate accuracy
                predictions = torch.argmax(outputs, dim=2)
                val_correct += (predictions == labels).all(dim=1).sum().item()
                val_total += labels.size(0)
        
        avg_val_loss = val_loss / len(val_dataloader)
        val_accuracy = val_correct / val_total
        
        metrics = {
            'epoch': epoch + 1,
            'loss': avg_train_loss,
            'accuracy': train_accuracy,
            'val_loss': avg_val_loss,
            'val_accuracy': val_accuracy,
            'timestamp': datetime.now()
        }
        training_metrics.append(metrics)
        
        # Save metrics to database
        conn = sqlite3.connect('captcha_app.db')
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO training_metrics (epoch, loss, accuracy, val_loss, val_accuracy) VALUES (?, ?, ?, ?, ?)",
            (epoch + 1, avg_train_loss, train_accuracy, avg_val_loss, val_accuracy)
        )
        conn.commit()
        conn.close()
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), "captcha_model_best.pth")
        
        if progress_callback:
            progress_callback(epoch + 1, epochs, avg_train_loss, train_accuracy, avg_val_loss, val_accuracy)
    
    # Save final model
    torch.save(model.state_dict(), "captcha_model_final.pth")
    return model, training_metrics

# -----------------------------
# PREDICTION & ANALYSIS
# -----------------------------
def predict_captcha(model, image_tensor):
    """Predict CAPTCHA from image tensor"""
    model.eval()
    with torch.no_grad():
        output = model(image_tensor.unsqueeze(0).to(DEVICE))
        probs = F.softmax(output, dim=2)
        confidence = torch.max(probs, 2).values.squeeze(0).cpu().numpy()
        prediction = torch.argmax(probs, 2).squeeze(0).cpu().numpy()
        return labels_to_text(prediction), confidence

def labels_to_text(labels):
    """Convert label indices to text"""
    return ''.join(label_to_char[i] for i in labels)

def calculate_difficulty(image):
    """Calculate CAPTCHA difficulty based on image complexity"""
    img_array = np.array(image.convert('L'))
    
    # Calculate entropy
    hist = cv2.calcHist([img_array], [0], None, [256], [0, 256])
    hist = hist.ravel() / hist.sum()
    entropy = -np.sum(hist * np.log2(hist + 1e-10))
    
    # Calculate edge density
    edges = cv2.Canny(img_array, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    
    # Calculate noise level
    laplacian = cv2.Laplacian(img_array, cv2.CV_64F).var()
    noise_level = min(1.0, laplacian / 1000.0)
    
    # Combine metrics
    difficulty_score = (entropy / 8.0 + edge_density + noise_level) / 3.0
    
    if difficulty_score < 0.3:
        return "Easy", difficulty_score
    elif difficulty_score < 0.6:
        return "Medium", difficulty_score
    else:
        return "Hard", difficulty_score

# -----------------------------
# MAIN APP
# -----------------------------
def main():
    setup_page()
    
    # Initialize session state
    if "user_authenticated" not in st.session_state:
        st.session_state.user_authenticated = False
    if "user_token" not in st.session_state:
        st.session_state.user_token = None
    if "user_info" not in st.session_state:
        st.session_state.user_info = {}
    if "predictions" not in st.session_state:
        st.session_state.predictions = []
    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []
    if "model_loaded" not in st.session_state:
        st.session_state.model_loaded = DEFAULT_MODEL_PATH 
    if "current_model" not in st.session_state:
        st.session_state.current_model = DEFAULT_MODEL_PATH 
    # Check authentication
    if not st.session_state.user_authenticated:
        login_page()
    else:
        # Load model if not already loaded
        if not st.session_state.model_loaded:
            with st.spinner("Loading CAPTCHA recognition model..."):
                st.session_state.current_model = load_model()
                st.session_state.model_loaded = True
        
        # Navigation tabs
        tabs = ["🔍 Predict", "📊 Statistics", "🛠️ Tools"]
        if st.session_state.user_info["role"] in ["admin", "user"]:
            tabs.append("🤖 Train Model")
        if st.session_state.user_info["role"] == "admin":
            tabs.append("👥 User Management")
        
        selected_tab = st.radio("Navigation", tabs, horizontal=True, label_visibility="hidden")
        
        # Render selected page
        if selected_tab == "🔍 Predict":
            if st.session_state.current_model:
                prediction_page(st.session_state.current_model)
            else:
                st.error("No model available for prediction. Please train a model first.")
        elif selected_tab == "📊 Statistics":
            statistics_page()
        elif selected_tab == "🛠️ Tools":
            tools_page()
        elif selected_tab == "🤖 Train Model":
            train_page()
        elif selected_tab == "👥 User Management":
            if st.session_state.user_info["role"] == "admin":
                user_management_page()
            else:
                st.warning("You don't have permission to access this section")
        
        # Logout button in sidebar
        with st.sidebar:
            st.markdown("""
            <div class="user-info-card">
                <p style="margin:0;font-size:0.9rem;">Logged in as: <b>{}</b></p>
                <p style="margin:0;font-size:0.9rem;">Role: <b>{}</b></p>
            </div>
            """.format(
                st.session_state.user_info['username'],
                st.session_state.user_info['role']
            ), unsafe_allow_html=True)
            
            if st.button("🚪 Logout", use_container_width=True, key="logout_button"):
                AuthManager.log_activity(st.session_state.user_info["username"], "logout")
                st.session_state.user_authenticated = False
                st.session_state.user_token = None
                st.session_state.user_info = {}
                st.session_state.predictions = []
                st.session_state.uploaded_files = []
                st.rerun()

if __name__ == "__main__":
    main()