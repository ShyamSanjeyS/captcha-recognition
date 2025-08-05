# captcha_pro_complete.py - Professional CAPTCHA Recognition System
# Complete and Fixed Version

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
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
import io
import zipfile
import logging
import time
import threading
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter
import warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings("ignore", category=FutureWarning)

# -----------------------------
# CONFIGURATION & CONSTANTS
# -----------------------------
CAPTCHA_LENGTH = 5
CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
JWT_SECRET = "captcha-pro-secret-key-2024"
DEFAULT_DATASET_PATH = r"D:\Placements\projects\capcha\Captcha-Recognition-using-CRNN\captcha_images_v2\captcha_images_v2"
DEFAULT_MODEL_PATH = "captcha_model.pth"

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
    """Initialize SQLite database for comprehensive data management"""
    try:
        conn = sqlite3.connect('captcha_pro.db', timeout=30)
        cursor = conn.cursor()
        
        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                predictions_count INTEGER DEFAULT 0,
                accuracy_score REAL DEFAULT 0.0
            )
        ''')
        
        # Add default admin user
        salt = os.urandom(16).hex()
        password_hash = hashlib.pbkdf2_hmac('sha256', 'admin123'.encode(), salt.encode(), 100000).hex()
        try:
            cursor.execute(
                "INSERT OR IGNORE INTO users (username, password_hash, salt, role) VALUES (?, ?, ?, ?)",
                ('admin', password_hash, salt, 'admin')
            )
        except sqlite3.IntegrityError:
            pass
        
        # Predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                filename TEXT NOT NULL,
                actual_text TEXT,
                predicted_text TEXT NOT NULL,
                confidence_scores TEXT,
                processing_time REAL,
                difficulty_level TEXT,
                is_correct BOOLEAN,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Training metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT,
                epoch INTEGER,
                train_loss REAL,
                train_accuracy REAL,
                val_loss REAL,
                val_accuracy REAL,
                learning_rate REAL,
                batch_size INTEGER,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Activity logs table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                action TEXT NOT NULL,
                details TEXT,
                ip_address TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info("Database initialized successfully")
    except sqlite3.Error as e:
        logger.error(f"Database initialization error: {str(e)}")

# Initialize database on startup
init_database()

# -----------------------------
# MODEL ARCHITECTURE (Compatible with your trained model)
# -----------------------------
class CaptchaModel(nn.Module):
    """Simple CNN model compatible with your trained model"""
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
# AUTHENTICATION SYSTEM
# -----------------------------
class AuthManager:
    @staticmethod
    def hash_password(password: str, salt: str) -> str:
        return hashlib.pbkdf2_hmac('sha256', password.encode(), salt.encode(), 100000).hex()
    
    @staticmethod
    def generate_token(username: str, role: str) -> str:
        payload = {
            'username': username,
            'role': role,
            'exp': datetime.now(timezone.utc) + timedelta(hours=24)
        }
        return jwt.encode(payload, JWT_SECRET, algorithm='HS256')
    
    @staticmethod
    def authenticate_user(username: str, password: str) -> tuple:
        conn = sqlite3.connect('captcha_pro.db')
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
            conn = sqlite3.connect('captcha_pro.db')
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
    def log_activity(user_id: str, action: str, details: str = "", ip_address: str = ""):
        conn = sqlite3.connect('captcha_pro.db')
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO activity_logs (user_id, action, details, ip_address) VALUES (?, ?, ?, ?)",
            (user_id, action, details, ip_address)
        )
        conn.commit()
        conn.close()

# -----------------------------
# MODEL MANAGER
# -----------------------------
class ModelManager:
    def __init__(self):
        self.model = None
        self.model_loaded = False
    
    def load_model(self, model_path=DEFAULT_MODEL_PATH):
        """Load model with comprehensive error handling"""
        try:
            if not os.path.exists(model_path):
                logger.error(f"Model file not found: {model_path}")
                return False
            
            self.model = CaptchaModel().to(DEVICE)
            
            # Load model state
            checkpoint = torch.load(model_path, map_location=DEVICE)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.eval()
            self.model_loaded = True
            logger.info(f"Successfully loaded model: {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model {model_path}: {str(e)}")
            self.model_loaded = False
            return False
    
    def predict_with_confidence(self, image_tensor):
        """Enhanced prediction with confidence analysis"""
        if not self.model_loaded:
            return None, None, None
        
        start_time = time.time()
        
        self.model.eval()
        with torch.no_grad():
            output = self.model(image_tensor.unsqueeze(0).to(DEVICE))
            probs = F.softmax(output, dim=2)
            
            # Get predictions and confidence
            confidence_values = torch.max(probs, 2).values.squeeze(0).cpu().numpy()
            predictions = torch.argmax(probs, 2).squeeze(0).cpu().numpy()
            
            # Calculate additional metrics
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=2).squeeze(0).cpu().numpy()
            avg_confidence = np.mean(confidence_values)
            prediction_uncertainty = np.mean(entropy)
            
        processing_time = time.time() - start_time
        predicted_text = ''.join([label_to_char[i] for i in predictions])
        
        return predicted_text, confidence_values, {
            'avg_confidence': avg_confidence,
            'uncertainty': prediction_uncertainty,
            'processing_time': processing_time
        }

# Initialize global model manager
model_manager = ModelManager()

# -----------------------------
# IMAGE PROCESSING
# -----------------------------
class ImageProcessor:
    @staticmethod
    def preprocess_image(image, enhance=True):
        """Advanced image preprocessing"""
        if enhance:
            # Convert to grayscale if needed
            if image.mode != 'L':
                image = image.convert('L')
            
            # Enhance contrast
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.5)
            
            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.2)
            
            # Noise reduction using OpenCV
            img_array = np.array(image)
            denoised = cv2.fastNlMeansDenoising(img_array)
            image = Image.fromarray(denoised)
        
        return image
    
    @staticmethod
    def calculate_complexity_score(image):
        """Calculate image complexity for difficulty assessment"""
        img_array = np.array(image.convert('L'))
        
        # Edge density
        edges = cv2.Canny(img_array, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Histogram entropy
        hist = cv2.calcHist([img_array], [0], None, [256], [0, 256])
        hist = hist.ravel() / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        
        # Combine metrics
        complexity = (edge_density * 0.6 + entropy / 8 * 0.4)
        
        return min(1.0, complexity)

# -----------------------------
# PROFESSIONAL STYLING
# -----------------------------
def apply_professional_css():
    """Apply comprehensive professional styling"""
    st.markdown("""
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        :root {
            --primary-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            --secondary-gradient: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            --success-gradient: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            --warning-gradient: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
            --dark-gradient: linear-gradient(135deg, #2c3e50 0%, #3498db 100%);
            
            --bg-primary: #f8fafc;
            --bg-secondary: #ffffff;
            --bg-accent: #e2e8f0;
            --text-primary: #1e293b;
            --text-secondary: #64748b;
            --text-accent: #3b82f6;
            --border-color: #e2e8f0;
            --shadow-sm: 0 1px 2px 0 rgb(0 0 0 / 0.05);
            --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.1);
            --shadow-lg: 0 10px 15px -3px rgb(0 0 0 / 0.1);
            --shadow-xl: 0 20px 25px -5px rgb(0 0 0 / 0.1);
        }
        
        /* Global Styles */
        .main {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
        }
        
        /* Header Styles */
        .hero-header {
            background: var(--primary-gradient);
            padding: 3rem 2rem;
            border-radius: 20px;
            color: white;
            text-align: center;
            margin-bottom: 2rem;
            box-shadow: var(--shadow-xl);
            position: relative;
            overflow: hidden;
        }
        
        .hero-title {
            font-size: 3rem;
            font-weight: 700;
            margin: 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            position: relative;
            z-index: 1;
        }
        
        .hero-subtitle {
            font-size: 1.25rem;
            font-weight: 400;
            margin: 1rem 0 0 0;
            opacity: 0.9;
            position: relative;
            z-index: 1;
        }
        
        /* Card Styles */
        .glass-card {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 16px;
            padding: 2rem;
            margin-bottom: 2rem;
            box-shadow: var(--shadow-lg);
            transition: all 0.3s ease;
        }
        
        .glass-card:hover {
            transform: translateY(-2px);
            box-shadow: var(--shadow-xl);
        }
        
        .metric-card {
            background: var(--bg-secondary);
            border-radius: 12px;
            padding: 1.5rem;
            text-align: center;
            border: 1px solid var(--border-color);
            box-shadow: var(--shadow-sm);
            transition: all 0.3s ease;
        }
        
        .metric-card:hover {
            transform: translateY(-1px);
            box-shadow: var(--shadow-md);
        }
        
        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0;
        }
        
        .metric-label {
            font-size: 0.875rem;
            color: var(--text-secondary);
            margin: 0.5rem 0 0 0;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        
        /* Button Styles */
        .stButton > button {
            background: var(--primary-gradient);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.75rem 2rem;
            font-weight: 600;
            font-family: 'Inter', sans-serif;
            transition: all 0.3s ease;
            box-shadow: var(--shadow-md);
            width: 100%;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: var(--shadow-lg);
        }
        
        /* Confidence Bars */
        .confidence-container {
            margin: 0.5rem 0;
        }
        
        .confidence-bar {
            background: var(--bg-accent);
            border-radius: 6px;
            height: 20px;
            overflow: hidden;
            position: relative;
        }
        
        .confidence-fill {
            height: 100%;
            border-radius: 6px;
            transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
        }
        
        .confidence-high { background: linear-gradient(90deg, #10b981, #34d399); }
        .confidence-medium { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
        .confidence-low { background: linear-gradient(90deg, #ef4444, #f87171); }
        
        /* Message Styles */
        .success-message {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(52, 211, 153, 0.1) 100%);
            border-left: 4px solid #10b981;
            border-radius: 8px;
            padding: 1rem;
            margin: 1rem 0;
            color: #065f46;
        }
        
        .error-message {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.1) 0%, rgba(248, 113, 113, 0.1) 100%);
            border-left: 4px solid #ef4444;
            border-radius: 8px;
            padding: 1rem;
            margin: 1rem 0;
            color: #7f1d1d;
        }
        
        .warning-message {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.1) 0%, rgba(251, 191, 36, 0.1) 100%);
            border-left: 4px solid #f59e0b;
            border-radius: 8px;
            padding: 1rem;
            margin: 1rem 0;
            color: #78350f;
        }
        
        /* Responsive Design */
        @media (max-width: 768px) {
            .hero-title { font-size: 2rem; }
            .hero-subtitle { font-size: 1rem; }
            .glass-card { padding: 1rem; }
        }
    </style>
    """, unsafe_allow_html=True)

# -----------------------------
# UI COMPONENTS
# -----------------------------
def setup_page():
    """Configure Streamlit page with professional settings"""
    st.set_page_config(
        page_title="CAPTCHA Pro - AI Recognition System",
        page_icon="🔐",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            'Get Help': 'mailto:support@captchapro.com',
            'Report a bug': 'mailto:bugs@captchapro.com',
            'About': "CAPTCHA Pro - Professional AI-powered CAPTCHA Recognition System"
        }
    )
    apply_professional_css()

def show_hero_header(title, subtitle):
    """Display animated hero header"""
    st.markdown(f"""
    <div class="hero-header">
        <h1 class="hero-title">{title}</h1>
        <p class="hero-subtitle">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def show_metrics_row(metrics):
    """Display metrics in a professional row layout"""
    cols = st.columns(len(metrics))
    for i, (label, value, delta) in enumerate(metrics):
        with cols[i]:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-value">{value}</p>
                <p class="metric-label">{label}</p>
                {f'<p style="color: {"green" if delta > 0 else "red"}; font-size: 0.8rem;">{"↗" if delta > 0 else "↘"} {abs(delta):.1%}</p>' if delta is not None else ''}
            </div>
            """, unsafe_allow_html=True)

def show_confidence_bars(confidences, predictions):
    """Display enhanced confidence visualization"""
    for i, (conf, pred) in enumerate(zip(confidences, predictions)):
        confidence_class = "confidence-high" if conf > 0.8 else "confidence-medium" if conf > 0.6 else "confidence-low"
        st.markdown(f"""
        <div class="confidence-container">
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="font-weight: 500;">Character {i+1}: {pred}</span>
                <span style="font-weight: 600; color: {'#10b981' if conf > 0.8 else '#f59e0b' if conf > 0.6 else '#ef4444'};">{conf:.1%}</span>
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill {confidence_class}" style="width: {conf*100}%"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# -----------------------------
# LOGIN & AUTHENTICATION PAGE
# -----------------------------
def login_page():
    """Professional login interface with enhanced security"""
    show_hero_header("🔐 CAPTCHA Pro", "Professional AI-Powered CAPTCHA Recognition System")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        
        st.markdown("### 🔑 Secure Login")
        
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("👤 Username", placeholder="Enter your username")
            password = st.text_input("🔒 Password", type="password", placeholder="Enter your password")
            
            col_login, col_demo = st.columns(2)
            with col_login:
                login_btn = st.form_submit_button("🚀 Login", use_container_width=True)
            with col_demo:
                demo_btn = st.form_submit_button("👁️ Demo Mode", use_container_width=True)
            
            if login_btn:
                if username and password:
                    with st.spinner("Authenticating..."):
                        authenticated, role, token = AuthManager.authenticate_user(username, password)
                        if authenticated:
                            st.session_state.user_authenticated = True
                            st.session_state.user_token = token
                            st.session_state.user_info = {"username": username, "role": role}
                            AuthManager.log_activity(username, "login", "Successful authentication")
                            st.success("✅ Login successful! Redirecting...")
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error("❌ Invalid credentials. Please try again.")
                else:
                    st.warning("⚠️ Please fill in all fields.")
            
            if demo_btn:
                st.session_state.user_authenticated = True
                st.session_state.user_info = {"username": "demo_user", "role": "demo"}
                st.success("✅ Demo mode activated!")
                time.sleep(1)
                st.rerun()
        
        # Demo credentials info
        st.markdown("""
        <div style="background: linear-gradient(135deg, rgba(59, 130, 246, 0.1) 0%, rgba(147, 197, 253, 0.1) 100%); 
                    border-radius: 12px; padding: 1.5rem; margin-top: 2rem; border: 1px solid rgba(59, 130, 246, 0.2);">
            <h4 style="margin: 0 0 1rem 0; color: #1e40af;">🎯 Demo Credentials</h4>
            <p><strong>Admin:</strong> <code>admin</code> / <code>admin123</code></p>
            <p><strong>Features:</strong> Full access to all system capabilities</p>
            <p style="margin: 0;"><strong>Demo Mode:</strong> View-only access for testing</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# PREDICTION PAGE
# -----------------------------
def prediction_page():
    """Enhanced prediction interface with real-time processing"""
    show_hero_header("🔍 CAPTCHA Recognition", "Upload and analyze CAPTCHA images with AI precision")
    
    # Check if model is loaded
    if not model_manager.model_loaded:
        with st.spinner("Loading AI model..."):
            success = model_manager.load_model()
            if not success:
                st.error("❌ Failed to load the trained model. Please ensure 'captcha_model.pth' exists in the current directory.")
                st.info("💡 You can train a new model using the 'Train Model' tab.")
                return
    
    # File upload section
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📤 Upload CAPTCHA Images")
    
    uploaded_files = st.file_uploader(
        "Choose CAPTCHA images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        help="Supported formats: PNG, JPG, JPEG. You can upload multiple files at once."
    )
    
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) uploaded successfully!")
        
        # Processing options
        col1, col2, col3 = st.columns(3)
        with col1:
            enhance_images = st.checkbox("🎨 Enhance Images", value=True, help="Apply image enhancement for better accuracy")
        with col2:
            batch_process = st.checkbox("⚡ Batch Processing", value=len(uploaded_files) > 5, help="Process multiple images simultaneously")
        with col3:
            save_results = st.checkbox("💾 Save Results", value=True, help="Save predictions to database")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Prediction button
    if uploaded_files and st.button("🚀 Analyze CAPTCHAs", use_container_width=True, type="primary"):
        results = process_captcha_batch(uploaded_files, enhance_images, batch_process, save_results)
        display_prediction_results(results)

def process_captcha_batch(uploaded_files, enhance_images, batch_process, save_results):
    """Process multiple CAPTCHA images with progress tracking"""
    results = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    metrics_placeholder = st.empty()
    
    total_files = len(uploaded_files)
    start_time = time.time()
    
    for i, uploaded_file in enumerate(uploaded_files):
        try:
            # Update progress
            progress = (i + 1) / total_files
            progress_bar.progress(progress)
            status_text.text(f"Processing {i+1}/{total_files}: {uploaded_file.name}")
            
            # Load and preprocess image
            # Change image loading to:
            image = Image.open(uploaded_file).convert('L')
            original_image = image.copy()
            
            if enhance_images:
                image = ImageProcessor.preprocess_image(image)
            
            # Transform for model
            transform = transforms.Compose([
                transforms.Resize((50, 100)),
                transforms.ToTensor(),
            ])
            image_tensor = transform(image)
            
            # Predict
            prediction, confidences, metrics = model_manager.predict_with_confidence(image_tensor)
            
            # Calculate difficulty
            complexity = ImageProcessor.calculate_complexity_score(original_image)
            difficulty = "Hard" if complexity > 0.7 else "Medium" if complexity > 0.4 else "Easy"
            
            # Store results
            result = {
                'filename': uploaded_file.name,
                'original_image': original_image,
                'processed_image': image,
                'prediction': prediction,
                'confidences': confidences,
                'avg_confidence': metrics['avg_confidence'],
                'uncertainty': metrics['uncertainty'],
                'processing_time': metrics['processing_time'],
                'difficulty': difficulty,
                'complexity_score': complexity
            }
            
            results.append(result)
            
            # Save to database if requested
            if save_results:
                save_prediction_to_db(result)
            
            # Update real-time metrics
            avg_confidence = np.mean([r['avg_confidence'] for r in results])
            avg_time = np.mean([r['processing_time'] for r in results])
            
            metrics_placeholder.markdown(f"""
            **Real-time Metrics:**
            - Average Confidence: {avg_confidence:.1%}
            - Average Processing Time: {avg_time:.3f}s
            - Completed: {i+1}/{total_files}
            """)
            
        except Exception as e:
            logger.error(f"Error processing {uploaded_file.name}: {str(e)}")
            results.append({
                'filename': uploaded_file.name,
                'error': str(e)
            })
    
    # Final cleanup
    progress_bar.empty()
    status_text.empty()
    metrics_placeholder.empty()
    
    total_time = time.time() - start_time
    st.success(f"✅ Batch processing completed in {total_time:.2f} seconds!")
    
    return results

def display_prediction_results(results):
    """Display comprehensive prediction results with analytics"""
    if not results:
        return
    
    # Summary metrics
    successful_results = [r for r in results if 'error' not in r]
    if successful_results:
        avg_confidence = np.mean([r['avg_confidence'] for r in successful_results])
        avg_time = np.mean([r['processing_time'] for r in successful_results])
        difficulty_dist = Counter([r['difficulty'] for r in successful_results])
        
        show_metrics_row([
            ("Total Processed", len(results), None),
            ("Success Rate", f"{len(successful_results)/len(results):.1%}", None),
            ("Avg Confidence", f"{avg_confidence:.1%}", None),
            ("Avg Time", f"{avg_time:.3f}s", None)
        ])
    
    # Export options
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("📊 Export CSV", use_container_width=True):
            export_results_csv(results)
    with col2:
        if st.button("📈 Analytics Report", use_container_width=True):
            show_analytics_dashboard(results)
    with col3:
        if st.button("🔄 Reprocess Failed", use_container_width=True):
            reprocess_failed_images(results)
    with col4:
        if st.button("🗑️ Clear Results", use_container_width=True):
            st.session_state.prediction_results = []
            st.rerun()
    
    # Individual results
    st.markdown("### 📋 Detailed Results")
    
    for i, result in enumerate(results):
        with st.expander(f"📄 {result['filename']}", expanded=i < 3):
            if 'error' in result:
                st.error(f"❌ Processing failed: {result['error']}")
            else:
                col_img, col_details = st.columns([1, 2])
                
                with col_img:
                    st.image(result['original_image'], caption="Original", use_column_width=True)
                    if result.get('processed_image'):
                        st.image(result['processed_image'], caption="Enhanced", use_column_width=True)
                
                with col_details:
                    st.markdown(f"""
                    **🎯 Prediction:** `{result['prediction']}`
                    
                    **📊 Metrics:**
                    - Average Confidence: {result['avg_confidence']:.1%}
                    - Uncertainty Score: {result['uncertainty']:.3f}
                    - Processing Time: {result['processing_time']:.3f}s
                    - Difficulty Level: {result['difficulty']}
                    - Complexity Score: {result['complexity_score']:.3f}
                    """)
                    
                    st.markdown("**🎯 Character Confidence:**")
                    show_confidence_bars(result['confidences'], result['prediction'])

def save_prediction_to_db(result):
    """Save prediction results to database"""
    try:
        conn = sqlite3.connect('captcha_pro.db')
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO predictions (
                user_id, filename, predicted_text, confidence_scores,
                processing_time, difficulty_level, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            st.session_state.user_info.get('username', 'anonymous'),
            result['filename'],
            result['prediction'],
            ','.join([f"{c:.3f}" for c in result['confidences']]),
            result['processing_time'],
            result['difficulty'],
            datetime.now()
        ))
        
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Error saving prediction to database: {str(e)}")

def export_results_csv(results):
    """Export results to CSV format"""
    try:
        data = []
        for result in results:
            if 'error' not in result:
                data.append({
                    'Filename': result['filename'],
                    'Prediction': result['prediction'],
                    'Average Confidence': result['avg_confidence'],
                    'Processing Time (s)': result['processing_time'],
                    'Difficulty': result['difficulty'],
                    'Complexity Score': result['complexity_score']
                })
        
        df = pd.DataFrame(data)
        csv = df.to_csv(index=False)
        
        st.download_button(
            label="📥 Download CSV Report",
            data=csv,
            file_name=f"captcha_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    except Exception as e:
        st.error(f"Error exporting CSV: {str(e)}")

def show_analytics_dashboard(results):
    """Display analytics dashboard for results"""
    if not results:
        return
    
    successful_results = [r for r in results if 'error' not in r]
    
    if not successful_results:
        st.warning("No successful predictions to analyze.")
        return
    
    st.markdown("### 📊 Analytics Dashboard")
    
    # Create visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Confidence distribution
        confidences = [r['avg_confidence'] for r in successful_results]
        fig_conf = px.histogram(
            x=confidences, 
            title="Confidence Score Distribution",
            labels={'x': 'Confidence Score', 'y': 'Count'},
            color_discrete_sequence=['#667eea']
        )
        fig_conf.update_layout(template="plotly_white")
        st.plotly_chart(fig_conf, use_container_width=True)
    
    with col2:
        # Difficulty distribution
        difficulties = [r['difficulty'] for r in successful_results]
        difficulty_counts = Counter(difficulties)
        fig_diff = px.pie(
            values=list(difficulty_counts.values()),
            names=list(difficulty_counts.keys()),
            title="Difficulty Level Distribution",
            color_discrete_sequence=['#10b981', '#f59e0b', '#ef4444']
        )
        fig_diff.update_layout(template="plotly_white")
        st.plotly_chart(fig_diff, use_container_width=True)
    
    # Processing time analysis
    processing_times = [r['processing_time'] for r in successful_results]
    fig_time = px.scatter(
        x=range(len(processing_times)),
        y=processing_times,
        title="Processing Time Analysis",
        labels={'x': 'Image Index', 'y': 'Processing Time (s)'},
        color=processing_times,
        color_continuous_scale='viridis'
    )
    fig_time.update_layout(template="plotly_white")
    st.plotly_chart(fig_time, use_container_width=True)

def reprocess_failed_images(results):
    """Reprocess failed images with different settings"""
    failed_results = [r for r in results if 'error' in r]
    
    if not failed_results:
        st.info("No failed images to reprocess.")
        return
    
    st.markdown(f"### 🔄 Reprocessing {len(failed_results)} failed images...")
    st.info("Reprocessing feature will be implemented in the next update.")

# -----------------------------
# TRAINING PAGE
# -----------------------------
class CaptchaDataset(Dataset):
    """Dataset class for CAPTCHA training"""
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
        
        # Load samples
        for img_file in self.data_dir.glob("*.png"):
            # Extract label from filename
            filename = img_file.stem
            if len(filename) >= CAPTCHA_LENGTH:
                label = filename[:CAPTCHA_LENGTH].lower()
                if all(c in CHARS for c in label):
                    self.samples.append((img_file, label))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('L')  # Ensure grayscale
    
        if self.transform:
            image = self.transform(image)
    
        label_indices = [char_to_label[c] for c in label]
        label_tensor = torch.tensor(label_indices, dtype=torch.long)
    
        return image, label_tensor

def training_page():
    """Advanced model training interface"""
    show_hero_header("🤖 AI Model Training", "Train and optimize CAPTCHA recognition models")
    
    # Training configuration
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### ⚙️ Training Configuration")
    
    col1, col2 = st.columns(2)
    with col1:
        model_name = st.text_input("🏷️ Model Name", value=f"captcha_model_{datetime.now().strftime('%Y%m%d_%H%M')}")
        epochs = st.number_input("🔄 Epochs", min_value=1, max_value=200, value=20)
        learning_rate = st.number_input("📈 Learning Rate", min_value=1e-6, max_value=1e-1, value=0.001, format="%.6f")
        batch_size = st.selectbox("📦 Batch Size", [8, 16, 32, 64, 128], index=2)
    
    with col2:
        data_augmentation = st.checkbox("🎨 Data Augmentation", value=True)
        early_stopping = st.checkbox("⏹️ Early Stopping", value=True)
        save_checkpoints = st.checkbox("💾 Save Checkpoints", value=True)
        dataset_path = st.text_input("📁 Dataset Path", value=DEFAULT_DATASET_PATH)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Start training
    if st.button("🚀 Start Training", use_container_width=True, type="primary"):
        if not os.path.exists(dataset_path):
            st.error("❌ Dataset path does not exist!")
            return
        
        train_model_advanced(
            model_name, epochs, learning_rate, batch_size,
            dataset_path, data_augmentation, early_stopping, save_checkpoints
        )

def train_model_advanced(model_name, epochs, learning_rate, batch_size, dataset_path,
                        data_augmentation, early_stopping, save_checkpoints):
    """Advanced model training with comprehensive monitoring"""
    
    progress_container = st.container()
    metrics_container = st.container()
    
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
        epoch_metrics = st.empty()
    
    try:
        # Data loading with augmentation
        if data_augmentation:
            train_transform = transforms.Compose([
                transforms.Resize((50, 100)),
                transforms.RandomRotation(degrees=5),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
            ])
        else:
            train_transform = transforms.Compose([
                transforms.Resize((50, 100)),
                transforms.ToTensor(),
            ])
        
        # Load dataset
        full_dataset = CaptchaDataset(dataset_path, train_transform)
        
        if len(full_dataset) == 0:
            st.error("❌ No valid training data found in the dataset directory!")
            return
        
        # Split dataset
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
        
        # Data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Model
        model = CaptchaModel().to(DEVICE)
        
        # Optimizer and loss
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        # Training variables
        best_val_accuracy = 0.0
        patience_counter = 0
        training_history = []
        
        status_text.text("🚀 Starting training...")
        
        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (images, labels) in enumerate(train_loader):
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
                
                # Update progress within epoch
                batch_progress = (batch_idx + 1) / len(train_loader)
                overall_progress = (epoch + batch_progress) / epochs
                progress_bar.progress(overall_progress)
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    outputs = model(images)
                    
                    loss = 0
                    for i in range(CAPTCHA_LENGTH):
                        loss += criterion(outputs[:, i, :], labels[:, i])
                    
                    val_loss += loss.item()
                    
                    predictions = torch.argmax(outputs, dim=2)
                    val_correct += (predictions == labels).all(dim=1).sum().item()
                    val_total += labels.size(0)
            
            # Calculate metrics
            train_accuracy = train_correct / train_total
            val_accuracy = val_correct / val_total
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            # Update display
            status_text.text(f"Epoch {epoch+1}/{epochs} - Training...")
            epoch_metrics.markdown(f"""
            **Epoch {epoch+1}/{epochs}**
            - Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.2%}
            - Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.2%}
            - Learning Rate: {optimizer.param_groups[0]['lr']:.6f}
            """)
            
            # Save metrics to database
            save_training_metrics_to_db(model_name, epoch+1, avg_train_loss, train_accuracy, 
                                      avg_val_loss, val_accuracy, learning_rate, batch_size)
            
            # Track history
            training_history.append({
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'train_accuracy': train_accuracy,
                'val_loss': avg_val_loss,
                'val_accuracy': val_accuracy
            })
            
            # Early stopping check
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                patience_counter = 0
                
                # Save best model
                if save_checkpoints:
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'epoch': epoch,
                        'val_accuracy': val_accuracy,
                        'training_config': {
                            'model_name': model_name,
                            'learning_rate': learning_rate,
                            'batch_size': batch_size
                        }
                    }, f"{model_name}_best.pth")
            else:
                patience_counter += 1
            
            # Check early stopping
            if early_stopping and patience_counter >= 7:
                st.warning(f"⏹️ Early stopping triggered after {epoch+1} epochs")
                break
            
            # Update progress visualization
            if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                update_training_visualization(training_history, metrics_container)
        
        # Training completed
        progress_bar.progress(1.0)
        status_text.text("✅ Training completed!")
        
        # Save final model
        torch.save(model.state_dict(), f"{model_name}_final.pth")
        
        # Update model manager
        model_manager.model = model
        model_manager.model_loaded = True
        
        st.success(f"🎉 Training completed! Best validation accuracy: {best_val_accuracy:.2%}")
        
        # Log training completion
        AuthManager.log_activity(
            st.session_state.user_info.get('username', 'anonymous'),
            'model_training',
            f"Trained model {model_name} for {epoch+1} epochs with {best_val_accuracy:.2%} accuracy"
        )
        
    except Exception as e:
        st.error(f"❌ Training failed: {str(e)}")
        logger.error(f"Training error: {str(e)}")

def save_training_metrics_to_db(model_name, epoch, train_loss, train_accuracy, val_loss, val_accuracy, learning_rate, batch_size):
    """Save training metrics to database"""
    try:
        conn = sqlite3.connect('captcha_pro.db')
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO training_metrics (
                model_name, epoch, train_loss, train_accuracy, val_loss, val_accuracy, learning_rate, batch_size
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (model_name, epoch, train_loss, train_accuracy, val_loss, val_accuracy, learning_rate, batch_size))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Error saving training metrics: {str(e)}")

def update_training_visualization(history, container):
    """Update real-time training visualization"""
    if not history:
        return
    
    df = pd.DataFrame(history)
    
    with container:
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Training Progress - Loss', 'Training Progress - Accuracy'),
            vertical_spacing=0.1
        )
        
        # Loss plot
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['train_loss'], name='Train Loss', 
                      line=dict(color='#3498db', width=3)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['val_loss'], name='Val Loss', 
                      line=dict(color='#e74c3c', width=3, dash='dot')),
            row=1, col=1
        )
        
        # Accuracy plot
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['train_accuracy'], name='Train Accuracy', 
                      line=dict(color='#2ecc71', width=3)),
            row=2, col=1
        )
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['val_accuracy'], name='Val Accuracy', 
                      line=dict(color='#f39c12', width=3, dash='dot')),
            row=2, col=1
        )
        
        fig.update_layout(height=600, showlegend=True, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# STATISTICS PAGE
# -----------------------------
def statistics_page():
    """Display comprehensive statistics and analytics"""
    show_hero_header("📊 Performance Analytics", "Comprehensive system performance metrics and insights")
    
    # Fetch data from database
    conn = sqlite3.connect('captcha_pro.db')
    try:
        # Training metrics
        training_df = pd.read_sql_query(
            "SELECT * FROM training_metrics ORDER BY timestamp DESC LIMIT 100", conn
        )
        
        # Prediction statistics
        predictions_df = pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 100", conn
        )
        
        # User activity
        activity_df = pd.read_sql_query(
            "SELECT action, COUNT(*) as count FROM activity_logs GROUP BY action ORDER BY count DESC", conn
        )
        
    except sqlite3.Error as e:
        st.error(f"Database error: {str(e)}")
        return
    finally:
        conn.close()
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_predictions = len(predictions_df)
        st.metric("Total Predictions", total_predictions)
    
    with col2:
        if not predictions_df.empty:
            avg_confidence = predictions_df['confidence_scores'].apply(
                lambda x: np.mean([float(c) for c in x.split(',')]) if x else 0
            ).mean()
            st.metric("Avg Confidence", f"{avg_confidence:.1%}")
        else:
            st.metric("Avg Confidence", "N/A")
    
    with col3:
        if not predictions_df.empty:
            avg_time = predictions_df['processing_time'].mean()
            st.metric("Avg Processing Time", f"{avg_time:.3f}s")
        else:
            st.metric("Avg Processing Time", "N/A")
    
    with col4:
        total_users = len(pd.read_sql_query("SELECT DISTINCT user_id FROM activity_logs", 
                                          sqlite3.connect('captcha_pro.db')))
        st.metric("Active Users", total_users)
    
    # Training progress visualization
    if not training_df.empty:
        st.markdown("### 📈 Training Progress")
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Loss Over Time', 'Accuracy Over Time'),
            vertical_spacing=0.1
        )
        
        fig.add_trace(
            go.Scatter(x=training_df['epoch'], y=training_df['train_loss'], 
                      name='Train Loss', line=dict(color='#3498db')),
            row=1, col=1
        )
        
        if 'val_loss' in training_df.columns:
            fig.add_trace(
                go.Scatter(x=training_df['epoch'], y=training_df['val_loss'], 
                          name='Val Loss', line=dict(color='#e74c3c', dash='dot')),
                row=1, col=1
            )
        
        fig.add_trace(
            go.Scatter(x=training_df['epoch'], y=training_df['train_accuracy'], 
                      name='Train Accuracy', line=dict(color='#2ecc71')),
            row=2, col=1
        )
        
        if 'val_accuracy' in training_df.columns:
            fig.add_trace(
                go.Scatter(x=training_df['epoch'], y=training_df['val_accuracy'], 
                          name='Val Accuracy', line=dict(color='#f39c12', dash='dot')),
                row=2, col=1
            )
        
        fig.update_layout(height=600, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    
    # Activity distribution
    if not activity_df.empty:
        st.markdown("### 🔄 System Activity")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = px.pie(activity_df, values='count', names='action',
                        title="Activity Distribution",
                        color_discrete_sequence=px.colors.sequential.Blues_r)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.dataframe(activity_df, use_container_width=True)

# -----------------------------
# TOOLS PAGE
# -----------------------------
def tools_page():
    """Advanced CAPTCHA tools and utilities"""
    show_hero_header("🛠️ CAPTCHA Tools", "Advanced tools for CAPTCHA generation and analysis")
    
    tab1, tab2, tab3 = st.tabs(["🖼️ Generate CAPTCHAs", "🔍 Analyze CAPTCHA", "📊 Batch Analysis"])
    
    with tab1:
        st.markdown("### 🎨 CAPTCHA Generator")
        
        col1, col2 = st.columns(2)
        with col1:
            num_captchas = st.number_input("Number of CAPTCHAs", min_value=1, max_value=100, value=10)
            captcha_text = st.text_input("Custom Text (optional)", max_chars=CAPTCHA_LENGTH)
        
        with col2:
            noise_level = st.slider("Noise Level", 0.0, 1.0, 0.3)
            distortion = st.slider("Distortion", 0.0, 1.0, 0.2)
        
        if st.button("🚀 Generate CAPTCHAs", use_container_width=True):
            generate_captcha_batch(num_captchas, captcha_text, noise_level, distortion)
    
    with tab2:
        st.markdown("### 🔍 Single CAPTCHA Analysis")
        
        uploaded_file = st.file_uploader("Upload CAPTCHA for analysis", type=["png", "jpg", "jpeg"])
        
        if uploaded_file:
            analyze_single_captcha(uploaded_file)
    
    with tab3:
        st.markdown("### 📊 Batch CAPTCHA Analysis")
        
        uploaded_files = st.file_uploader(
            "Upload multiple CAPTCHAs for batch analysis", 
            type=["png", "jpg", "jpeg"], 
            accept_multiple_files=True
        )
        
        if uploaded_files:
            analyze_captcha_batch(uploaded_files)

def generate_captcha_batch(num_captchas, custom_text, noise_level, distortion):
    """Generate batch of CAPTCHA images"""
    try:
        # Create zip file in memory
        zip_buffer = io.BytesIO()
        
        with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zip_file:
            progress_bar = st.progress(0)
            
            for i in range(num_captchas):
                # Generate text
                if custom_text:
                    text = custom_text
                else:
                    text = ''.join(random.choices(CHARS, k=CAPTCHA_LENGTH))
                
                # Create basic CAPTCHA image (simplified for demo)
                img = Image.new('RGB', (200, 80), color='white')
                draw = ImageDraw.Draw(img)
                
                # Add text
                try:
                    font = ImageFont.load_default()
                except:
                    font = None
                
                draw.text((20, 20), text, fill='black', font=font)
                
                # Convert to grayscale and add noise if needed
                img = img.convert('L')
                
                if noise_level > 0:
                    img_array = np.array(img)
                    noise = np.random.normal(0, noise_level * 50, img_array.shape)
                    img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
                    img = Image.fromarray(img_array)
                
                # Save to zip
                img_bytes = io.BytesIO()
                img.save(img_bytes, format="PNG")
                zip_file.writestr(f"{text}_{i:03d}.png", img_bytes.getvalue())
                
                # Update progress
                progress_bar.progress((i + 1) / num_captchas)
        
        zip_buffer.seek(0)
        
        st.success(f"✅ Generated {num_captchas} CAPTCHAs successfully!")
        st.download_button(
            label="📥 Download CAPTCHA Bundle",
            data=zip_buffer.getvalue(),
            file_name=f"captcha_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
            mime="application/zip",
            use_container_width=True
        )
        
    except Exception as e:
        st.error(f"Error generating CAPTCHAs: {str(e)}")

def analyze_single_captcha(uploaded_file):
    """Analyze a single CAPTCHA image"""
    try:
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Original Image", use_column_width=True)
            
            # Basic image analysis
            img_array = np.array(image.convert('L'))
            
            st.markdown("**📊 Image Properties:**")
            st.write(f"- Dimensions: {image.size[0]} x {image.size[1]}")
            st.write(f"- Mode: {image.mode}")
            st.write(f"- Mean Brightness: {np.mean(img_array):.1f}")
            st.write(f"- Std Deviation: {np.std(img_array):.1f}")
            
            # Complexity analysis
            complexity = ImageProcessor.calculate_complexity_score(image)
            difficulty = "Hard" if complexity > 0.7 else "Medium" if complexity > 0.4 else "Easy"
            st.metric("Difficulty Level", difficulty, f"Score: {complexity:.3f}")
        
        with col2:
            # Edge detection
            edges = cv2.Canny(img_array, 50, 150)
            st.image(edges, caption="Edge Detection", use_column_width=True)
            
            # Histogram
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(img_array.ravel(), bins=50, alpha=0.7)
            ax.set_title("Pixel Intensity Distribution")
            ax.set_xlabel("Pixel Value")
            ax.set_ylabel("Frequency")
            st.pyplot(fig)
        
        # Prediction if model is loaded
        if model_manager.model_loaded:
            st.markdown("### 🎯 AI Prediction")
            
            transform = transforms.Compose([
                transforms.Resize((50, 100)),
                transforms.ToTensor(),
            ])
            image_tensor = transform(image.convert('L'))
            
            prediction, confidences, metrics = model_manager.predict_with_confidence(image_tensor)
            
            col_pred1, col_pred2 = st.columns(2)
            with col_pred1:
                st.markdown(f"**Prediction:** `{prediction}`")
                st.markdown(f"**Avg Confidence:** {metrics['avg_confidence']:.1%}")
                st.markdown(f"**Processing Time:** {metrics['processing_time']:.3f}s")
            
            with col_pred2:
                st.markdown("**Character Confidence:**")
                show_confidence_bars(confidences, prediction)
    
    except Exception as e:
        st.error(f"Error analyzing CAPTCHA: {str(e)}")

def analyze_captcha_batch(uploaded_files):
    """Analyze multiple CAPTCHA images"""
    if not uploaded_files:
        return
    
    st.markdown(f"### 📊 Analyzing {len(uploaded_files)} CAPTCHAs")
    
    results = []
    progress_bar = st.progress(0)
    
    for i, uploaded_file in enumerate(uploaded_files):
        try:
            image = Image.open(uploaded_file)
            img_array = np.array(image.convert('L'))
            
            # Basic analysis
            complexity = ImageProcessor.calculate_complexity_score(image)
            difficulty = "Hard" if complexity > 0.7 else "Medium" if complexity > 0.4 else "Easy"
            
            # Edge density
            edges = cv2.Canny(img_array, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            results.append({
                'filename': uploaded_file.name,
                'dimensions': f"{image.size[0]}x{image.size[1]}",
                'mean_brightness': np.mean(img_array),
                'complexity_score': complexity,
                'difficulty': difficulty,
                'edge_density': edge_density
            })
            
            progress_bar.progress((i + 1) / len(uploaded_files))
            
        except Exception as e:
            results.append({
                'filename': uploaded_file.name,
                'error': str(e)
            })
    
    progress_bar.empty()
    
    # Display results
    df = pd.DataFrame([r for r in results if 'error' not in r])
    
    if not df.empty:
        st.markdown("### 📈 Analysis Results")
        
        # Summary statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Images Analyzed", len(df))
        with col2:
            st.metric("Avg Complexity", f"{df['complexity_score'].mean():.3f}")
        with col3:
            difficulty_dist = df['difficulty'].value_counts()
            most_common = difficulty_dist.index[0] if not difficulty_dist.empty else "N/A"
            st.metric("Most Common", most_common)
        with col4:
            st.metric("Avg Brightness", f"{df['mean_brightness'].mean():.1f}")
        
        # Visualizations
        col_viz1, col_viz2 = st.columns(2)
        
        with col_viz1:
            fig = px.histogram(df, x='complexity_score', title="Complexity Distribution",
                             color_discrete_sequence=['#667eea'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col_viz2:
            difficulty_counts = df['difficulty'].value_counts()
            fig = px.pie(values=difficulty_counts.values, names=difficulty_counts.index,
                        title="Difficulty Distribution")
            st.plotly_chart(fig, use_container_width=True)
        
        # Data table
        st.markdown("### 📋 Detailed Results")
        st.dataframe(
            df.style.format({
                'complexity_score': '{:.3f}',
                'mean_brightness': '{:.1f}',
                'edge_density': '{:.3f}'
            }),
            use_container_width=True
        )
        
        # Export option
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Analysis Report",
            data=csv,
            file_name=f"captcha_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    # Show errors if any
    errors = [r for r in results if 'error' in r]
    if errors:
        st.markdown("### ❌ Processing Errors")
        for error in errors:
            st.error(f"{error['filename']}: {error['error']}")

# -----------------------------
# USER MANAGEMENT PAGE
# -----------------------------
def user_management_page():
    """Comprehensive user management interface"""
    show_hero_header("👥 User Management", "Manage system users and monitor activity")
    
    if st.session_state.user_info.get('role') != 'admin':
        st.error("❌ Access denied. Admin privileges required.")
        return
    
    # Fetch user data
    conn = sqlite3.connect('captcha_pro.db')
    try:
        users_df = pd.read_sql_query("""
            SELECT username, role, created_at, last_login, predictions_count 
            FROM users ORDER BY created_at DESC
        """, conn)
        
        activity_df = pd.read_sql_query("""
            SELECT user_id, action, details, timestamp 
            FROM activity_logs ORDER BY timestamp DESC LIMIT 50
        """, conn)
    except sqlite3.Error as e:
        st.error(f"Database error: {str(e)}")
        return
    finally:
        conn.close()
    
    # User statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Users", len(users_df))
    with col2:
        admin_count = len(users_df[users_df['role'] == 'admin'])
        st.metric("Admins", admin_count)
    with col3:
        active_users = len(users_df[users_df['last_login'].notna()])
        st.metric("Active Users", active_users)
    with col4:
        total_predictions = users_df['predictions_count'].sum()
        st.metric("Total Predictions", total_predictions)
    
    # User management tabs
    tab1, tab2, tab3 = st.tabs(["👤 User List", "➕ Add User", "📊 Activity Logs"])
    
    with tab1:
        st.markdown("### 📋 Registered Users")
        
        if not users_df.empty:
            # Format the dataframe for display
            display_df = users_df.copy()
            display_df['created_at'] = pd.to_datetime(display_df['created_at']).dt.strftime('%Y-%m-%d')
            display_df['last_login'] = pd.to_datetime(display_df['last_login']).dt.strftime('%Y-%m-%d %H:%M')
            display_df['last_login'] = display_df['last_login'].fillna('Never')
            
            st.dataframe(
                display_df.style.format({
                    'predictions_count': '{:,}'
                }),
                use_container_width=True
            )
        else:
            st.info("No users found.")
    
    with tab2:
        st.markdown("### ➕ Add New User")
        
        with st.form("add_user_form"):
            col_form1, col_form2 = st.columns(2)
            
            with col_form1:
                new_username = st.text_input("Username", placeholder="Enter username")
                new_password = st.text_input("Password", type="password", placeholder="Enter password")
            
            with col_form2:
                confirm_password = st.text_input("Confirm Password", type="password", placeholder="Confirm password")
                new_role = st.selectbox("Role", ["user", "admin"], index=0)
            
            submitted = st.form_submit_button("➕ Create User", use_container_width=True)
            
            if submitted:
                if not all([new_username, new_password, confirm_password]):
                    st.error("❌ All fields are required!")
                elif new_password != confirm_password:
                    st.error("❌ Passwords do not match!")
                elif len(new_password) < 6:
                    st.error("❌ Password must be at least 6 characters long!")
                else:
                    # Create user
                    salt = os.urandom(16).hex()
                    password_hash = AuthManager.hash_password(new_password, salt)
                    
                    conn = sqlite3.connect('captcha_pro.db')
                    try:
                        cursor = conn.cursor()
                        cursor.execute(
                            "INSERT INTO users (username, password_hash, salt, role) VALUES (?, ?, ?, ?)",
                            (new_username, password_hash, salt, new_role)
                        )
                        conn.commit()
                        
                        # Log activity
                        AuthManager.log_activity(
                            st.session_state.user_info['username'],
                            'create_user',
                            f"Created user {new_username} with role {new_role}"
                        )
                        
                        st.success(f"✅ User '{new_username}' created successfully!")
                        time.sleep(1)
                        st.rerun()
                        
                    except sqlite3.IntegrityError:
                        st.error("❌ Username already exists!")
                    except sqlite3.Error as e:
                        st.error(f"❌ Database error: {str(e)}")
                    finally:
                        conn.close()
    
    with tab3:
        st.markdown("### 📊 Recent Activity")
        
        if not activity_df.empty:
            # Format activity data
            display_activity = activity_df.copy()
            display_activity['timestamp'] = pd.to_datetime(display_activity['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
            
            st.dataframe(display_activity, use_container_width=True)
            
            # Activity visualization
            if len(activity_df) > 5:
                activity_counts = activity_df['action'].value_counts()
                fig = px.bar(
                    x=activity_counts.index,
                    y=activity_counts.values,
                    title="Activity Breakdown",
                    labels={'x': 'Action', 'y': 'Count'}
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No activity logs found.")

# -----------------------------
# MAIN APPLICATION
# -----------------------------
def main():
    """Main application entry point"""
    setup_page()
    
    # Initialize session state
    if "user_authenticated" not in st.session_state:
        st.session_state.user_authenticated = False
    if "user_info" not in st.session_state:
        st.session_state.user_info = {}
    if "prediction_results" not in st.session_state:
        st.session_state.prediction_results = []
    
    # Check authentication
    if not st.session_state.user_authenticated:
        login_page()
        return
    
    # Load model if not already loaded
    if not model_manager.model_loaded:
        with st.spinner("🔄 Loading AI model..."):
            model_manager.load_model()
    
    # Sidebar navigation
    with st.sidebar:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 1rem; border-radius: 10px; color: white; margin-bottom: 1rem;">
            <h3 style="margin: 0;">👋 Welcome</h3>
            <p style="margin: 0.5rem 0 0 0;"><strong>{st.session_state.user_info['username']}</strong></p>
            <p style="margin: 0; font-size: 0.9rem;">Role: {st.session_state.user_info['role']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Navigation menu
        menu_options = ["🔍 Predict CAPTCHAs", "📊 Statistics", "🛠️ Tools"]
        if st.session_state.user_info.get('role') in ['admin', 'user']:
            menu_options.append("🤖 Train Model")
        if st.session_state.user_info.get('role') == 'admin':
            menu_options.append("👥 User Management")
        
        selected_page = st.selectbox("📋 Navigation", menu_options)
        
        # Model status
        st.markdown("### 🤖 Model Status")
        if model_manager.model_loaded:
            st.success("✅ Model Loaded")
            st.info(f"📁 Using: {DEFAULT_MODEL_PATH}")
        else:
            st.error("❌ No Model")
            st.warning("Train a model first")
        
        # Quick stats
        try:
            conn = sqlite3.connect('captcha_pro.db')
            total_predictions = pd.read_sql_query("SELECT COUNT(*) as count FROM predictions", conn).iloc[0]['count']
            total_users = pd.read_sql_query("SELECT COUNT(*) as count FROM users", conn).iloc[0]['count']
            conn.close()
            
            st.markdown("### 📈 Quick Stats")
            st.metric("Total Predictions", f"{total_predictions:,}")
            st.metric("Total Users", total_users)
        except:
            pass
        
        # Logout button
        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            AuthManager.log_activity(st.session_state.user_info['username'], 'logout')
            st.session_state.clear()
            st.rerun()
    
    # Main content area
    if selected_page == "🔍 Predict CAPTCHAs":
        prediction_page()
    elif selected_page == "📊 Statistics":
        statistics_page()
    elif selected_page == "🛠️ Tools":
        tools_page()
    elif selected_page == "🤖 Train Model":
        training_page()
    elif selected_page == "👥 User Management":
        user_management_page()

# Run the application
if __name__ == "__main__":
    main()