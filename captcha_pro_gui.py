# captcha_pro_enhanced_gui.py - Professional CAPTCHA Recognition System
# Enhanced Version with Beautiful Multi-Color GUI and Advanced Features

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
import requests
from streamlit_lottie import st_lottie
from streamlit_option_menu import option_menu
warnings.filterwarnings('ignore')

# -----------------------------
# CONFIGURATION & CONSTANTS
# -----------------------------
CAPTCHA_LENGTH = 5
CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
JWT_SECRET = "captcha-pro-secret-key-2024"
DEFAULT_DATASET_PATH = r"Captcha-Recognition-using-CRNN\captcha_images_v2\captcha_images_v2"
DEFAULT_MODEL_PATH = r"Captcha-Recognition-using-CRNN\captcha_model.pth"

# Label mappings
char_to_label = {c: i for i, c in enumerate(CHARS)}
label_to_char = {i: c for c, i in char_to_label.items()}

# Color scheme
COLORS = {
    'primary': '#6366f1',       # Indigo
    'secondary': '#8b5cf6',     # Purple
    'accent': '#06b6d4',        # Cyan
    'success': '#10b981',       # Emerald
    'warning': '#f59e0b',       # Amber
    'danger': '#ef4444',        # Red
    'dark': '#1f2937',          # Gray-800
    'darker': '#111827',        # Gray-900
    'light': '#f9fafb',         # Gray-50
    'text_primary': '#ffffff',  # White
    'text_secondary': '#d1d5db', # Gray-300
    'text_muted': '#9ca3af',    # Gray-400
    'bg_primary': '#0f172a',    # Slate-900
    'bg_secondary': '#1e293b',  # Slate-800
    'bg_card': '#334155',       # Slate-700
    'border': '#475569',        # Slate-600
}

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
                accuracy_score REAL DEFAULT 0.0,
                theme_preference TEXT DEFAULT 'dark',
                notification_settings TEXT DEFAULT '{"email": true, "browser": true}'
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
        
        # Predictions table with enhanced fields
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
                image_hash TEXT,
                model_version TEXT,
                enhancement_applied BOOLEAN DEFAULT 0,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Training metrics table with model tracking
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT,
                model_path TEXT,
                epoch INTEGER,
                train_loss REAL,
                train_accuracy REAL,
                val_loss REAL,
                val_accuracy REAL,
                learning_rate REAL,
                batch_size INTEGER,
                is_best_model BOOLEAN DEFAULT 0,
                model_size_mb REAL,
                training_duration REAL,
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
                user_agent TEXT,
                session_id TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Model registry table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_registry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT UNIQUE NOT NULL,
                model_path TEXT NOT NULL,
                version TEXT,
                accuracy REAL,
                created_by TEXT,
                is_active BOOLEAN DEFAULT 0,
                model_type TEXT DEFAULT 'CNN',
                file_size_mb REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_used TIMESTAMP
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
# ENHANCED MODEL ARCHITECTURE
# -----------------------------
class AdvancedCaptchaModel(nn.Module):
    """Enhanced CNN model with attention mechanism and residual connections"""
    def __init__(self, input_channels=1):
        super(AdvancedCaptchaModel, self).__init__()
        
        # Feature extraction with residual blocks
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(256, 128, 1),
            nn.ReLU(),
            nn.Conv2d(128, 1, 1),
            nn.Sigmoid()
        )
        
        # Classifier with dropout
        self.classifier = nn.Sequential(
            nn.Linear(256 * 6 * 12, 2048),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, CAPTCHA_LENGTH * len(CHARS))
        )

    def forward(self, x):
        # Ensure input is grayscale
        if x.shape[1] == 3:
            x = torch.mean(x, dim=1, keepdim=True)
        elif x.shape[1] == 4:
            x = torch.mean(x[:, :3, :, :], dim=1, keepdim=True)
        
        # Feature extraction
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        
        # Apply attention
        attention_weights = self.attention(x3)
        x3_attended = x3 * attention_weights
        
        # Classification
        x_flat = x3_attended.view(x3_attended.size(0), -1)
        output = self.classifier(x_flat)
        
        return output.view(-1, CAPTCHA_LENGTH, len(CHARS))

class CaptchaModel(nn.Module):
    """Standard CNN model for compatibility"""
    def __init__(self, input_channels=1):
        super(CaptchaModel, self).__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, 1, 1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2),
        )
        
        self.fc = nn.Sequential(
            nn.Linear(128 * 6 * 12, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, CAPTCHA_LENGTH * len(CHARS))
        )

    def forward(self, x):
        if x.shape[1] == 3:
            x = torch.mean(x, dim=1, keepdim=True)
        elif x.shape[1] == 4:
            x = torch.mean(x[:, :3, :, :], dim=1, keepdim=True)
        
        x = self.conv_layer(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, CAPTCHA_LENGTH, len(CHARS))

# -----------------------------
# ENHANCED MODEL MANAGER
# -----------------------------
class ModelManager:
    def __init__(self):
        self.model = None
        self.model_loaded = False
        self.current_model_name = None
        self.current_model_path = None

    def auto_load_best_model(self):
        try:
            conn = sqlite3.connect('captcha_pro.db')
            cursor = conn.cursor()
            cursor.execute("""
                SELECT model_path, model_name 
                FROM model_registry 
                WHERE is_active = 1 
                ORDER BY accuracy DESC 
                LIMIT 1
            """)
            result = cursor.fetchone()
            conn.close()

            if result:
                model_path, model_name = result
                return self.load_model(model_path, model_name)
            return False
        except Exception as e:
            logger.error(f"Auto-load model error: {str(e)}")
            return False

    def load_model(self, model_path, model_name):
        try:
            self.model = CaptchaModel().to(DEVICE)
            self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
            self.model.eval()
            self.model_loaded = True
            self.current_model_name = model_name
            self.current_model_path = model_path
            return True
        except Exception as e:
            logger.error(f"Model load error: {str(e)}")
            return False

    def predict_with_enhanced_analysis(self, image_tensor):
        if not self.model_loaded:
            raise Exception("Model not loaded")

        start_time = time.time()
        with torch.no_grad():
            outputs = self.model(image_tensor.unsqueeze(0))
            
        predictions = []
        confidences = []
        for output in outputs:
            probs = F.softmax(output, dim=1)
            conf, pred = torch.max(probs, dim=1)
            predictions.append(label_to_char[pred.item()])
            confidences.append(conf.item())
        
        predicted_text = ''.join(predictions)
        processing_time = time.time() - start_time
        
        return predicted_text, confidences, {
            'avg_confidence': sum(confidences) / len(confidences),
            'processing_time': processing_time,
            'model_name': self.current_model_name
        }

# Initialize model manager
model_manager = ModelManager()

# -----------------------------
# PROFESSIONAL DARK THEME STYLING
# -----------------------------
def apply_enhanced_styling():
    """Apply beautiful dark theme with multi-color accents"""
    st.markdown(f"""
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
        
        /* Root Variables */
        :root {{
            --primary: {COLORS['primary']};
            --secondary: {COLORS['secondary']};
            --accent: {COLORS['accent']};
            --success: {COLORS['success']};
            --warning: {COLORS['warning']};
            --danger: {COLORS['danger']};
            --dark: {COLORS['dark']};
            --darker: {COLORS['darker']};
            --light: {COLORS['light']};
            --text-primary: {COLORS['text_primary']};
            --text-secondary: {COLORS['text_secondary']};
            --text-muted: {COLORS['text_muted']};
            --bg-primary: {COLORS['bg_primary']};
            --bg-secondary: {COLORS['bg_secondary']};
            --bg-card: {COLORS['bg_card']};
            --border: {COLORS['border']};
        }}
        
        /* Global Styles */
        .stApp {{
            background: linear-gradient(135deg, var(--bg-primary) 0%, var(--darker) 100%);
            color: var(--text-primary);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        
        .main {{
            background: transparent;
            padding: 1rem 2rem;
        }}
        
        /* Sidebar Styling */
        .css-1d391kg {{
            background: linear-gradient(180deg, var(--bg-secondary) 0%, var(--dark) 100%);
            border-right: 2px solid var(--border);
        }}
        
        .css-1d391kg .css-1v0mbdj {{
            color: var(--text-primary);
        }}
        
        /* Custom Card Styles */
        .modern-card {{
            background: linear-gradient(135deg, var(--bg-card) 0%, rgba(100, 116, 139, 0.1) 100%);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 2rem;
            margin: 1.5rem 0;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            backdrop-filter: blur(10px);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
        }}
        
        .modern-card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: linear-gradient(90deg, var(--primary), var(--accent), var(--secondary));
        }}
        
        .modern-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 12px 48px rgba(0, 0, 0, 0.4);
            border-color: var(--primary);
        }}
        
        /* Hero Header */
        .hero-section {{
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 50%, var(--accent) 100%);
            padding: 3rem 2rem;
            border-radius: 20px;
            color: white;
            text-align: center;
            margin-bottom: 2rem;
            box-shadow: 0 20px 40px rgba(99, 102, 241, 0.3);
            position: relative;
            overflow: hidden;
        }}
        
        .hero-section::before {{
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
            animation: float 6s ease-in-out infinite;
        }}
        
        @keyframes float {{
            0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
            50% {{ transform: translateY(-20px) rotate(10deg); }}
        }}
        
        .hero-title {{
            font-size: 3rem;
            font-weight: 800;
            margin: 0 0 1rem 0;
            text-shadow: 0 4px 8px rgba(0,0,0,0.3);
            position: relative;
            z-index: 1;
        }}
        
        .hero-subtitle {{
            font-size: 1.2rem;
            font-weight: 400;
            margin: 0;
            opacity: 0.95;
            position: relative;
            z-index: 1;
        }}
        
        /* Animated Metric Cards */
        .metric-card {{
            background: linear-gradient(135deg, var(--bg-card) 0%, rgba(99, 102, 241, 0.1) 100%);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 2rem 1.5rem;
            text-align: center;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }}
        
        .metric-card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 2px;
            background: linear-gradient(90deg, var(--primary), var(--accent));
            transform: scaleX(0);
            transition: transform 0.3s ease;
        }}
        
        .metric-card:hover {{
            transform: translateY(-4px) scale(1.02);
            box-shadow: 0 12px 32px rgba(99, 102, 241, 0.2);
            border-color: var(--primary);
        }}
        
        .metric-card:hover::before {{
            transform: scaleX(1);
        }}
        
        .metric-value {{
            font-size: 2.5rem;
            font-weight: 800;
            color: var(--primary);
            margin: 0 0 0.5rem 0;
            font-family: 'JetBrains Mono', monospace;
            text-shadow: 0 2px 4px rgba(99, 102, 241, 0.3);
        }}
        
        .metric-label {{
            font-size: 0.875rem;
            color: var(--text-secondary);
            margin: 0;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.1em;
        }}
        
        /* Enhanced Buttons */
        .stButton > button {{
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.75rem 2rem;
            font-weight: 600;
            font-family: 'Inter', sans-serif;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 4px 16px rgba(99, 102, 241, 0.3);
            font-size: 0.95rem;
            position: relative;
            overflow: hidden;
        }}
        
        .stButton > button::before {{
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
            transition: left 0.5s;
        }}
        
        .stButton > button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(99, 102, 241, 0.4);
        }}
        
        .stButton > button:hover::before {{
            left: 100%;
        }}
        
        /* Form Elements */
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stSelectbox > div > div > select {{
            background: var(--bg-secondary);
            border: 2px solid var(--border);
            border-radius: 12px;
            padding: 1rem;
            color: var(--text-primary);
            font-family: 'Inter', sans-serif;
            transition: all 0.3s ease;
        }}
        
        .stTextInput > div > div > input:focus,
        .stNumberInput > div > div > input:focus,
        .stSelectbox > div > div > select:focus {{
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2);
            outline: none;
        }}
        
        /* Enhanced File Uploader */
        .uploadedFile {{
            background: var(--bg-card);
            border: 2px dashed var(--border);
            border-radius: 16px;
            padding: 2rem;
            margin: 1rem 0;
            text-align: center;
            transition: all 0.3s ease;
        }}
        
        .uploadedFile:hover {{
            border-color: var(--primary);
            background: rgba(99, 102, 241, 0.1);
        }}
        
        /* Confidence Visualization */
        .confidence-container {{
            background: var(--bg-secondary);
            border-radius: 12px;
            padding: 1.5rem;
            margin: 1rem 0;
            border: 1px solid var(--border);
        }}
        
        .confidence-bar {{
            background: var(--border);
            border-radius: 8px;
            height: 12px;
            overflow: hidden;
            margin-top: 0.75rem;
            position: relative;
        }}
        
        .confidence-fill {{
            height: 100%;
            border-radius: 8px;
            transition: width 1s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
        }}
        
        .confidence-fill::after {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
            animation: shimmer 2s infinite;
        }}
        
        @keyframes shimmer {{
            0% {{ transform: translateX(-100%); }}
            100% {{ transform: translateX(100%); }}
        }}
        
        .confidence-high {{ background: linear-gradient(90deg, var(--success), #22c55e); }}
        .confidence-medium {{ background: linear-gradient(90deg, var(--warning), #fbbf24); }}
        .confidence-low {{ background: linear-gradient(90deg, var(--danger), #f87171); }}
        
        /* Alert Messages */
        .success-message {{
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(6, 182, 212, 0.15) 100%);
            border-left: 4px solid var(--success);
            border-radius: 12px;
            padding: 1.5rem 2rem;
            margin: 1rem 0;
            color: var(--text-primary);
            backdrop-filter: blur(10px);
        }}
        
        .error-message {{
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(248, 113, 113, 0.15) 100%);
            border-left: 4px solid var(--danger);
            border-radius: 12px;
            padding: 1.5rem 2rem;
            margin: 1rem 0;
            color: var(--text-primary);
            backdrop-filter: blur(10px);
        }}
        
        .warning-message {{
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(251, 191, 36, 0.15) 100%);
            border-left: 4px solid var(--warning);
            border-radius: 12px;
            padding: 1.5rem 2rem;
            margin: 1rem 0;
            color: var(--text-primary);
            backdrop-filter: blur(10px);
        }}
        
        /* Enhanced Tables */
        .dataframe {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            overflow: hidden;
        }}
        
        .dataframe th {{
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
            font-weight: 600;
            padding: 1rem;
        }}
        
        .dataframe td {{
            background: var(--bg-secondary);
            color: var(--text-primary);
            padding: 1rem;
            border-bottom: 1px solid var(--border);
        }}
        
        /* Progress Bar */
        .stProgress > div > div > div {{
            background: linear-gradient(90deg, var(--primary) 0%, var(--accent) 100%);
            border-radius: 8px;
        }}
        
        /* Tab Styling */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.5rem;
            background: var(--bg-secondary);
            border-radius: 12px;
            padding: 0.5rem;
        }}
        
        .stTabs [data-baseweb="tab"] {{
            background: transparent;
            border-radius: 8px;
            padding: 0.75rem 1.5rem;
            border: 1px solid transparent;
            color: var(--text-secondary);
            transition: all 0.3s ease;
        }}
        
        .stTabs [data-baseweb="tab"][aria-selected="true"] {{
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
            border-color: var(--primary);
        }}
        
        /* Custom Text Styles */
        .gradient-text {{
            background: linear-gradient(135deg, var(--primary), var(--accent));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-weight: 700;
        }}
        
        /* Animation Classes */
        .fade-in {{
            animation: fadeIn 0.5s ease-in;
        }}
        
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(20px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        
        .pulse {{
            animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
        }}
        
        @keyframes pulse {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.5; }}
        }}
        
        /* Custom Scrollbar */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        
        ::-webkit-scrollbar-track {{
            background: var(--bg-secondary);
            border-radius: 4px;
        }}
        
        ::-webkit-scrollbar-thumb {{
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            border-radius: 4px;
        }}
        
        ::-webkit-scrollbar-thumb:hover {{
            background: linear-gradient(135deg, var(--secondary), var(--accent));
        }}
        
        /* Responsive Design */
        @media (max-width: 768px) {{
            .hero-title {{ font-size: 2rem; }}
            .hero-subtitle {{ font-size: 1rem; }}
            .modern-card {{ padding: 1.5rem; margin: 1rem 0; }}
            .main {{ padding: 0.5rem 1rem; }}
            .metric-value {{ font-size: 2rem; }}
        }}
        
        /* Hide Streamlit Elements */
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        header {{ visibility: hidden; }}
        
        /* Custom Loading Animation */
        .loading-spinner {{
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid rgba(99, 102, 241, 0.3);
            border-radius: 50%;
            border-top-color: var(--primary);
            animation: spin 1s ease-in-out infinite;
        }}
        
        @keyframes spin {{
            to {{ transform: rotate(360deg); }}
        }}
    </style>
    """, unsafe_allow_html=True)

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
# IMAGE PROCESSING UTILITIES
# -----------------------------
class AdvancedImageProcessor:
    @staticmethod
    def enhance_image(image, enhancement_level='medium'):
        """Advanced image enhancement with multiple techniques"""
        if image.mode != 'L':
            image = image.convert('L')
        
        # Convert to numpy array for OpenCV operations
        img_array = np.array(image)
        
        if enhancement_level == 'light':
            # Basic enhancement
            enhanced = cv2.GaussianBlur(img_array, (3, 3), 0)
            enhanced = cv2.addWeighted(img_array, 1.5, enhanced, -0.5, 0)
            
        elif enhancement_level == 'medium':
            # Moderate enhancement
            # Denoising
            enhanced = cv2.fastNlMeansDenoising(img_array)
            
            # Sharpening
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)
            
            # Contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(enhanced)
            
        else:  # heavy
            # Aggressive enhancement
            # Multiple denoising passes
            enhanced = cv2.fastNlMeansDenoising(img_array, h=10)
            enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
            
            # Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
            
            # Adaptive thresholding
            enhanced = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                           cv2.THRESH_BINARY, 11, 2)
        
        return Image.fromarray(enhanced)
    
    @staticmethod
    def calculate_image_metrics(image):
        """Calculate comprehensive image quality metrics"""
        img_array = np.array(image.convert('L'))
        
        # Basic statistics
        mean_brightness = np.mean(img_array)
        std_brightness = np.std(img_array)
        
        # Edge density
        edges = cv2.Canny(img_array, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Contrast measure (Michelson contrast)
        max_val = np.max(img_array)
        min_val = np.min(img_array)
        contrast = (max_val - min_val) / (max_val + min_val) if (max_val + min_val) > 0 else 0
        
        # Entropy (information content)
        hist = cv2.calcHist([img_array], [0], None, [256], [0, 256])
        hist = hist.ravel() / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        
        # Noise estimate (using Laplacian variance)
        noise_estimate = cv2.Laplacian(img_array, cv2.CV_64F).var()
        
        # Complexity score
        complexity = (edge_density * 0.4 + entropy / 8 * 0.3 + contrast * 0.3)
        
        return {
            'mean_brightness': mean_brightness,
            'std_brightness': std_brightness,
            'contrast': contrast,
            'edge_density': edge_density,
            'entropy': entropy,
            'noise_estimate': noise_estimate,
            'complexity_score': min(1.0, complexity),
            'difficulty': 'Hard' if complexity > 0.7 else 'Medium' if complexity > 0.4 else 'Easy'
        }

# -----------------------------
# ENHANCED CAPTCHA GENERATOR
# -----------------------------
class ProfessionalCaptchaGenerator:
    """Professional CAPTCHA generator with advanced styling options"""
    
    @staticmethod
    def generate_styled_captcha(text, style='modern', width=400, height=160):
        """Generate stylized CAPTCHA with various design options"""
        
        img = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(img)
        
        if style == 'modern':
            return ProfessionalCaptchaGenerator._generate_modern_style(text, img, draw, width, height)
        elif style == 'classic':
            return ProfessionalCaptchaGenerator._generate_classic_style(text, img, draw, width, height)
        elif style == 'artistic':
            return ProfessionalCaptchaGenerator._generate_artistic_style(text, img, draw, width, height)
        else:
            return ProfessionalCaptchaGenerator._generate_modern_style(text, img, draw, width, height)
    
    @staticmethod
    def _generate_modern_style(text, img, draw, width, height):
        """Modern gradient-based CAPTCHA design"""
        # Create gradient background
        for y in range(height):
            for x in range(width):
                r = int(240 + 15 * np.sin(x * 0.02) * np.cos(y * 0.02))
                g = int(245 + 10 * np.sin(x * 0.025) * np.cos(y * 0.025))
                b = int(250 + 5 * np.sin(x * 0.03) * np.cos(y * 0.03))
                img.putpixel((x, y), (min(255, max(230, r)), min(255, max(240, g)), min(255, max(245, b))))
        
        # Add subtle geometric patterns
        for i in range(10):
            x1, y1 = random.randint(0, width), random.randint(0, height)
            x2, y2 = x1 + random.randint(20, 80), y1 + random.randint(20, 80)
            color = (random.randint(200, 230), random.randint(200, 230), random.randint(200, 230))
            draw.ellipse([x1, y1, x2, y2], outline=color, width=1)
        
        # Draw text with modern styling
        ProfessionalCaptchaGenerator._draw_text_with_effects(text, img, draw, width, height, 'modern')
        
        return img
    
    @staticmethod
    def _generate_classic_style(text, img, draw, width, height):
        """Classic CAPTCHA with traditional distortions"""
        # Simple background with noise
        for _ in range(200):
            x, y = random.randint(0, width-1), random.randint(0, height-1)
            color = (random.randint(200, 255), random.randint(200, 255), random.randint(200, 255))
            draw.point((x, y), fill=color)
        
        # Add classic noise lines
        for _ in range(8):
            x1, y1 = random.randint(0, width), random.randint(0, height)
            x2, y2 = random.randint(0, width), random.randint(0, height)
            color = (random.randint(100, 200), random.randint(100, 200), random.randint(100, 200))
            draw.line([(x1, y1), (x2, y2)], fill=color, width=random.randint(1, 3))
        
        ProfessionalCaptchaGenerator._draw_text_with_effects(text, img, draw, width, height, 'classic')
        
        return img
    
    @staticmethod
    def _generate_artistic_style(text, img, draw, width, height):
        """Artistic CAPTCHA with creative elements"""
        # Create artistic background
        for i in range(width):
            for j in range(height):
                r = int(255 * (1 - 0.3 * np.sin(i * 0.05) * np.cos(j * 0.05)))
                g = int(255 * (1 - 0.2 * np.cos(i * 0.03) * np.sin(j * 0.03)))
                b = int(255 * (1 - 0.1 * np.sin(i * 0.04) * np.sin(j * 0.04)))
                img.putpixel((i, j), (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))
        
        # Add artistic elements
        for _ in range(15):
            x = random.randint(0, width)
            y = random.randint(0, height)
            radius = random.randint(5, 25)
            color = (random.randint(180, 220), random.randint(180, 220), random.randint(180, 220))
            draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=color)
        
        ProfessionalCaptchaGenerator._draw_text_with_effects(text, img, draw, width, height, 'artistic')
        
        return img
    
    @staticmethod
    def _draw_text_with_effects(text, img, draw, width, height, style):
        """Draw text with various effects based on style"""
        try:
            # Font size based on image dimensions
            font_size = int(height * 0.4)
            
            # Try to load system fonts
            font_paths = [
                "arial.ttf", "Arial.ttf", "calibri.ttf", "Calibri.ttf",
                "/System/Library/Fonts/Arial.ttf",  # macOS
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",  # Linux
                "C:\\Windows\\Fonts\\arial.ttf"  # Windows
            ]
            
            font = None
            for font_path in font_paths:
                try:
                    font = ImageFont.truetype(font_path, font_size)
                    break
                except:
                    continue
            
            if font is None:
                font = ImageFont.load_default()
        except:
            font = ImageFont.load_default()
        
        # Calculate character positioning
        char_width = width // (len(text) + 1)
        
        for i, char in enumerate(text):
            # Position with some randomization
            x = char_width * (i + 1) + random.randint(-20, 20)
            y = height // 2 + random.randint(-30, 30)
            
            # Color based on style
            if style == 'modern':
                color = (random.randint(20, 80), random.randint(20, 80), random.randint(100, 150))
            elif style == 'artistic':
                color = (random.randint(50, 150), random.randint(50, 150), random.randint(50, 150))
            else:  # classic
                color = (random.randint(0, 100), random.randint(0, 100), random.randint(0, 100))
            
            # Create character image for rotation
            char_img = Image.new('RGBA', (char_width * 2, height), (255, 255, 255, 0))
            char_draw = ImageDraw.Draw(char_img)
            
            # Draw character
            try:
                bbox = char_draw.textbbox((0, 0), char, font=font)
                char_x = (char_width * 2 - (bbox[2] - bbox[0])) // 2
                char_y = (height - (bbox[3] - bbox[1])) // 2
                char_draw.text((char_x, char_y), char, fill=color + (255,), font=font)
            except:
                char_draw.text((char_width//2, height//4), char, fill=color + (255,), font=font)
            
            # Apply rotation
            angle = random.randint(-25, 25)
            char_img = char_img.rotate(angle, expand=False)
            
            # Paste onto main image
            paste_x = max(0, min(width - char_width * 2, x - char_width))
            paste_y = max(0, min(height - height, 0))
            img.paste(char_img, (paste_x, paste_y), char_img)

# -----------------------------
# DATASET CLASS
# -----------------------------
class EnhancedCaptchaDataset(Dataset):
    """Enhanced dataset class with data augmentation"""
    def __init__(self, data_dir, transform=None, augment=True):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.augment = augment
        self.samples = []
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
        
        # Load samples with validation
        for img_file in self.data_dir.glob("*.png"):
            try:
                filename = img_file.stem
                if len(filename) >= CAPTCHA_LENGTH:
                    label = filename[:CAPTCHA_LENGTH].lower()
                    if all(c in CHARS for c in label):
                        with Image.open(img_file) as test_img:
                            test_img.verify()
                        self.samples.append((img_file, label))
            except Exception as e:
                logger.warning(f"Skipping invalid image {img_file}: {str(e)}")
        
        if len(self.samples) == 0:
            raise ValueError(f"No valid training samples found in {data_dir}")
        
        logger.info(f"Loaded {len(self.samples)} training samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('L')
            
            # Apply augmentation if enabled
            if self.augment and random.random() > 0.5:
                image = self._apply_augmentation(image)
            
            if self.transform:
                image = self.transform(image)
            
            # Convert label to tensor
            label_indices = [char_to_label[c] for c in label]
            label_tensor = torch.tensor(label_indices, dtype=torch.long)
            
            return image, label_tensor
            
        except Exception as e:
            logger.error(f"Error loading sample {img_path}: {str(e)}")
            # Return dummy sample
            dummy_image = torch.zeros((1, 50, 100))
            dummy_label = torch.zeros(CAPTCHA_LENGTH, dtype=torch.long)
            return dummy_image, dummy_label
    
    def _apply_augmentation(self, image):
        """Apply random augmentation to image"""
        # Random brightness adjustment
        if random.random() > 0.5:
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
        
        # Random contrast adjustment
        if random.random() > 0.5:
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
        
        # Random noise
        if random.random() > 0.7:
            img_array = np.array(image)
            noise = np.random.normal(0, 5, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            image = Image.fromarray(img_array)
        
        return image

# -----------------------------
# UI COMPONENTS
# -----------------------------
def setup_page():
    """Configure Streamlit page with professional settings"""
    st.set_page_config(
        page_title="CAPTCHA Pro - AI Recognition System",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            'Get Help': None,
            'Report a bug': None,
            'About': "CAPTCHA Pro - Professional AI-powered CAPTCHA Recognition System"
        }
    )
    apply_enhanced_styling()

def show_hero_header(title, subtitle, icon="🛡️"):
    """Display animated hero header"""
    st.markdown(f"""
    <div class="hero-section fade-in">
        <h1 class="hero-title">{icon} {title}</h1>
        <p class="hero-subtitle">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def show_metrics_grid(metrics):
    """Display metrics in a responsive grid"""
    cols = st.columns(len(metrics))
    for i, (label, value, trend) in enumerate(metrics):
        with cols[i]:
            trend_icon = "📈" if trend and trend > 0 else "📉" if trend and trend < 0 else "➖"
            st.markdown(f"""
            <div class="metric-card fade-in">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
                {f'<div style="color: {"var(--success)" if trend > 0 else "var(--danger)"}; font-size: 0.8rem; margin-top: 0.5rem;">{trend_icon} {abs(trend):.1%}</div>' if trend is not None else ''}
            </div>
            """, unsafe_allow_html=True)

def show_confidence_visualization(confidences, predictions):
    """Enhanced confidence visualization with animations"""
    for i, (conf, pred) in enumerate(zip(confidences, predictions)):
        confidence_class = "confidence-high" if conf > 0.8 else "confidence-medium" if conf > 0.6 else "confidence-low"
        st.markdown(f"""
        <div class="confidence-container fade-in">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
                <span style="font-weight: 700; color: var(--text-primary); font-family: 'JetBrains Mono', monospace;">
                    Position {i+1}: <span style="color: var(--accent);">{pred}</span>
                </span>
                <span style="font-weight: 800; color: {'var(--success)' if conf > 0.8 else 'var(--warning)' if conf > 0.6 else 'var(--danger)'}; font-family: 'JetBrains Mono', monospace;">
                    {conf:.1%}
                </span>
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill {confidence_class}" style="width: {conf*100}%"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def show_status_card(title, status, details="", color="primary"):
    """Display status information in a card"""
    icon = "✅" if status == "success" else "⚠️" if status == "warning" else "❌"
    st.markdown(f"""
    <div class="modern-card" style="border-left: 4px solid var(--{color});">
        <div style="display: flex; align-items: center; margin-bottom: 1rem;">
            <span style="font-size: 1.5rem; margin-right: 1rem;">{icon}</span>
            <h3 style="margin: 0; color: var(--text-primary);">{title}</h3>
        </div>
        {f'<p style="color: var(--text-secondary); margin: 0;">{details}</p>' if details else ''}
    </div>
    """, unsafe_allow_html=True)

# -----------------------------
# LOGIN PAGE
# -----------------------------
def login_page():
    """Enhanced login interface with modern design"""
    show_hero_header("CAPTCHA Pro", "Advanced AI-Powered Recognition System", "🛡️")
    
    # Create centered login form
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="modern-card fade-in">
            <div style="text-align: center; margin-bottom: 2rem;">
                <h2 class="gradient-text">🔐 Secure Authentication</h2>
                <p style="color: var(--text-secondary);">Access your CAPTCHA recognition workspace</p>
            </div>
        """, unsafe_allow_html=True)
        
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input(
                "👤 Username", 
                placeholder="Enter your username",
                help="Your registered username"
            )
            password = st.text_input(
                "🔒 Password", 
                type="password",
                placeholder="Enter your password",
                help="Your secure password"
            )
            
            col_login, col_demo = st.columns(2)
            with col_login:
                login_btn = st.form_submit_button(
                    "🚀 Sign In", 
                    use_container_width=True, 
                    type="primary"
                )
            with col_demo:
                demo_btn = st.form_submit_button(
                    "👁️ Demo Mode", 
                    use_container_width=True
                )
            
            if login_btn:
                if username and password:
                    with st.spinner("🔍 Authenticating..."):
                        authenticated, role, token = AuthManager.authenticate_user(username, password)
                        if authenticated:
                            st.session_state.user_authenticated = True
                            st.session_state.user_token = token
                            st.session_state.user_info = {"username": username, "role": role}
                            AuthManager.log_activity(username, "login", "Successful authentication")
                            st.success("✅ Welcome back! Authentication successful.")
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error("❌ Invalid credentials. Please check your username and password.")
                else:
                    st.warning("⚠️ Please provide both username and password.")
            
            if demo_btn:
                st.session_state.user_authenticated = True
                st.session_state.user_info = {"username": "demo_user", "role": "demo"}
                st.success("✅ Demo mode activated! Exploring features...")
                time.sleep(1)
                st.rerun()
        
        # Demo credentials
        st.markdown("""
        <div style="background: var(--bg-secondary); border: 2px solid var(--border); 
                    border-radius: 16px; padding: 2rem; margin-top: 2rem;">
            <h4 style="color: var(--accent); margin: 0 0 1.5rem 0; text-align: center;">🎯 Demo Credentials</h4>
            
            <div style="background: var(--bg-card); border-radius: 12px; padding: 1.5rem; margin-bottom: 1rem;">
                <h5 style="color: var(--primary); margin: 0 0 1rem 0;">👑 Administrator Access</h5>
                <p style="margin: 0.5rem 0; color: var(--text-secondary);">
                    <strong>Username:</strong> <code style="background: var(--darker); padding: 0.25rem 0.5rem; border-radius: 4px; color: var(--accent);">admin</code>
                </p>
                <p style="margin: 0.5rem 0; color: var(--text-secondary);">
                    <strong>Password:</strong> <code style="background: var(--darker); padding: 0.25rem 0.5rem; border-radius: 4px; color: var(--accent);">admin123</code>
                </p>
            </div>
            
            <div style="background: var(--bg-card); border-radius: 12px; padding: 1.5rem;">
                <h5 style="color: var(--secondary); margin: 0 0 1rem 0;">✨ Available Features</h5>
                <ul style="color: var(--text-secondary); margin: 0; padding-left: 1.5rem;">
                    <li>🔍 AI-powered CAPTCHA recognition</li>
                    <li>🤖 Advanced model training system</li>
                    <li>🛠️ Professional CAPTCHA generator</li>
                    <li>📊 Comprehensive analytics dashboard</li>
                    <li>👥 User management (Admin only)</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# PREDICTION PAGE
# -----------------------------
def prediction_page():
    """Enhanced prediction interface with advanced features"""
    show_hero_header("AI Recognition Engine", "Upload and analyze CAPTCHA images with state-of-the-art AI technology", "🔍")
    
    # Check model status
    if not model_manager.model_loaded:
        show_status_card(
            "Model Loading Required", 
            "warning", 
            "No trained model is currently loaded. Please train a new model or load an existing one.",
            "warning"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Try Auto-Load Model", use_container_width=True, type="primary"):
                with st.spinner("🤖 Searching for models..."):
                    success = model_manager.auto_load_best_model()
                    if success:
                        st.success(f"✅ Model loaded: {model_manager.current_model_name}")
                        st.rerun()
                    else:
                        st.error("❌ No compatible models found")
        
        with col2:
            if st.button("🚀 Train New Model", use_container_width=True):
                st.session_state.redirect_to_training = True
                st.rerun()
        return
    
    # Model status display
    show_status_card(
        f"AI Model Ready: {model_manager.current_model_name}", 
        "success", 
        f"Model loaded from: {model_manager.current_model_path}",
        "success"
    )
    
    # Two-column layout
    col_left, col_right = st.columns([1, 1], gap="large")
    
    with col_left:
        st.markdown("""
        <div class="modern-card">
            <h3 class="gradient-text">📤 Image Upload Center</h3>
            <p style="color: var(--text-secondary);">Upload CAPTCHA images for AI-powered analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Select CAPTCHA Images",
            type=["png", "jpg", "jpeg", "bmp", "tiff"],
            accept_multiple_files=True,
            help="Supported: PNG, JPG, JPEG, BMP, TIFF (Max: 10MB per file)"
        )
        
        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} image{'s' if len(uploaded_files) > 1 else ''} uploaded successfully")
            
            # Processing options
            st.markdown("### ⚙️ Processing Configuration")
            
            col_opt1, col_opt2 = st.columns(2)
            with col_opt1:
                enhancement_level = st.selectbox(
                    "🎨 Enhancement Level", 
                    ["light", "medium", "heavy"],
                    index=1,
                    help="Image preprocessing intensity"
                )
                save_results = st.checkbox(
                    "💾 Save Results", 
                    value=True,
                    help="Store predictions in database"
                )
            
            with col_opt2:
                batch_size = st.selectbox(
                    "⚡ Batch Size", 
                    [1, 4, 8, 16],
                    index=1,
                    help="Images processed simultaneously"
                )
                show_details = st.checkbox(
                    "📊 Detailed Analysis", 
                    value=True,
                    help="Show comprehensive metrics"
                )
            
            # Analysis button
            if st.button("🚀 Start AI Analysis", use_container_width=True, type="primary"):
                results = process_captcha_images(
                    uploaded_files, enhancement_level, batch_size, save_results, show_details
                )
                st.session_state.latest_results = results
    
    with col_right:
        st.markdown("""
        <div class="modern-card">
            <h3 class="gradient-text">📊 Analysis Results</h3>
            <p style="color: var(--text-secondary);">Real-time AI prediction results and insights</p>
        </div>
        """, unsafe_allow_html=True)
        
        if 'latest_results' in st.session_state and st.session_state.latest_results:
            display_prediction_results(st.session_state.latest_results)
        else:
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: var(--text-muted);">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🎯</div>
                <h4>Ready for Analysis</h4>
                <p>Upload images on the left to see AI predictions here</p>
            </div>
            """, unsafe_allow_html=True)

def process_captcha_images(uploaded_files, enhancement_level, batch_size, save_results, show_details):
    """Process uploaded images with enhanced features"""
    results = []
    
    progress_container = st.container()
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        if show_details:
            metrics_container = st.container()
    
    total_files = len(uploaded_files)
    start_time = time.time()
    
    for i, uploaded_file in enumerate(uploaded_files):
        try:
            # Update progress
            progress = (i + 1) / total_files
            progress_bar.progress(progress)
            status_text.text(f"🔄 Processing: {uploaded_file.name} ({i+1}/{total_files})")
            
            # Load and process image
            image = Image.open(uploaded_file)
            original_metrics = AdvancedImageProcessor.calculate_image_metrics(image)
            
            # Apply enhancement
            if enhancement_level != 'none':
                enhanced_image = AdvancedImageProcessor.enhance_image(image, enhancement_level)
            else:
                enhanced_image = image.convert('L')
            
            # Prepare for model
            transform = transforms.Compose([
                transforms.Resize((50, 100)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
            
            image_tensor = transform(enhanced_image)
            
            # Get AI prediction
            prediction, confidences, enhanced_metrics = model_manager.predict_with_enhanced_analysis(image_tensor)
            
            # Comprehensive result
            result = {
                'filename': uploaded_file.name,
                'original_image': image,
                'enhanced_image': enhanced_image,
                'prediction': prediction,
                'confidences': confidences,
                'enhancement_level': enhancement_level,
                'file_size_mb': len(uploaded_file.getvalue()) / (1024 * 1024),
                'original_metrics': original_metrics,
                'enhanced_metrics': enhanced_metrics,
                'processing_time': enhanced_metrics['processing_time'],
                'model_name': enhanced_metrics['model_name']
            }
            
            results.append(result)
            
            # Save to database
            if save_results:
                save_prediction_to_database(result)
            
            # Update real-time metrics
            if show_details and 'metrics_container' in locals():
                with metrics_container:
                    current_avg_conf = np.mean([r['enhanced_metrics']['avg_confidence'] for r in results])
                    current_avg_time = np.mean([r['processing_time'] for r in results])
                    
                    met_cols = st.columns(4)
                    with met_cols[0]:
                        st.metric("Avg Confidence", f"{current_avg_conf:.1%}")
                    with met_cols[1]:
                        st.metric("Avg Time", f"{current_avg_time:.3f}s")
                    with met_cols[2]:
                        st.metric("Processed", f"{i+1}/{total_files}")
                    with met_cols[3]:
                        remaining = ((time.time() - start_time) / (i + 1)) * (total_files - i - 1)
                        st.metric("ETA", f"{remaining:.1f}s")
        
        except Exception as e:
            logger.error(f"Error processing {uploaded_file.name}: {str(e)}")
            results.append({
                'filename': uploaded_file.name,
                'error': str(e),
                'file_size_mb': len(uploaded_file.getvalue()) / (1024 * 1024)
            })
    
    # Clear progress
    progress_bar.empty()
    status_text.empty()
    if show_details and 'metrics_container' in locals():
        metrics_container.empty()
    
    total_time = time.time() - start_time
    st.success(f"✅ Processing completed in {total_time:.2f} seconds!")
    
    return results

def display_prediction_results(results):
    """Display comprehensive prediction results"""
    if not results:
        return
    
    successful_results = [r for r in results if 'error' not in r]
    failed_results = [r for r in results if 'error' in r]
    
    if successful_results:
        # Summary metrics
        avg_confidence = np.mean([r['enhanced_metrics']['avg_confidence'] for r in successful_results])
        avg_time = np.mean([r['processing_time'] for r in successful_results])
        high_confidence_count = sum(1 for r in successful_results if r['enhanced_metrics']['avg_confidence'] > 0.8)
        
        show_metrics_grid([
            ("Images Processed", len(successful_results), None),
            ("Average Confidence", f"{avg_confidence:.1%}", None),
            ("High Confidence", f"{high_confidence_count}/{len(successful_results)}", None),
            ("Avg Processing Time", f"{avg_time:.3f}s", None)
        ])
        
        # Display individual results
        for i, result in enumerate(successful_results[:3]):  # Show first 3
            with st.expander(f"📄 {result['filename']} - {result['prediction']}", expanded=i == 0):
                col_img, col_details = st.columns([1, 2])
                
                with col_img:
                    st.image(result['original_image'], caption="Original", use_container_width=True)
                    if result.get('enhanced_image'):
                        st.image(result['enhanced_image'], caption="Enhanced", use_container_width=True)
                
                with col_details:
                    # Main prediction
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, var(--primary), var(--secondary)); 
                               color: white; padding: 1.5rem; border-radius: 12px; margin-bottom: 1rem; text-align: center;">
                        <h3 style="margin: 0 0 0.5rem 0;">🎯 AI Prediction</h3>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 2rem; font-weight: 800; 
                                   background: rgba(255,255,255,0.2); padding: 0.5rem; border-radius: 8px;">
                            {result['prediction']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Confidence breakdown
                    st.markdown("**🎯 Character Analysis:**")
                    show_confidence_visualization(result['confidences'], result['prediction'])
                    
                    # Technical details
                    if result['enhanced_metrics'].get('char_analysis'):
                        with st.expander("🔬 Advanced Analysis", expanded=False):
                            for char_info in result['enhanced_metrics']['char_analysis']:
                                st.markdown(f"""
                                **Position {char_info['position'] + 1}: {char_info['predicted_char']}**
                                - Confidence: {char_info['confidence']:.3f}
                                - Alternatives: {', '.join([f"{char}({prob:.2f})" for char, prob in char_info['top3_alternatives'][:2]])}
                                """)
        
        # Show more results button
        if len(successful_results) > 3:
            if st.button(f"📋 Show All {len(successful_results)} Results", use_container_width=True):
                st.session_state.show_all_results = True
    
    # Show errors if any
    if failed_results:
        with st.expander(f"❌ Processing Errors ({len(failed_results)})", expanded=False):
            for error_result in failed_results:
                st.error(f"**{error_result['filename']}**: {error_result['error']}")

def save_prediction_to_database(result):
    """Save prediction result to database"""
    try:
        conn = sqlite3.connect('captcha_pro.db')
        cursor = conn.cursor()
        
        # Generate image hash for duplicate detection
        image_hash = hashlib.md5(np.array(result['original_image']).tobytes()).hexdigest()
        
        cursor.execute("""
            INSERT INTO predictions (
                user_id, filename, predicted_text, confidence_scores,
                processing_time, difficulty_level, image_hash, model_version,
                enhancement_applied, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            st.session_state.user_info.get('username', 'anonymous'),
            result['filename'],
            result['prediction'],
            ','.join([f"{c:.4f}" for c in result['confidences']]),
            result['processing_time'],
            result['original_metrics']['difficulty'],
            image_hash,
            result['model_name'],
            1 if result['enhancement_level'] != 'none' else 0,
            datetime.now()
        ))
        
        conn.commit()
        conn.close()
        
    except Exception as e:
        logger.error(f"Error saving to database: {str(e)}")

# -----------------------------
# TRAINING PAGE
# -----------------------------
def training_page():
    """Enhanced training interface with real-time monitoring"""
    show_hero_header("AI Model Training", "Train state-of-the-art CAPTCHA recognition models", "🤖")
    
    # Two-column layout
    col_left, col_right = st.columns([1, 1], gap="large")
    
    with col_left:
        st.markdown("""
        <div class="modern-card">
            <h3 class="gradient-text">⚙️ Training Configuration</h3>
            <p style="color: var(--text-secondary);">Configure your training parameters for optimal performance</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Model settings
        with st.expander("🏗️ Model Architecture", expanded=True):
            model_type = st.selectbox(
                "Model Type", 
                ["Standard CNN", "Advanced CNN with Attention"],
                index=1,
                help="Choose between standard or advanced model architecture"
            )
            
            model_name = st.text_input(
                "Model Name", 
                value=f"captcha_model_{datetime.now().strftime('%Y%m%d_%H%M')}",
                help="Unique name for your trained model"
            )
        
        # Training parameters
        with st.expander("📊 Training Parameters", expanded=True):
            col_param1, col_param2 = st.columns(2)
            
            with col_param1:
                epochs = st.number_input("Epochs", min_value=1, max_value=200, value=30)
                learning_rate = st.number_input("Learning Rate", min_value=1e-6, max_value=1e-1, value=0.001, format="%.6f")
                batch_size = st.selectbox("Batch Size", [8, 16, 32, 64], index=2)
            
            with col_param2:
                optimizer_type = st.selectbox("Optimizer", ["Adam", "AdamW", "SGD"], index=1)
                weight_decay = st.number_input("Weight Decay", min_value=0.0, max_value=0.01, value=0.0001, format="%.6f")
                validation_split = st.slider("Validation Split", 0.1, 0.3, 0.2)
        
        # Data settings
        with st.expander("📁 Dataset Configuration", expanded=True):
            dataset_path = st.text_input("Dataset Path", value=DEFAULT_DATASET_PATH)
            data_augmentation = st.checkbox("Data Augmentation", value=True)
            early_stopping = st.checkbox("Early Stopping", value=True)
        
        # Advanced options
        with st.expander("🔧 Advanced Options", expanded=False):
            scheduler_type = st.selectbox("LR Scheduler", ["None", "StepLR", "ReduceLROnPlateau"], index=2)
            gradient_clipping = st.checkbox("Gradient Clipping", value=True)
            mixed_precision = st.checkbox("Mixed Precision Training", value=False)
            auto_select_model = st.checkbox("Auto-select Best Model", value=True, help="Automatically load the best model after training")
    
    with col_right:
        st.markdown("""
        <div class="modern-card">
            <h3 class="gradient-text">📊 Training Monitor</h3>
            <p style="color: var(--text-secondary);">Real-time training progress and metrics</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Dataset validation
        if os.path.exists(dataset_path):
            try:
                dataset_files = list(Path(dataset_path).glob("*.png"))
                train_size = int(len(dataset_files) * (1 - validation_split))
                val_size = len(dataset_files) - train_size
                
                show_metrics_grid([
                    ("Total Images", f"{len(dataset_files):,}", None),
                    ("Training Set", f"{train_size:,}", None),
                    ("Validation Set", f"{val_size:,}", None),
                    ("Est. Duration", f"{epochs * len(dataset_files) // (batch_size * 100):.0f}min", None)
                ])
                
                # Training controls
                st.markdown("### 🚀 Training Control")
                
                col_train1, col_train2 = st.columns(2)
                with col_train1:
                    start_training = st.button(
                        "🚀 Start Training", 
                        use_container_width=True, 
                        type="primary",
                        disabled=st.session_state.get('training_active', False)
                    )
                
                with col_train2:
                    if st.session_state.get('training_active', False):
                        if st.button("⏹️ Stop Training", use_container_width=True, type="secondary"):
                            st.session_state.training_active = False
                            st.warning("Training will stop after current epoch")
                
                # Start training process
                if start_training:
                    st.session_state.training_active = True
                    train_advanced_model(
                        model_name, model_type, epochs, learning_rate, batch_size,
                        optimizer_type, weight_decay, scheduler_type, validation_split,
                        dataset_path, data_augmentation, early_stopping,
                        gradient_clipping, mixed_precision, auto_select_model
                    )
                
            except Exception as e:
                st.error(f"❌ Dataset validation error: {str(e)}")
        else:
            st.error(f"❌ Dataset path not found: {dataset_path}")
            st.info("💡 Please check the dataset path and ensure it contains PNG images")

def train_advanced_model(model_name, model_type, epochs, learning_rate, batch_size,
                        optimizer_type, weight_decay, scheduler_type, validation_split,
                        dataset_path, data_augmentation, early_stopping,
                        gradient_clipping, mixed_precision, auto_select_model):
    """Advanced model training with comprehensive monitoring"""
    
    # Create monitoring containers
    progress_container = st.container()
    metrics_container = st.container()
    visualization_container = st.container()
    
    try:
        with progress_container:
            progress_bar = st.progress(0)
            status_text = st.empty()
            epoch_info = st.empty()
        
        # Initialize model
        if model_type == "Advanced CNN with Attention":
            model = AdvancedCaptchaModel().to(DEVICE)
        else:
            model = CaptchaModel().to(DEVICE)
        
        # Prepare data transforms
        if data_augmentation:
            train_transform = transforms.Compose([
                transforms.Resize((50, 100)),
            transition: transform 0.3s ease;
        }}
        
        .metric-card:hover {{
            transform: translateY(-4px) scale(1.02);
            box-shadow: 0 12px 32px rgba(99, 102, 241, 0.2);
            border-color: var(--primary);
        }}
        
        .metric-card:hover::before {{
            transform: scaleX(1);
        }}
        
        .metric-value {{
            font-size: 2.5rem;
            font-weight: 800;
            color: var(--primary);
            margin: 0 0 0.5rem 0;
            font-family: 'JetBrains Mono', monospace;
            text-shadow: 0 2px 4px rgba(99, 102, 241, 0.3);
        }}
        
        .metric-label {{
            font-size: 0.875rem;
            color: var(--text-secondary);
            margin: 0;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.1em;
        }}
        
        /* Enhanced Buttons */
        .stButton > button {{
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.75rem 2rem;
            font-weight: 600;
            font-family: 'Inter', sans-serif;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 4px 16px rgba(99, 102, 241, 0.3);
            font-size: 0.95rem;
            position: relative;
            overflow: hidden;
        }}
        
        .stButton > button::before {{
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
            transition: left 0.5s;
        }}
        
        .stButton > button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(99, 102, 241, 0.4);
        }}
        
        .stButton > button:hover::before {{
            left: 100%;
        }}
        
        /* Form Elements */
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stSelectbox > div > div > select {{
            background: var(--bg-secondary);
            border: 2px solid var(--border);
            border-radius: 12px;
            padding: 1rem;
            color: var(--text-primary);
            font-family: 'Inter', sans-serif;
            transition: all 0.3s ease;
        }}
        
        .stTextInput > div > div > input:focus,
        .stNumberInput > div > div > input:focus,
        .stSelectbox > div > div > select:focus {{
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2);
            outline: none;
        }}
        
        /* Enhanced File Uploader */
        .uploadedFile {{
            background: var(--bg-card);
            border: 2px dashed var(--border);
            border-radius: 16px;
            padding: 2rem;
            margin: 1rem 0;
            text-align: center;
            transition: all 0.3s ease;
        }}
        
        .uploadedFile:hover {{
            border-color: var(--primary);
            background: rgba(99, 102, 241, 0.1);
        }}
        
        /* Confidence Visualization */
        .confidence-container {{
            background: var(--bg-secondary);
            border-radius: 12px;
            padding: 1.5rem;
            margin: 1rem 0;
            border: 1px solid var(--border);
        }}
        
        .confidence-bar {{
            background: var(--border);
            border-radius: 8px;
            height: 12px;
            overflow: hidden;
            margin-top: 0.75rem;
            position: relative;
        }}
        
        .confidence-fill {{
            height: 100%;
            border-radius: 8px;
            transition: width 1s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
        }}
        
        .confidence-fill::after {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
            animation: shimmer 2s infinite;
        }}
        
        @keyframes shimmer {{
            0% {{ transform: translateX(-100%); }}
            100% {{ transform: translateX(100%); }}
        }}
        
        .confidence-high {{ background: linear-gradient(90deg, var(--success), #22c55e); }}
        .confidence-medium {{ background: linear-gradient(90deg, var(--warning), #fbbf24); }}
        .confidence-low {{ background: linear-gradient(90deg, var(--danger), #f87171); }}
        
        /* Alert Messages */
        .success-message {{
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(6, 182, 212, 0.15) 100%);
            border-left: 4px solid var(--success);
            border-radius: 12px;
            padding: 1.5rem 2rem;
            margin: 1rem 0;
            color: var(--text-primary);
            backdrop-filter: blur(10px);
        }}
        
        .error-message {{
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(248, 113, 113, 0.15) 100%);
            border-left: 4px solid var(--danger);
            border-radius: 12px;
            padding: 1.5rem 2rem;
            margin: 1rem 0;
            color: var(--text-primary);
            backdrop-filter: blur(10px);
        }}
        
        .warning-message {{
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(251, 191, 36, 0.15) 100%);
            border-left: 4px solid var(--warning);
            border-radius: 12px;
            padding: 1.5rem 2rem;
            margin: 1rem 0;
            color: var(--text-primary);
            backdrop-filter: blur(10px);
        }}
        
        /* Enhanced Tables */
        .dataframe {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            overflow: hidden;
        }}
        
        .dataframe th {{
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
            font-weight: 600;
            padding: 1rem;
        }}
        
        .dataframe td {{
            background: var(--bg-secondary);
            color: var(--text-primary);
            padding: 1rem;
            border-bottom: 1px solid var(--border);
        }}
        
        /* Progress Bar */
        .stProgress > div > div > div {{
            background: linear-gradient(90deg, var(--primary) 0%, var(--accent) 100%);
            border-radius: 8px;
        }}
        
        /* Tab Styling */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.5rem;
            background: var(--bg-secondary);
            border-radius: 12px;
            padding: 0.5rem;
        }}
        
        .stTabs [data-baseweb="tab"] {{
            background: transparent;
            border-radius: 8px;
            padding: 0.75rem 1.5rem;
            border: 1px solid transparent;
            color: var(--text-secondary);
            transition: all 0.3s ease;
        }}
        
        .stTabs [data-baseweb="tab"][aria-selected="true"] {{
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
            border-color: var(--primary);
        }}
        
        /* Custom Text Styles */
        .gradient-text {{
            background: linear-gradient(135deg, var(--primary), var(--accent));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-weight: 700;
        }}
        
        /* Animation Classes */
        .fade-in {{
            animation: fadeIn 0.5s ease-in;
        }}
        
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(20px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        
        .pulse {{
            animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
        }}
        
        @keyframes pulse {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.5; }}
        }}
        
        /* Custom Scrollbar */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        
        ::-webkit-scrollbar-track {{
            background: var(--bg-secondary);
            border-radius: 4px;
        }}
        
        ::-webkit-scrollbar-thumb {{
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            border-radius: 4px;
        }}
        
        ::-webkit-scrollbar-thumb:hover {{
            background: linear-gradient(135deg, var(--secondary), var(--accent));
        }}
        
        /* Responsive Design */
        @media (max-width: 768px) {{
            .hero-title {{ font-size: 2rem; }}
            .hero-subtitle {{ font-size: 1rem; }}
            .modern-card {{ padding: 1.5rem; margin: 1rem 0; }}
            .main {{ padding: 0.5rem 1rem; }}
            .metric-value {{ font-size: 2rem; }}
        }}
        
        /* Hide Streamlit Elements */
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        header {{ visibility: hidden; }}
        
        /* Custom Loading Animation */
        .loading-spinner {{
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid rgba(99, 102, 241, 0.3);
            border-radius: 50%;
            border-top-color: var(--primary);
            animation: spin 1s ease-in-out infinite;
        }}
        
        @keyframes spin {{
            to {{ transform: rotate(360deg); }}
        }}
    </style>
    """, unsafe_allow_html=True)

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
# IMAGE PROCESSING UTILITIES
# -----------------------------
class AdvancedImageProcessor:
    @staticmethod
    def enhance_image(image, enhancement_level='medium'):
        """Advanced image enhancement with multiple techniques"""
        if image.mode != 'L':
            image = image.convert('L')
        
        # Convert to numpy array for OpenCV operations
        img_array = np.array(image)
        
        if enhancement_level == 'light':
            # Basic enhancement
            enhanced = cv2.GaussianBlur(img_array, (3, 3), 0)
            enhanced = cv2.addWeighted(img_array, 1.5, enhanced, -0.5, 0)
            
        elif enhancement_level == 'medium':
            # Moderate enhancement
            # Denoising
            enhanced = cv2.fastNlMeansDenoising(img_array)
            
            # Sharpening
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)
            
            # Contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(enhanced)
            
        else:  # heavy
            # Aggressive enhancement
            # Multiple denoising passes
            enhanced = cv2.fastNlMeansDenoising(img_array, h=10)
            enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
            
            # Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
            
            # Adaptive thresholding
            enhanced = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                           cv2.THRESH_BINARY, 11, 2)
        
        return Image.fromarray(enhanced)
    
    @staticmethod
    def calculate_image_metrics(image):
        """Calculate comprehensive image quality metrics"""
        img_array = np.array(image.convert('L'))
        
        # Basic statistics
        mean_brightness = np.mean(img_array)
        std_brightness = np.std(img_array)
        
        # Edge density
        edges = cv2.Canny(img_array, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Contrast measure (Michelson contrast)
        max_val = np.max(img_array)
        min_val = np.min(img_array)
        contrast = (max_val - min_val) / (max_val + min_val) if (max_val + min_val) > 0 else 0
        
        # Entropy (information content)
        hist = cv2.calcHist([img_array], [0], None, [256], [0, 256])
        hist = hist.ravel() / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        
        # Noise estimate (using Laplacian variance)
        noise_estimate = cv2.Laplacian(img_array, cv2.CV_64F).var()
        
        # Complexity score
        complexity = (edge_density * 0.4 + entropy / 8 * 0.3 + contrast * 0.3)
        
        return {
            'mean_brightness': mean_brightness,
            'std_brightness': std_brightness,
            'contrast': contrast,
            'edge_density': edge_density,
            'entropy': entropy,
            'noise_estimate': noise_estimate,
            'complexity_score': min(1.0, complexity),
            'difficulty': 'Hard' if complexity > 0.7 else 'Medium' if complexity > 0.4 else 'Easy'
        }

# -----------------------------
# ENHANCED CAPTCHA GENERATOR
# -----------------------------
class ProfessionalCaptchaGenerator:
    """Professional CAPTCHA generator with advanced styling options"""
    
    @staticmethod
    def generate_styled_captcha(text, style='modern', width=400, height=160):
        """Generate stylized CAPTCHA with various design options"""
        
        img = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(img)
        
        if style == 'modern':
            return ProfessionalCaptchaGenerator._generate_modern_style(text, img, draw, width, height)
        elif style == 'classic':
            return ProfessionalCaptchaGenerator._generate_classic_style(text, img, draw, width, height)
        elif style == 'artistic':
            return ProfessionalCaptchaGenerator._generate_artistic_style(text, img, draw, width, height)
        else:
            return ProfessionalCaptchaGenerator._generate_modern_style(text, img, draw, width, height)
    
    @staticmethod
    def _generate_modern_style(text, img, draw, width, height):
        """Modern gradient-based CAPTCHA design"""
        # Create gradient background
        for y in range(height):
            for x in range(width):
                r = int(240 + 15 * np.sin(x * 0.02) * np.cos(y * 0.02))
                g = int(245 + 10 * np.sin(x * 0.025) * np.cos(y * 0.025))
                b = int(250 + 5 * np.sin(x * 0.03) * np.cos(y * 0.03))
                img.putpixel((x, y), (min(255, max(230, r)), min(255, max(240, g)), min(255, max(245, b))))
        
        # Add subtle geometric patterns
        for i in range(10):
            x1, y1 = random.randint(0, width), random.randint(0, height)
            x2, y2 = x1 + random.randint(20, 80), y1 + random.randint(20, 80)
            color = (random.randint(200, 230), random.randint(200, 230), random.randint(200, 230))
            draw.ellipse([x1, y1, x2, y2], outline=color, width=1)
        
        # Draw text with modern styling
        ProfessionalCaptchaGenerator._draw_text_with_effects(text, img, draw, width, height, 'modern')
        
        return img
    
    @staticmethod
    def _generate_classic_style(text, img, draw, width, height):
        """Classic CAPTCHA with traditional distortions"""
        # Simple background with noise
        for _ in range(200):
            x, y = random.randint(0, width-1), random.randint(0, height-1)
            color = (random.randint(200, 255), random.randint(200, 255), random.randint(200, 255))
            draw.point((x, y), fill=color)
        
        # Add classic noise lines
        for _ in range(8):
            x1, y1 = random.randint(0, width), random.randint(0, height)
            x2, y2 = random.randint(0, width), random.randint(0, height)
            color = (random.randint(100, 200), random.randint(100, 200), random.randint(100, 200))
            draw.line([(x1, y1), (x2, y2)], fill=color, width=random.randint(1, 3))
        
        ProfessionalCaptchaGenerator._draw_text_with_effects(text, img, draw, width, height, 'classic')
        
        return img
    
    @staticmethod
    def _generate_artistic_style(text, img, draw, width, height):
        """Artistic CAPTCHA with creative elements"""
        # Create artistic background
        for i in range(width):
            for j in range(height):
                r = int(255 * (1 - 0.3 * np.sin(i * 0.05) * np.cos(j * 0.05)))
                g = int(255 * (1 - 0.2 * np.cos(i * 0.03) * np.sin(j * 0.03)))
                b = int(255 * (1 - 0.1 * np.sin(i * 0.04) * np.sin(j * 0.04)))
                img.putpixel((i, j), (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))
        
        # Add artistic elements
        for _ in range(15):
            x = random.randint(0, width)
            y = random.randint(0, height)
            radius = random.randint(5, 25)
            color = (random.randint(180, 220), random.randint(180, 220), random.randint(180, 220))
            draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=color)
        
        ProfessionalCaptchaGenerator._draw_text_with_effects(text, img, draw, width, height, 'artistic')
        
        return img
    
    @staticmethod
    def _draw_text_with_effects(text, img, draw, width, height, style):
        """Draw text with various effects based on style"""
        try:
            # Font size based on image dimensions
            font_size = int(height * 0.4)
            
            # Try to load system fonts
            font_paths = [
                "arial.ttf", "Arial.ttf", "calibri.ttf", "Calibri.ttf",
                "/System/Library/Fonts/Arial.ttf",  # macOS
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",  # Linux
                "C:\\Windows\\Fonts\\arial.ttf"  # Windows
            ]
            
            font = None
            for font_path in font_paths:
                try:
                    font = ImageFont.truetype(font_path, font_size)
                    break
                except:
                    continue
            
            if font is None:
                font = ImageFont.load_default()
        except:
            font = ImageFont.load_default()
        
        # Calculate character positioning
        char_width = width // (len(text) + 1)
        
        for i, char in enumerate(text):
            # Position with some randomization
            x = char_width * (i + 1) + random.randint(-20, 20)
            y = height // 2 + random.randint(-30, 30)
            
            # Color based on style
            if style == 'modern':
                color = (random.randint(20, 80), random.randint(20, 80), random.randint(100, 150))
            elif style == 'artistic':
                color = (random.randint(50, 150), random.randint(50, 150), random.randint(50, 150))
            else:  # classic
                color = (random.randint(0, 100), random.randint(0, 100), random.randint(0, 100))
            
            # Create character image for rotation
            char_img = Image.new('RGBA', (char_width * 2, height), (255, 255, 255, 0))
            char_draw = ImageDraw.Draw(char_img)
            
            # Draw character
            try:
                bbox = char_draw.textbbox((0, 0), char, font=font)
                char_x = (char_width * 2 - (bbox[2] - bbox[0])) // 2
                char_y = (height - (bbox[3] - bbox[1])) // 2
                char_draw.text((char_x, char_y), char, fill=color + (255,), font=font)
            except:
                char_draw.text((char_width//2, height//4), char, fill=color + (255,), font=font)
            
            # Apply rotation
            angle = random.randint(-25, 25)
            char_img = char_img.rotate(angle, expand=False)
            
            # Paste onto main image
            paste_x = max(0, min(width - char_width * 2, x - char_width))
            paste_y = max(0, min(height - height, 0))
            img.paste(char_img, (paste_x, paste_y), char_img)

# -----------------------------
# DATASET CLASS
# -----------------------------
class EnhancedCaptchaDataset(Dataset):
    """Enhanced dataset class with data augmentation"""
    def __init__(self, data_dir, transform=None, augment=True):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.augment = augment
        self.samples = []
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
        
        # Load samples with validation
        for img_file in self.data_dir.glob("*.png"):
            try:
                filename = img_file.stem
                if len(filename) >= CAPTCHA_LENGTH:
                    label = filename[:CAPTCHA_LENGTH].lower()
                    if all(c in CHARS for c in label):
                        with Image.open(img_file) as test_img:
                            test_img.verify()
                        self.samples.append((img_file, label))
            except Exception as e:
                logger.warning(f"Skipping invalid image {img_file}: {str(e)}")
        
        if len(self.samples) == 0:
            raise ValueError(f"No valid training samples found in {data_dir}")
        
        logger.info(f"Loaded {len(self.samples)} training samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('L')
            
            # Apply augmentation if enabled
            if self.augment and random.random() > 0.5:
                image = self._apply_augmentation(image)
            
            if self.transform:
                image = self.transform(image)
            
            # Convert label to tensor
            label_indices = [char_to_label[c] for c in label]
            label_tensor = torch.tensor(label_indices, dtype=torch.long)
            
            return image, label_tensor
            
        except Exception as e:
            logger.error(f"Error loading sample {img_path}: {str(e)}")
            # Return dummy sample
            dummy_image = torch.zeros((1, 50, 100))
            dummy_label = torch.zeros(CAPTCHA_LENGTH, dtype=torch.long)
            return dummy_image, dummy_label
    
    def _apply_augmentation(self, image):
        """Apply random augmentation to image"""
        # Random brightness adjustment
        if random.random() > 0.5:
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
        
        # Random contrast adjustment
        if random.random() > 0.5:
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
        
        # Random noise
        if random.random() > 0.7:
            img_array = np.array(image)
            noise = np.random.normal(0, 5, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            image = Image.fromarray(img_array)
        
        return image

# -----------------------------
# UI COMPONENTS
# -----------------------------
def setup_page():
    """Configure Streamlit page with professional settings"""
    st.set_page_config(
        page_title="CAPTCHA Pro - AI Recognition System",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            'Get Help': None,
            'Report a bug': None,
            'About': "CAPTCHA Pro - Professional AI-powered CAPTCHA Recognition System"
        }
    )
    apply_enhanced_styling()

def show_hero_header(title, subtitle, icon="🛡️"):
    """Display animated hero header"""
    st.markdown(f"""
    <div class="hero-section fade-in">
        <h1 class="hero-title">{icon} {title}</h1>
        <p class="hero-subtitle">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def show_metrics_grid(metrics):
    """Display metrics in a responsive grid"""
    cols = st.columns(len(metrics))
    for i, (label, value, trend) in enumerate(metrics):
        with cols[i]:
            trend_icon = "📈" if trend and trend > 0 else "📉" if trend and trend < 0 else "➖"
            st.markdown(f"""
            <div class="metric-card fade-in">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
                {f'<div style="color: {"var(--success)" if trend > 0 else "var(--danger)"}; font-size: 0.8rem; margin-top: 0.5rem;">{trend_icon} {abs(trend):.1%}</div>' if trend is not None else ''}
            </div>
            """, unsafe_allow_html=True)

def show_confidence_visualization(confidences, predictions):
    """Enhanced confidence visualization with animations"""
    for i, (conf, pred) in enumerate(zip(confidences, predictions)):
        confidence_class = "confidence-high" if conf > 0.8 else "confidence-medium" if conf > 0.6 else "confidence-low"
        st.markdown(f"""
        <div class="confidence-container fade-in">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
                <span style="font-weight: 700; color: var(--text-primary); font-family: 'JetBrains Mono', monospace;">
                    Position {i+1}: <span style="color: var(--accent);">{pred}</span>
                </span>
                <span style="font-weight: 800; color: {'var(--success)' if conf > 0.8 else 'var(--warning)' if conf > 0.6 else 'var(--danger)'}; font-family: 'JetBrains Mono', monospace;">
                    {conf:.1%}
                </span>
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill {confidence_class}" style="width: {conf*100}%"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def show_status_card(title, status, details="", color="primary"):
    """Display status information in a card"""
    icon = "✅" if status == "success" else "⚠️" if status == "warning" else "❌"
    st.markdown(f"""
    <div class="modern-card" style="border-left: 4px solid var(--{color});">
        <div style="display: flex; align-items: center; margin-bottom: 1rem;">
            <span style="font-size: 1.5rem; margin-right: 1rem;">{icon}</span>
            <h3 style="margin: 0; color: var(--text-primary);">{title}</h3>
        </div>
        {f'<p style="color: var(--text-secondary); margin: 0;">{details}</p>' if details else ''}
    </div>
    """, unsafe_allow_html=True)

# -----------------------------
# LOGIN PAGE
# -----------------------------
def login_page():
    """Enhanced login interface with modern design"""
    show_hero_header("CAPTCHA Pro", "Advanced AI-Powered Recognition System", "🛡️")
    
    # Create centered login form
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="modern-card fade-in">
            <div style="text-align: center; margin-bottom: 2rem;">
                <h2 class="gradient-text">🔐 Secure Authentication</h2>
                <p style="color: var(--text-secondary);">Access your CAPTCHA recognition workspace</p>
            </div>
        """, unsafe_allow_html=True)
        
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input(
                "👤 Username", 
                placeholder="Enter your username",
                help="Your registered username"
            )
            password = st.text_input(
                "🔒 Password", 
                type="password",
                placeholder="Enter your password",
                help="Your secure password"
            )
            
            col_login, col_demo = st.columns(2)
            with col_login:
                login_btn = st.form_submit_button(
                    "🚀 Sign In", 
                    use_container_width=True, 
                    type="primary"
                )
            with col_demo:
                demo_btn = st.form_submit_button(
                    "👁️ Demo Mode", 
                    use_container_width=True
                )
            
            if login_btn:
                if username and password:
                    with st.spinner("🔍 Authenticating..."):
                        authenticated, role, token = AuthManager.authenticate_user(username, password)
                        if authenticated:
                            st.session_state.user_authenticated = True
                            st.session_state.user_token = token
                            st.session_state.user_info = {"username": username, "role": role}
                            AuthManager.log_activity(username, "login", "Successful authentication")
                            st.success("✅ Welcome back! Authentication successful.")
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error("❌ Invalid credentials. Please check your username and password.")
                else:
                    st.warning("⚠️ Please provide both username and password.")
            
            if demo_btn:
                st.session_state.user_authenticated = True
                st.session_state.user_info = {"username": "demo_user", "role": "demo"}
                st.success("✅ Demo mode activated! Exploring features...")
                time.sleep(1)
                st.rerun()
        
        # Demo credentials
        st.markdown("""
        <div style="background: var(--bg-secondary); border: 2px solid var(--border); 
                    border-radius: 16px; padding: 2rem; margin-top: 2rem;">
            <h4 style="color: var(--accent); margin: 0 0 1.5rem 0; text-align: center;">🎯 Demo Credentials</h4>
            
            <div style="background: var(--bg-card); border-radius: 12px; padding: 1.5rem; margin-bottom: 1rem;">
                <h5 style="color: var(--primary); margin: 0 0 1rem 0;">👑 Administrator Access</h5>
                <p style="margin: 0.5rem 0; color: var(--text-secondary);">
                    <strong>Username:</strong> <code style="background: var(--darker); padding: 0.25rem 0.5rem; border-radius: 4px; color: var(--accent);">admin</code>
                </p>
                <p style="margin: 0.5rem 0; color: var(--text-secondary);">
                    <strong>Password:</strong> <code style="background: var(--darker); padding: 0.25rem 0.5rem; border-radius: 4px; color: var(--accent);">admin123</code>
                </p>
            </div>
            
            <div style="background: var(--bg-card); border-radius: 12px; padding: 1.5rem;">
                <h5 style="color: var(--secondary); margin: 0 0 1rem 0;">✨ Available Features</h5>
                <ul style="color: var(--text-secondary); margin: 0; padding-left: 1.5rem;">
                    <li>🔍 AI-powered CAPTCHA recognition</li>
                    <li>🤖 Advanced model training system</li>
                    <li>🛠️ Professional CAPTCHA generator</li>
                    <li>📊 Comprehensive analytics dashboard</li>
                    <li>👥 User management (Admin only)</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# PREDICTION PAGE
# -----------------------------
def prediction_page():
    """Enhanced prediction interface with advanced features"""
    show_hero_header("AI Recognition Engine", "Upload and analyze CAPTCHA images with state-of-the-art AI technology", "🔍")
    
    # Check model status
    if not model_manager.model_loaded:
        show_status_card(
            "Model Loading Required", 
            "warning", 
            "No trained model is currently loaded. Please train a new model or load an existing one.",
            "warning"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Try Auto-Load Model", use_container_width=True, type="primary"):
                with st.spinner("🤖 Searching for models..."):
                    success = model_manager.auto_load_best_model()
                    if success:
                        st.success(f"✅ Model loaded: {model_manager.current_model_name}")
                        st.rerun()
                    else:
                        st.error("❌ No compatible models found")
        
        with col2:
            if st.button("🚀 Train New Model", use_container_width=True):
                st.session_state.redirect_to_training = True
                st.rerun()
        return
    
    # Model status display
    show_status_card(
        f"AI Model Ready: {model_manager.current_model_name}", 
        "success", 
        f"Model loaded from: {model_manager.current_model_path}",
        "success"
    )
    
    # Two-column layout
    col_left, col_right = st.columns([1, 1], gap="large")
    
    with col_left:
        st.markdown("""
        <div class="modern-card">
            <h3 class="gradient-text">📤 Image Upload Center</h3>
            <p style="color: var(--text-secondary);">Upload CAPTCHA images for AI-powered analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Select CAPTCHA Images",
            type=["png", "jpg", "jpeg", "bmp", "tiff"],
            accept_multiple_files=True,
            help="Supported: PNG, JPG, JPEG, BMP, TIFF (Max: 10MB per file)"
        )
        
        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} image{'s' if len(uploaded_files) > 1 else ''} uploaded successfully")
            
            # Processing options
            st.markdown("### ⚙️ Processing Configuration")
            
            col_opt1, col_opt2 = st.columns(2)
            with col_opt1:
                enhancement_level = st.selectbox(
                    "🎨 Enhancement Level", 
                    ["light", "medium", "heavy"],
                    index=1,
                    help="Image preprocessing intensity"
                )
                save_results = st.checkbox(
                    "💾 Save Results", 
                    value=True,
                    help="Store predictions in database"
                )
            
            with col_opt2:
                batch_size = st.selectbox(
                    "⚡ Batch Size", 
                    [1, 4, 8, 16],
                    index=1,
                    help="Images processed simultaneously"
                )
                show_details = st.checkbox(
                    "📊 Detailed Analysis", 
                    value=True,
                    help="Show comprehensive metrics"
                )
            
            # Analysis button
            if st.button("🚀 Start AI Analysis", use_container_width=True, type="primary"):
                results = process_captcha_images(
                    uploaded_files, enhancement_level, batch_size, save_results, show_details
                )
                st.session_state.latest_results = results
    
    with col_right:
        st.markdown("""
        <div class="modern-card">
            <h3 class="gradient-text">📊 Analysis Results</h3>
            <p style="color: var(--text-secondary);">Real-time AI prediction results and insights</p>
        </div>
        """, unsafe_allow_html=True)
        
        if 'latest_results' in st.session_state and st.session_state.latest_results:
            display_prediction_results(st.session_state.latest_results)
        else:
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: var(--text-muted);">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🎯</div>
                <h4>Ready for Analysis</h4>
                <p>Upload images on the left to see AI predictions here</p>
            </div>
            """, unsafe_allow_html=True)

def process_captcha_images(uploaded_files, enhancement_level, batch_size, save_results, show_details):
    """Process uploaded images with enhanced features"""
    results = []
    
    progress_container = st.container()
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        if show_details:
            metrics_container = st.container()
    
    total_files = len(uploaded_files)
    start_time = time.time()
    
    for i, uploaded_file in enumerate(uploaded_files):
        try:
            # Update progress
            progress = (i + 1) / total_files
            progress_bar.progress(progress)
            status_text.text(f"🔄 Processing: {uploaded_file.name} ({i+1}/{total_files})")
            
            # Load and process image
            image = Image.open(uploaded_file)
            original_metrics = AdvancedImageProcessor.calculate_image_metrics(image)
            
            # Apply enhancement
            if enhancement_level != 'none':
                enhanced_image = AdvancedImageProcessor.enhance_image(image, enhancement_level)
            else:
                enhanced_image = image.convert('L')
            
            # Prepare for model
            transform = transforms.Compose([
                transforms.Resize((50, 100)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
            
            image_tensor = transform(enhanced_image)
            
            # Get AI prediction
            prediction, confidences, enhanced_metrics = model_manager.predict_with_enhanced_analysis(image_tensor)
            
            # Comprehensive result
            result = {
                'filename': uploaded_file.name,
                'original_image': image,
                'enhanced_image': enhanced_image,
                'prediction': prediction,
                'confidences': confidences,
                'enhancement_level': enhancement_level,
                'file_size_mb': len(uploaded_file.getvalue()) / (1024 * 1024),
                'original_metrics': original_metrics,
                'enhanced_metrics': enhanced_metrics,
                'processing_time': enhanced_metrics['processing_time'],
                'model_name': enhanced_metrics['model_name']
            }
            
            results.append(result)
            
            # Save to database
            if save_results:
                save_prediction_to_database(result)
            
            # Update real-time metrics
            if show_details and 'metrics_container' in locals():
                with metrics_container:
                    current_avg_conf = np.mean([r['enhanced_metrics']['avg_confidence'] for r in results])
                    current_avg_time = np.mean([r['processing_time'] for r in results])
                    
                    met_cols = st.columns(4)
                    with met_cols[0]:
                        st.metric("Avg Confidence", f"{current_avg_conf:.1%}")
                    with met_cols[1]:
                        st.metric("Avg Time", f"{current_avg_time:.3f}s")
                    with met_cols[2]:
                        st.metric("Processed", f"{i+1}/{total_files}")
                    with met_cols[3]:
                        remaining = ((time.time() - start_time) / (i + 1)) * (total_files - i - 1)
                        st.metric("ETA", f"{remaining:.1f}s")
        
        except Exception as e:
            logger.error(f"Error processing {uploaded_file.name}: {str(e)}")
            results.append({
                'filename': uploaded_file.name,
                'error': str(e),
                'file_size_mb': len(uploaded_file.getvalue()) / (1024 * 1024)
            })
    
    # Cleanup progress
    progress_bar.empty()
    status_text.empty()
    if show_details and 'metrics_container' in locals():
        metrics_container.empty()
    
    total_time = time.time() - start_time
    st.success(f"✅ Processing completed in {total_time:.2f} seconds!")
    
    return results

def display_prediction_results(results):
    """Display comprehensive prediction results"""
    if not results:
        return
    
    successful_results = [r for r in results if 'error' not in r]
    failed_results = [r for r in results if 'error' in r]
    
    if successful_results:
        # Summary metrics
        avg_confidence = np.mean([r['enhanced_metrics']['avg_confidence'] for r in successful_results])
        avg_time = np.mean([r['processing_time'] for r in successful_results])
        high_confidence_count = sum(1 for r in successful_results if r['enhanced_metrics']['avg_confidence'] > 0.8)
        
        show_metrics_grid([
            ("Images Processed", len(successful_results), None),
            ("Average Confidence", f"{avg_confidence:.1%}", None),
            ("High Confidence", f"{high_confidence_count}/{len(successful_results)}", None),
            ("Avg Processing Time", f"{avg_time:.3f}s", None)
        ])
        
        # Display individual results
        for i, result in enumerate(successful_results[:3]):  # Show first 3
            with st.expander(f"📄 {result['filename']} - {result['prediction']}", expanded=i == 0):
                col_img, col_details = st.columns([1, 2])
                
                with col_img:
                    st.image(result['original_image'], caption="Original", use_container_width=True)
                    if result.get('enhanced_image'):
                        st.image(result['enhanced_image'], caption="Enhanced", use_container_width=True)
                
                with col_details:
                    # Main prediction
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, var(--primary), var(--secondary)); 
                               color: white; padding: 1.5rem; border-radius: 12px; margin-bottom: 1rem; text-align: center;">
                        <h3 style="margin: 0 0 0.5rem 0;">🎯 AI Prediction</h3>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 2rem; font-weight: 800; 
                                   background: rgba(255,255,255,0.2); padding: 0.5rem; border-radius: 8px;">
                            {result['prediction']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Confidence breakdown
                    st.markdown("**🎯 Character Analysis:**")
                    show_confidence_visualization(result['confidences'], result['prediction'])
                    
                    # Technical details
                    if result['enhanced_metrics'].get('char_analysis'):
                        with st.expander("🔬 Advanced Analysis", expanded=False):
                            for char_info in result['enhanced_metrics']['char_analysis']:
                                st.markdown(f"""
                                **Position {char_info['position'] + 1}: {char_info['predicted_char']}**
                                - Confidence: {char_info['confidence']:.3f}
                                - Alternatives: {', '.join([f"{char}({prob:.2f})" for char, prob in char_info['top3_alternatives'][:2]])}
                                """)
        
        # Show more results button
        if len(successful_results) > 3:
            if st.button(f"📋 Show All {len(successful_results)} Results", use_container_width=True):
                st.session_state.show_all_results = True
    
    # Show errors if any
    if failed_results:
        with st.expander(f"❌ Processing Errors ({len(failed_results)})", expanded=False):
            for error_result in failed_results:
                st.error(f"**{error_result['filename']}**: {error_result['error']}")

def save_prediction_to_database(result):
    """Save prediction result to database"""
    try:
        conn = sqlite3.connect('captcha_pro.db')
        cursor = conn.cursor()
        
        # Generate image hash for duplicate detection
        image_hash = hashlib.md5(np.array(result['original_image']).tobytes()).hexdigest()
        
        cursor.execute("""
            INSERT INTO predictions (
                user_id, filename, predicted_text, confidence_scores,
                processing_time, difficulty_level, image_hash, model_version,
                enhancement_applied, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            st.session_state.user_info.get('username', 'anonymous'),
            result['filename'],
            result['prediction'],
            ','.join([f"{c:.4f}" for c in result['confidences']]),
            result['processing_time'],
            result['original_metrics']['difficulty'],
            image_hash,
            result['model_name'],
            1 if result['enhancement_level'] != 'none' else 0,
            datetime.now()
        ))
        
        conn.commit()
        conn.close()
        
    except Exception as e:
        logger.error(f"Error saving to database: {str(e)}")

# -----------------------------
# TRAINING PAGE
# -----------------------------
def training_page():
    """Enhanced training interface with real-time monitoring"""
    show_hero_header("AI Model Training", "Train state-of-the-art CAPTCHA recognition models", "🤖")
    
    # Two-column layout
    col_left, col_right = st.columns([1, 1], gap="large")
    
    with col_left:
        st.markdown("""
        <div class="modern-card">
            <h3 class="gradient-text">⚙️ Training Configuration</h3>
            <p style="color: var(--text-secondary);">Configure your training parameters for optimal performance</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Model settings
        with st.expander("🏗️ Model Architecture", expanded=True):
            model_type = st.selectbox(
                "Model Type", 
                ["Standard CNN", "Advanced CNN with Attention"],
                index=1,
                help="Choose between standard or advanced model architecture"
            )
            
            model_name = st.text_input(
                "Model Name", 
                value=f"captcha_model_{datetime.now().strftime('%Y%m%d_%H%M')}",
                help="Unique name for your trained model"
            )
        
        # Training parameters
        with st.expander("📊 Training Parameters", expanded=True):
            col_param1, col_param2 = st.columns(2)
            
            with col_param1:
                epochs = st.number_input("Epochs", min_value=1, max_value=200, value=30)
                learning_rate = st.number_input("Learning Rate", min_value=1e-6, max_value=1e-1, value=0.001, format="%.6f")
                batch_size = st.selectbox("Batch Size", [8, 16, 32, 64], index=2)
            
            with col_param2:
                optimizer_type = st.selectbox("Optimizer", ["Adam", "AdamW", "SGD"], index=1)
                weight_decay = st.number_input("Weight Decay", min_value=0.0, max_value=0.01, value=0.0001, format="%.6f")
                validation_split = st.slider("Validation Split", 0.1, 0.3, 0.2)
        
        # Data settings
        with st.expander("📁 Dataset Configuration", expanded=True):
            dataset_path = st.text_input("Dataset Path", value=DEFAULT_DATASET_PATH)
            data_augmentation = st.checkbox("Data Augmentation", value=True)
            early_stopping = st.checkbox("Early Stopping", value=True)
        
        # Advanced options
        with st.expander("🔧 Advanced Options", expanded=False):
            scheduler_type = st.selectbox("LR Scheduler", ["None", "StepLR", "ReduceLROnPlateau"], index=2)
            gradient_clipping = st.checkbox("Gradient Clipping", value=True)
            mixed_precision = st.checkbox("Mixed Precision Training", value=False)
            auto_select_model = st.checkbox("Auto-select Best Model", value=True, help="Automatically load the best model after training")
    
    with col_right:
        st.markdown("""
        <div class="modern-card">
            <h3 class="gradient-text">📊 Training Monitor</h3>
            <p style="color: var(--text-secondary);">Real-time training progress and metrics</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Dataset validation
        if os.path.exists(dataset_path):
            try:
                dataset_files = list(Path(dataset_path).glob("*.png"))
                train_size = int(len(dataset_files) * (1 - validation_split))
                val_size = len(dataset_files) - train_size
                
                show_metrics_grid([
                    ("Total Images", f"{len(dataset_files):,}", None),
                    ("Training Set", f"{train_size:,}", None),
                    ("Validation Set", f"{val_size:,}", None),
                    ("Est. Duration", f"{epochs * len(dataset_files) // (batch_size * 100):.0f}min", None)
                ])
                
                # Training controls
                st.markdown("### 🚀 Training Control")
                
                col_train1, col_train2 = st.columns(2)
                with col_train1:
                    start_training = st.button(
                        "🚀 Start Training", 
                        use_container_width=True, 
                        type="primary",
                        disabled=st.session_state.get('training_active', False)
                    )
                
                with col_train2:
                    if st.session_state.get('training_active', False):
                        if st.button("⏹️ Stop Training", use_container_width=True, type="secondary"):
                            st.session_state.training_active = False
                            st.warning("Training will stop after current epoch")
                
                # Start training process
                if start_training:
                    st.session_state.training_active = True
                    train_advanced_model(
                        model_name, model_type, epochs, learning_rate, batch_size,
                        optimizer_type, weight_decay, scheduler_type, validation_split,
                        dataset_path, data_augmentation, early_stopping,
                        gradient_clipping, mixed_precision, auto_select_model
                    )
                
            except Exception as e:
                st.error(f"❌ Dataset validation error: {str(e)}")
        else:
            st.error(f"❌ Dataset path not found: {dataset_path}")
            st.info("💡 Please check the dataset path and ensure it contains PNG images")

def train_advanced_model(model_name, model_type, epochs, learning_rate, batch_size,
                        optimizer_type, weight_decay, scheduler_type, validation_split,
                        dataset_path, data_augmentation, early_stopping,
                        gradient_clipping, mixed_precision, auto_select_model):
    """Advanced model training with comprehensive monitoring"""
    
    # Create monitoring containers
    progress_container = st.container()
    metrics_container = st.container()
    visualization_container = st.container()
    
    try:
        with progress_container:
            progress_bar = st.progress(0)
            status_text = st.empty()
            epoch_info = st.empty()
        
        # Initialize model
        if model_type == "Advanced CNN with Attention":
            model = AdvancedCaptchaModel().to(DEVICE)
        else:
            model = CaptchaModel().to(DEVICE)
        
        # Prepare data transforms
        if data_augmentation:
            train_transform = transforms.Compose([
                transforms.Resize((50, 100)),
                transforms.RandomRotation(degrees=15),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        else:
            train_transform = transforms.Compose([
                transforms.Resize((50, 100)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        
        val_transform = transforms.Compose([
            transforms.Resize((50, 100)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        # Load dataset
        status_text.text("📂 Loading dataset...")
        full_dataset = EnhancedCaptchaDataset(dataset_path, train_transform, augment=data_augmentation)
        
        # Split dataset
        train_size = int((1 - validation_split) * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Apply validation transform
        val_dataset.dataset.transform = val_transform
        val_dataset.dataset.augment = False
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=0, pin_memory=torch.cuda.is_available()
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=torch.cuda.is_available()
        )
        
        # Setup optimizer
        if optimizer_type == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        elif optimizer_type == "AdamW":
            optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        else:
            optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
        
        # Setup scheduler
        scheduler = None
        if scheduler_type == "StepLR":
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=epochs//3, gamma=0.1)
        elif scheduler_type == "ReduceLROnPlateau":
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        
        # Mixed precision scaler
        scaler = torch.cuda.amp.GradScaler() if mixed_precision and torch.cuda.is_available() else None
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Training variables
        best_val_accuracy = 0.0
        patience_counter = 0
        training_history = []
        
        status_text.text("🚀 Starting training...")
        
        # Training loop
        for epoch in range(epochs):
            if not st.session_state.get('training_active', True):
                st.warning("Training stopped by user")
                break
            
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (images, labels) in enumerate(train_loader):
                if not st.session_state.get('training_active', True):
                    break
                
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                
                optimizer.zero_grad()
                
                # Forward pass with mixed precision
                if scaler:
                    with torch.cuda.amp.autocast():
                        outputs = model(images)
                        loss = 0
                        for i in range(CAPTCHA_LENGTH):
                            loss += criterion(outputs[:, i, :], labels[:, i])
                    
                    scaler.scale(loss).backward()
                    
                    if gradient_clipping:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = model(images)
                    loss = 0
                    for i in range(CAPTCHA_LENGTH):
                        loss += criterion(outputs[:, i, :], labels[:, i])
                    
                    loss.backward()
                    
                    if gradient_clipping:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                
                train_loss += loss.item()
                
                # Calculate accuracy
                predictions = torch.argmax(outputs, dim=2)
                train_correct += (predictions == labels).all(dim=1).sum().item()
                train_total += labels.size(0)
                
                # Update progress
                batch_progress = (batch_idx + 1) / len(train_loader)
                overall_progress = (epoch + batch_progress) / epochs
                progress_bar.progress(overall_progress)
                
                # Update status
                if batch_idx % 10 == 0:
                    current_acc = train_correct / train_total if train_total > 0 else 0
                    status_text.text(f"🔄 Epoch {epoch+1}/{epochs} - Batch {batch_idx+1}/{len(train_loader)} - Acc: {current_acc:.3f}")
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    if not st.session_state.get('training_active', True):
                        break
                    
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    
                    if scaler:
                        with torch.cuda.amp.autocast():
                            outputs = model(images)
                            loss = 0
                            for i in range(CAPTCHA_LENGTH):
                                loss += criterion(outputs[:, i, :], labels[:, i])
                    else:
                        outputs = model(images)
                        loss = 0
                        for i in range(CAPTCHA_LENGTH):
                            loss += criterion(outputs[:, i, :], labels[:, i])
                    
                    val_loss += loss.item()
                    
                    predictions = torch.argmax(outputs, dim=2)
                    val_correct += (predictions == labels).all(dim=1).sum().item()
                    val_total += labels.size(0)
            
            # Calculate metrics
            train_accuracy = train_correct / train_total if train_total > 0 else 0
            val_accuracy = val_correct / val_total if val_total > 0 else 0
            avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else 0
            avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
            
            # Update scheduler
            if scheduler:
                if scheduler_type == "ReduceLROnPlateau":
                    scheduler.step(avg_val_loss)
                else:
                    scheduler.step()
            
            current_lr = optimizer.param_groups[0]['lr']
            
            # Display epoch results
            with epoch_info:
                col_e1, col_e2, col_e3, col_e4 = st.columns(4)
                with col_e1:
                    st.metric(f"Epoch {epoch+1}", f"Train Acc: {train_accuracy:.3f}")
                with col_e2:
                    st.metric("Validation", f"Val Acc: {val_accuracy:.3f}")
                with col_e3:
                    st.metric("Loss", f"Train: {avg_train_loss:.4f}")
                with col_e4:
                    st.metric("Learning Rate", f"{current_lr:.2e}")
            
            # Save metrics to database
            save_training_metrics_to_database(
                model_name, epoch+1, avg_train_loss, train_accuracy,
                avg_val_loss, val_accuracy, current_lr, batch_size, model_type
            )
            
            # Track training history
            training_history.append({
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'train_accuracy': train_accuracy,
                'val_loss': avg_val_loss,
                'val_accuracy': val_accuracy,
                'learning_rate': current_lr
            })
            
            # Model saving logic
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                patience_counter = 0
                
                # Save best model
                best_model_path = f"{model_name}_best.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                    'epoch': epoch,
                    'val_accuracy': val_accuracy,
                    'model_type': model_type,
                    'training_config': {
                        'learning_rate': learning_rate,
                        'batch_size': batch_size,
                        'optimizer_type': optimizer_type,
                        'data_augmentation': data_augmentation
                    }
                }, best_model_path)
                
                # Update model registry
                register_model(best_model_path, model_name, val_accuracy, model_type)
                
            else:
                patience_counter += 1
            
            # Early stopping
            if early_stopping and patience_counter >= 10:
                st.warning(f"⏹️ Early stopping at epoch {epoch+1}")
                break
            
            # Update visualization every 5 epochs
            if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                update_training_visualization(training_history, visualization_container)
        
        # Training completed
        progress_bar.progress(1.0)
        status_text.text("✅ Training completed!")
        
        # Save final model
        final_model_path = f"{model_name}_final.pth"
        torch.save({
            'model_state_dict': model.state_dict(),
            'training_history': training_history,
            'final_metrics': {
                'best_val_accuracy': best_val_accuracy,
                'final_val_accuracy': val_accuracy,
                'total_epochs': epoch + 1
            },
            'model_type': model_type
        }, final_model_path)
        
        # Auto-select the best model if requested
        if auto_select_model:
            success = model_manager.load_model(best_model_path, f"{model_name} (Best)")
            if success:
                st.success(f"✅ Best model automatically loaded: {model_name}")
            else:
                st.warning("⚠️ Could not auto-load the trained model")
        
        # Display final results
        st.success(f"🎉 Training completed successfully!")
        
        with metrics_container:
            show_metrics_grid([
                ("Best Validation Acc", f"{best_val_accuracy:.2%}", None),
                ("Final Train Acc", f"{train_accuracy:.2%}", None),
                ("Total Epochs", epoch + 1, None),
                ("Model Type", model_type.split()[0], None)
            ])
        
        # Log training completion
        AuthManager.log_activity(
            st.session_state.user_info.get('username', 'anonymous'),
            'model_training_completed',
            f"Trained {model_name}: {epoch+1} epochs, {best_val_accuracy:.3f} best accuracy"
        )
        
        # Provide download buttons
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            if os.path.exists(best_model_path):
                with open(best_model_path, "rb") as f:
                    st.download_button(
                        "📥 Download Best Model",
                        data=f.read(),
                        file_name=f"{model_name}_best.pth",
                        mime="application/octet-stream",
                        use_container_width=True
                    )
        
        with col_d2:
            if os.path.exists(final_model_path):
                with open(final_model_path, "rb") as f:
                    st.download_button(
                        "📥 Download Final Model",
                        data=f.read(),
                        file_name=f"{model_name}_final.pth",
                        mime="application/octet-stream",
                        use_container_width=True
                    )
        
    except Exception as e:
        st.error(f"❌ Training failed: {str(e)}")
        logger.error(f"Training error: {str(e)}")
    
    finally:
        st.session_state.training_active = False

def save_training_metrics_to_database(model_name, epoch, train_loss, train_acc, val_loss, val_acc, lr, batch_size, model_type):
    """Save training metrics to database"""
    try:
        conn = sqlite3.connect('captcha_pro.db')
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO training_metrics (
                model_name, epoch, train_loss, train_accuracy, val_loss, val_accuracy, 
                learning_rate, batch_size, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (model_name, epoch, train_loss, train_acc, val_loss, val_acc, lr, batch_size, datetime.now()))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Error saving training metrics: {str(e)}")

def register_model(model_path, model_name, accuracy, model_type):
    """Register model in the model registry"""
    try:
        file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
        
        conn = sqlite3.connect('captcha_pro.db')
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT OR REPLACE INTO model_registry (
                model_name, model_path, accuracy, model_type, file_size_mb, 
                created_by, is_active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            model_name, model_path, accuracy, model_type, file_size,
            st.session_state.user_info.get('username', 'anonymous'),
            1, datetime.now()
        ))
        
        conn.commit()
        conn.close()
        
    except Exception as e:
        logger.error(f"Error registering model: {str(e)}")

def update_training_visualization(history, container):
    """Update real-time training visualization"""
    if not history:
        return
    
    df = pd.DataFrame(history)
    
    with container:
        st.markdown("### 📈 Training Progress")
        
        # Create subplot for metrics
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Loss Evolution', 'Accuracy Progress', 'Learning Rate', 'Combined View'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": True}]]
        )
        
        # Loss plot
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['train_loss'], name='Train Loss', 
                      line=dict(color=COLORS['primary'], width=3)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['val_loss'], name='Val Loss', 
                      line=dict(color=COLORS['danger'], width=3, dash='dot')),
            row=1, col=1
        )
        
        # Accuracy plot
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['train_accuracy'], name='Train Acc', 
                      line=dict(color=COLORS['success'], width=3)),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['val_accuracy'], name='Val Acc', 
                      line=dict(color=COLORS['warning'], width=3, dash='dot')),
            row=1, col=2
        )
        
        # Learning rate
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['learning_rate'], name='LR', 
                      line=dict(color=COLORS['secondary'], width=3)),
            row=2, col=1
        )
        
        # Combined view
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['val_accuracy'], name='Val Accuracy', 
                      line=dict(color=COLORS['success'], width=4)),
            row=2, col=2
        )
        fig.add_trace(
            go.Scatter(x=df['epoch'], y=df['val_loss'], name='Val Loss', 
                      line=dict(color=COLORS['danger'], width=3), yaxis='y2'),
            row=2, col=2, secondary_y=True
        )
        
        # Update layout
        fig.update_layout(
            height=600,
            showlegend=True,
            template="plotly_dark",
            title_text="Real-time Training Metrics",
            title_x=0.5,
            font=dict(family="Inter", color="white")
        )
        
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# TOOLS PAGE
# -----------------------------
def tools_page():
    """Enhanced tools page with professional CAPTCHA generator"""
    show_hero_header("CAPTCHA Tools", "Professional tools for generation, analysis, and batch processing", "🛠️")
    
    tab1, tab2, tab3 = st.tabs(["🎨 Generate CAPTCHAs", "🔍 Analysis Tools", "📊 Batch Operations"])
    
    with tab1:
        captcha_generator_interface()
    
    with tab2:
        analysis_tools_interface()
    
    with tab3:
        batch_operations_interface()

def captcha_generator_interface():
    """CAPTCHA generation interface"""
    st.markdown("""
    <div class="modern-card">
        <h3 class="gradient-text">🎨 Professional CAPTCHA Generator</h3>
        <p style="color: var(--text-secondary);">Create high-quality CAPTCHA images with advanced styling options</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_left, col_right = st.columns([1, 1], gap="large")
    
    with col_left:
        # Generation settings
        st.markdown("### ⚙️ Generation Settings")
        
        num_captchas = st.number_input("Number of CAPTCHAs", min_value=1, max_value=1000, value=50)
        captcha_text = st.text_input("Custom Text (optional)", max_chars=CAPTCHA_LENGTH, 
                                   help=f"Leave empty for random text (max {CAPTCHA_LENGTH} characters)")
        
        col_style1, col_style2 = st.columns(2)
        with col_style1:
            style = st.selectbox("Visual Style", ["modern", "classic", "artistic"], index=0)
            width = st.slider("Width", 200, 800, 400, step=50)
        
        with col_style2:
            height = st.slider("Height", 80, 300, 160, step=20)
            include_answers = st.checkbox("Include Answer Key", value=True)
        
        # Preview settings
        st.markdown("### 👀 Preview Options")
        show_preview = st.checkbox("Show Live Preview", value=True)
        preview_count = st.slider("Preview Samples", 1, 10, 3) if show_preview else 0
        
        # Generate button
        if st.button("🚀 Generate CAPTCHA Collection", use_container_width=True, type="primary"):
            generate_captcha_collection(
                num_captchas, captcha_text, style, width, height, 
                include_answers, show_preview, preview_count
            )
    
    with col_right:
        st.markdown("### 🖼️ Live Preview")
        
        if show_preview:
            # Generate preview samples
            preview_samples = []
            for i in range(preview_count):
                if captcha_text:
                    text = captcha_text
                else:
                    text = ''.join(random.choices(CHARS, k=CAPTCHA_LENGTH))
                
                img = ProfessionalCaptchaGenerator.generate_styled_captcha(text, style, width, height)
                preview_samples.append((img, text))
            
            # Display preview
            for i, (img, text) in enumerate(preview_samples):
                st.image(img, caption=f"Sample {i+1}: {text}", use_container_width=True)
        else:
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: var(--text-muted);">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🎨</div>
                <h4>Preview Disabled</h4>
                <p>Enable "Show Live Preview" to see sample CAPTCHAs</p>
            </div>
            """, unsafe_allow_html=True)

def generate_captcha_collection(num_captchas, custom_text, style, width, height, include_answers, show_preview, preview_count):
    """Generate and package CAPTCHA collection"""
    try:
        zip_buffer = io.BytesIO()
        answer_key = []
        
        with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zip_file:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i in range(num_captchas):
                # Generate text
                if custom_text:
                    text = custom_text
                else:
                    text = ''.join(random.choices(CHARS, k=CAPTCHA_LENGTH))
                
                # Update progress
                progress = (i + 1) / num_captchas
                progress_bar.progress(progress)
                status_text.text(f"🎨 Generating CAPTCHA {i+1}/{num_captchas}: {text}")
                
                # Generate image
                img = ProfessionalCaptchaGenerator.generate_styled_captcha(text, style, width, height)
                
                # Save to zip
                img_bytes = io.BytesIO()
                img.save(img_bytes, format="PNG", optimize=True)
                filename = f"{text}_{i+1:04d}_{style}.png"
                zip_file.writestr(filename, img_bytes.getvalue())
                
                answer_key.append(f"{filename}: {text}")
            
            # Add answer key
            if include_answers:
                answer_content = "\n".join(answer_key)
                zip_file.writestr("answer_key.txt", answer_content)
            
            # Add metadata
            metadata = {
                "generated_at": datetime.now().isoformat(),
                "total_captchas": num_captchas,
                "style": style,
                "dimensions": f"{width}x{height}",
                "generator_version": "CAPTCHA Pro v2.0",
                "custom_text": custom_text if custom_text else "random"
            }
            zip_file.writestr("metadata.json", json.dumps(metadata, indent=2))
        
        # Clear progress
        progress_bar.empty()
        status_text.empty()
        
        zip_buffer.seek(0)
        total_size = len(zip_buffer.getvalue()) / (1024 * 1024)
        
        # Success message and metrics
        st.success(f"✅ Generated {num_captchas} professional CAPTCHAs!")
        
        show_metrics_grid([
            ("Images Created", num_captchas, None),
            ("Bundle Size", f"{total_size:.2f} MB", None),
            ("Style", style.title(), None),
            ("Resolution", f"{width}×{height}", None)
        ])
        
        # Download button
        st.download_button(
            label="📥 Download CAPTCHA Collection",
            data=zip_buffer.getvalue(),
            file_name=f"captcha_collection_{style}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
            mime="application/zip",
            use_container_width=True,
            help="Download ZIP containing all CAPTCHAs, answer key, and metadata"
        )
        
    except Exception as e:
        st.error(f"❌ Generation failed: {str(e)}")
        logger.error(f"CAPTCHA generation error: {str(e)}")

def analysis_tools_interface():
    """Analysis tools interface"""
    st.markdown("""
    <div class="modern-card">
        <h3 class="gradient-text">🔍 Advanced Analysis Tools</h3>
        <p style="color: var(--text-secondary);">Comprehensive image analysis and quality assessment</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload Image for Analysis", type=["png", "jpg", "jpeg", "bmp"])
    
    if uploaded_file:
        analyze_single_image(uploaded_file)

def analyze_single_image(uploaded_file):
    """Analyze a single image comprehensively"""
    try:
        image = Image.open(uploaded_file)
        
        col_img, col_analysis = st.columns([1, 1], gap="large")
        
        with col_img:
            st.markdown("### 🖼️ Image Display")
            st.image(image, caption="Original Image", use_container_width=True)
            
            # Enhancement preview
            enhanced_light = AdvancedImageProcessor.enhance_image(image, 'light')
            enhanced_medium = AdvancedImageProcessor.enhance_image(image, 'medium')
            enhanced_heavy = AdvancedImageProcessor.enhance_image(image, 'heavy')
            
            with st.expander("🎨 Enhancement Preview", expanded=False):
                col_e1, col_e2, col_e3 = st.columns(3)
                with col_e1:
                    st.image(enhanced_light, caption="Light Enhancement", use_container_width=True)
                with col_e2:
                    st.image(enhanced_medium, caption="Medium Enhancement", use_container_width=True)
                with col_e3:
                    st.image(enhanced_heavy, caption="Heavy Enhancement", use_container_width=True)
        
        with col_analysis:
            st.markdown("### 📊 Image Metrics")
            
            # Calculate comprehensive metrics
            metrics = AdvancedImageProcessor.calculate_image_metrics(image)
            
            # Display metrics in cards
            col_m1, col_m2 = st.columns(2)
            
            with col_m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{metrics['difficulty']}</div>
                    <div class="metric-label">Difficulty Level</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{metrics['complexity_score']:.3f}</div>
                    <div class="metric-label">Complexity Score</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_m2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{metrics['contrast']:.3f}</div>
                    <div class="metric-label">Contrast Ratio</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{metrics['edge_density']:.3f}</div>
                    <div class="metric-label">Edge Density</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Detailed metrics
            with st.expander("🔬 Detailed Metrics", expanded=True):
                st.markdown(f"""
                **📊 Statistical Analysis:**
                - Mean Brightness: {metrics['mean_brightness']:.1f}
                - Brightness Std: {metrics['std_brightness']:.1f}
                - Information Entropy: {metrics['entropy']:.2f}
                - Noise Estimate: {metrics['noise_estimate']:.2f}
                
                **📏 Image Properties:**
                - Dimensions: {image.size[0]} × {image.size[1]} pixels
                - Color Mode: {image.mode}
                - File Size: {len(uploaded_file.getvalue()) / 1024:.1f} KB
                """)
            
            # AI Prediction if model is available
            if model_manager.model_loaded:
                st.markdown("### 🤖 AI Prediction")
                
                # Process for AI
                processed_image = image.convert('L')
                transform = transforms.Compose([
                    transforms.Resize((50, 100)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5], std=[0.5])
                ])
                
                image_tensor = transform(processed_image)
                prediction, confidences, ai_metrics = model_manager.predict_with_enhanced_analysis(image_tensor)
                
                # Display prediction
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, var(--primary), var(--secondary)); 
                           color: white; padding: 1.5rem; border-radius: 12px; text-align: center; margin-bottom: 1rem;">
                    <h4 style="margin: 0 0 0.5rem 0;">🎯 AI Prediction</h4>
                    <div style="font-family: 'JetBrains Mono', monospace; font-size: 2rem; font-weight: 800;">
                        {prediction}
                    </div>
                    <div style="font-size: 0.9rem; opacity: 0.9; margin-top: 0.5rem;">
                        Confidence: {ai_metrics['avg_confidence']:.1%} | Time: {ai_metrics['processing_time']:.3f}s
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Character analysis
                show_confidence_visualization(confidences, prediction)
    
    except Exception as e:
        st.error(f"❌ Analysis failed: {str(e)}")
        logger.error(f"Image analysis error: {str(e)}")

def batch_operations_interface():
    """Batch operations interface"""
    st.markdown("""
    <div class="modern-card">
        <h3 class="gradient-text">📊 Batch Operations</h3>
        <p style="color: var(--text-secondary);">Process multiple images with comprehensive reporting</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Upload Multiple Images", 
        type=["png", "jpg", "jpeg", "bmp"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.success(f"📁 {len(uploaded_files)} files ready for processing")
        
        # Batch options
        col_opt1, col_opt2 = st.columns(2)
        
        with col_opt1:
            operation = st.selectbox(
                "Operation Type", 
                ["Quality Analysis", "AI Prediction", "Enhancement", "Format Conversion"],
                help="Choose the type of batch operation"
            )
            
            export_format = st.selectbox("Export Format", ["CSV", "JSON", "Excel"], index=0)
        
        with col_opt2:
            include_images = st.checkbox("Include Processed Images", value=False)
            detailed_report = st.checkbox("Detailed Report", value=True)
        
        if st.button("🚀 Start Batch Processing", use_container_width=True, type="primary"):
            process_batch_operations(uploaded_files, operation, export_format, include_images, detailed_report)

def process_batch_operations(uploaded_files, operation, export_format, include_images, detailed_report):
    """Process batch operations"""
    results = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, uploaded_file in enumerate(uploaded_files):
        try:
            progress = (i + 1) / len(uploaded_files)
            progress_bar.progress(progress)
            status_text.text(f"🔄 Processing: {uploaded_file.name} ({i+1}/{len(uploaded_files)})")
            
            image = Image.open(uploaded_file)
            
            if operation == "Quality Analysis":
                metrics = AdvancedImageProcessor.calculate_image_metrics(image)
                result = {
                    'filename': uploaded_file.name,
                    'difficulty': metrics['difficulty'],
                    'complexity_score': metrics['complexity_score'],
                    'contrast': metrics['contrast'],
                    'edge_density': metrics['edge_density'],
                    'mean_brightness': metrics['mean_brightness'],
                    'entropy': metrics['entropy']
                }
            
            elif operation == "AI Prediction" and model_manager.model_loaded:
                processed_image = image.convert('L')
                transform = transforms.Compose([
                    transforms.Resize((50, 100)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5], std=[0.5])
                ])
                
                image_tensor = transform(processed_image)
                prediction, confidences, ai_metrics = model_manager.predict_with_enhanced_analysis(image_tensor)
                
                result = {
                    'filename': uploaded_file.name,
                    'prediction': prediction,
                    'avg_confidence': ai_metrics['avg_confidence'],
                    'processing_time': ai_metrics['processing_time'],
                                         'model_name': ai_metrics['model_name'],
                    'confidence_scores': ','.join([f"{c:.3f}" for c in confidences])
                }
            
            elif operation == "Enhancement":
                enhanced_image = AdvancedImageProcessor.enhance_image(image, 'medium')
                result = {
                    'filename': uploaded_file.name,
                    'status': 'enhanced',
                    'file_size_kb': len(uploaded_file.getvalue()) / 1024
                }
                
                if include_images:
                    img_bytes = io.BytesIO()
                    enhanced_image.save(img_bytes, format="PNG")
                    result['processed_image'] = base64.b64encode(img_bytes.getvalue()).decode()
            
            else:
                result = {
                    'filename': uploaded_file.name,
                    'status': 'processed',
                    'file_size_kb': len(uploaded_file.getvalue()) / 1024
                }
            
            results.append(result)
            
        except Exception as e:
            results.append({
                'filename': uploaded_file.name,
                'error': str(e)
            })
    
    # Clear progress
    progress_bar.empty()
    status_text.empty()
    
    # Display results
    successful_results = [r for r in results if 'error' not in r]
    
    if successful_results:
        st.success(f"✅ Processed {len(successful_results)} files successfully!")
        
        # Create export data
        df = pd.DataFrame(successful_results)
        
        if export_format == "CSV":
            csv_data = df.to_csv(index=False)
            st.download_button(
                "📥 Download CSV Report",
                data=csv_data,
                file_name=f"batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        elif export_format == "JSON":
            json_data = df.to_json(orient='records', indent=2)
            st.download_button(
                "📥 Download JSON Report",
                data=json_data,
                file_name=f"batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True
            )
        
        # Show preview of results
        if detailed_report:
            st.markdown("### 📋 Results Preview")
            st.dataframe(df.head(10), use_container_width=True)

# -----------------------------
# MAIN APPLICATION
# -----------------------------
def main():
    """Main application with enhanced navigation and professional design"""
    setup_page()
    
    # Initialize session state
    if "user_authenticated" not in st.session_state:
        st.session_state.user_authenticated = False
    if "user_info" not in st.session_state:
        st.session_state.user_info = {}
    if "latest_results" not in st.session_state:
        st.session_state.latest_results = []
    if "training_active" not in st.session_state:
        st.session_state.training_active = False
    if "redirect_to_training" not in st.session_state:
        st.session_state.redirect_to_training = False
    
    # Authentication check
    if not st.session_state.user_authenticated:
        login_page()
        return
    
    # Auto-load model if not loaded
    if not model_manager.model_loaded:
        with st.spinner("🤖 Initializing AI system..."):
            try:
                success = model_manager.auto_load_best_model()
                if success:
                    logger.info(f"Auto-loaded model: {model_manager.current_model_name}")
            except Exception as e:
                logger.error(f"Model auto-load error: {str(e)}")
    
    # Enhanced sidebar with professional design
    with st.sidebar:
        # User profile section
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, {COLORS['primary']}, {COLORS['secondary']}); 
                    padding: 2rem; border-radius: 16px; color: white; margin-bottom: 2rem; position: relative; overflow: hidden;">
            <div style="position: absolute; top: -50%; right: -50%; width: 200%; height: 200%; 
                       background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%); 
                       animation: float 8s ease-in-out infinite;"></div>
            <div style="position: relative; z-index: 1;">
                <div style="display: flex; align-items: center; margin-bottom: 1rem;">
                    <div style="background: rgba(255,255,255,0.2); border-radius: 50%; 
                               width: 50px; height: 50px; display: flex; align-items: center; 
                               justify-content: center; margin-right: 1rem;">
                        <span style="font-size: 1.5rem;">👤</span>
                    </div>
                    <div>
                        <h3 style="margin: 0; font-size: 1.2rem; font-weight: 700;">Welcome Back!</h3>
                        <p style="margin: 0; opacity: 0.9; font-size: 1rem;">{st.session_state.user_info['username']}</p>
                    </div>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="background: rgba(255,255,255,0.2); padding: 0.5rem 1rem; 
                               border-radius: 25px; font-size: 0.85rem; font-weight: 600;">
                        {st.session_state.user_info['role'].upper()}
                    </span>
                    <span style="font-size: 0.85rem; opacity: 0.8;">
                        {datetime.now().strftime('%H:%M')}
                    </span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Enhanced navigation menu
        st.markdown("### 🧭 Navigation Center")
        
        # Create navigation options based on user role
        nav_options = [
            ("🔍", "AI Recognition", "prediction"),
            ("📊", "Analytics", "analytics"),
            ("🛠️", "Tools", "tools")
        ]
        
        if st.session_state.user_info.get('role') in ['admin', 'user']:
            nav_options.append(("🤖", "Train Models", "training"))
        
        if st.session_state.user_info.get('role') == 'admin':
            nav_options.append(("👥", "User Management", "users"))
        
        # Navigation selection
        selected_page = None
        for icon, label, key in nav_options:
            if st.button(f"{icon} {label}", use_container_width=True, key=f"nav_{key}"):
                selected_page = key
                if key == "training":
                    st.session_state.redirect_to_training = False
        
        # Handle redirect to training
        if st.session_state.get('redirect_to_training', False):
            selected_page = "training"
            st.session_state.redirect_to_training = False
        
        # Default to prediction if no selection
        if selected_page is None:
            selected_page = "prediction"
        
        st.markdown("---")
        
        # System status section
        st.markdown("### 🤖 System Status")
        
        # Model status indicator
        if model_manager.model_loaded:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {COLORS['success']}, #22c55e); 
                       color: white; padding: 1.5rem; border-radius: 12px; margin-bottom: 1rem; text-align: center;">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">✅</div>
                <div style="font-weight: 700; margin-bottom: 0.5rem;">AI Model Active</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">{model_manager.current_model_name}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {COLORS['warning']}, #fbbf24); 
                       color: white; padding: 1.5rem; border-radius: 12px; margin-bottom: 1rem; text-align: center;">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">⚠️</div>
                <div style="font-weight: 700; margin-bottom: 0.5rem;">Model Not Loaded</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Train or load a model</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Quick system stats
        try:
            conn = sqlite3.connect('captcha_pro.db')
            
            total_predictions = pd.read_sql_query("SELECT COUNT(*) as count FROM predictions", conn).iloc[0]['count']
            total_models = pd.read_sql_query("SELECT COUNT(*) as count FROM model_registry", conn).iloc[0]['count']
            recent_activity = pd.read_sql_query("""
                SELECT COUNT(*) as count FROM activity_logs 
                WHERE timestamp > datetime('now', '-1 hour')
            """, conn).iloc[0]['count']
            
            conn.close()
            
            st.markdown("### 📈 Quick Stats")
            st.markdown(f"""
            <div style="background: {COLORS['bg_card']}; border: 1px solid {COLORS['border']}; 
                       border-radius: 12px; padding: 1.5rem;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.75rem; color: {COLORS['text_primary']};">
                    <span style="font-size: 0.9rem;">Total Predictions</span>
                    <strong style="color: {COLORS['accent']};">{total_predictions:,}</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.75rem; color: {COLORS['text_primary']};">
                    <span style="font-size: 0.9rem;">Available Models</span>
                    <strong style="color: {COLORS['accent']};">{total_models}</strong>
                </div>
                <div style="display: flex; justify-content: space-between; color: {COLORS['text_primary']};">
                    <span style="font-size: 0.9rem;">Recent Activity</span>
                    <strong style="color: {COLORS['accent']};">{recent_activity}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            logger.error(f"Error fetching sidebar stats: {str(e)}")
        
        # Training status indicator
        if st.session_state.get('training_active', False):
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {COLORS['primary']}, {COLORS['secondary']}); 
                       color: white; padding: 1.5rem; border-radius: 12px; margin: 1rem 0; text-align: center;">
                <div class="loading-spinner" style="display: inline-block; margin-bottom: 0.5rem;"></div>
                <div style="font-weight: 700; margin-bottom: 0.5rem;">Training Active</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Model training in progress</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Action buttons
        col_refresh, col_logout = st.columns(2)
        
        with col_refresh:
            if st.button("🔄", use_container_width=True, help="Refresh"):
                st.rerun()
        
        with col_logout:
            if st.button("🚪", use_container_width=True, help="Logout"):
                # Log logout
                AuthManager.log_activity(
                    st.session_state.user_info['username'], 
                    'logout',
                    "User logged out"
                )
                
                # Clear session
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                
                st.success("✅ Logged out successfully")
                time.sleep(1)
                st.rerun()
        
        # Footer
        st.markdown("---")
        st.markdown(f"""
        <div style="text-align: center; color: {COLORS['text_muted']}; font-size: 0.8rem;">
            <div style="font-weight: 700; color: {COLORS['accent']}; margin-bottom: 0.25rem;">CAPTCHA Pro v2.0</div>
            <div>AI-Powered Recognition</div>
            <div style="margin-top: 0.5rem;">Built with ❤️ using Streamlit</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Main content routing with error handling
    try:
        if selected_page == "prediction":
            prediction_page()
        elif selected_page == "analytics":
            analytics_page()
        elif selected_page == "tools":
            tools_page()
        elif selected_page == "training":
            training_page()
        elif selected_page == "users":
            user_management_page()
        else:
            # Fallback to prediction page
            prediction_page()
            
    except Exception as e:
        st.error(f"❌ Page loading error: {str(e)}")
        logger.error(f"Page routing error for {selected_page}: {str(e)}")
        
        # Show fallback content
        st.markdown("""
        <div class="error-message">
            <strong>⚠️ Page Loading Error</strong><br>
            An error occurred while loading the requested page. Please try refreshing or contact support.
        </div>
        """, unsafe_allow_html=True)
        
        # Provide navigation options
        col_nav1, col_nav2, col_nav3 = st.columns(3)
        with col_nav1:
            if st.button("🔍 Go to Recognition", use_container_width=True):
                st.session_state.page_override = "prediction"
                st.rerun()
        with col_nav2:
            if st.button("📊 Go to Analytics", use_container_width=True):
                st.session_state.page_override = "analytics"
                st.rerun()
        with col_nav3:
            if st.button("🔄 Refresh Page", use_container_width=True):
                st.rerun()

# -----------------------------
# APPLICATION ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    try:
        # Initialize logging
        logger.info("🚀 Starting CAPTCHA Pro v2.0 application")
        
        # Initialize database
        init_database()
        
        # Run main application
        main()
        
    except Exception as e:
        logger.critical(f"💥 Critical application error: {str(e)}")
        st.error(f"❌ Application startup failed: {str(e)}")
        
        # Emergency fallback
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, {COLORS['danger']}, #f87171); 
                   color: white; padding: 2rem; border-radius: 16px; text-align: center; margin: 2rem;">
            <h2 style="margin: 0 0 1rem 0;">⚠️ System Error</h2>
            <p style="margin: 0; font-size: 1.1rem;">
                CAPTCHA Pro encountered a critical error during startup.<br>
                Please check the application logs and restart the system.
            </p>
            <div style="margin-top: 1.5rem; padding: 1rem; background: rgba(0,0,0,0.2); border-radius: 8px;">
                <strong>Error Details:</strong><br>
                <code style="font-size: 0.9rem;">{str(e)}</code>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Provide restart button
        if st.button("🔄 Restart Application", use_container_width=True, type="primary"):
            st.rerun()
    
    finally:
        logger.info("📝 CAPTCHA Pro application session ended")