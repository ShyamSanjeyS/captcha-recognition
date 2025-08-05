# CAPTCHA Recognition Pro

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8%2B-red?logo=pytorch)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1%2B-brightgreen?logo=streamlit)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-blue.svg?logo=opencv)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An advanced CAPTCHA recognition system with batch processing, user authentication, and comprehensive analytics dashboard.

![Application Interface](CaptchaUI.png)

## ✨ Features

### 🔍 Recognition Capabilities
- Single image prediction
- Batch processing (multiple CAPTCHAs simultaneously)
- Per-character confidence visualization
- Image enhancement preprocessing
- Difficulty level assessment (Easy/Medium/Hard)
- Edge detection visualization

### 📊 Dashboard Features
- JWT-based user authentication (Admin/User roles)
- Real-time performance metrics
- Training data management
- SQLite activity logging
- Exportable results (CSV/Excel)
- Comprehensive analytics dashboard

### 🛠️ Advanced Tools
- CAPTCHA generator with customizable parameters
- Image complexity analyzer
- Model training interface
- User management system (Admin only)

## 🧠 Model Architecture

```python
class CaptchaModel(nn.Module):
    def __init__(self):
        super(CaptchaModel, self).__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 12 * 25, 1024), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(1024, CAPTCHA_LENGTH * len(CHARS))
        )
```

**Specifications:**
- Input: 50×100 grayscale images
- Output: 5-character sequences (0-9, a-z)
- Architecture: 2×(Conv2d+ReLU+MaxPool) → FC layers
- Training: Cross-entropy loss, Adam optimizer

## 🛠️ Tech Stack

| Component          | Technology |
|--------------------|------------|
| Deep Learning      | PyTorch 1.8+ |
| Web Interface      | Streamlit |
| Image Processing   | OpenCV, PIL |
| Database           | SQLite |
| Visualization      | Plotly, Matplotlib |
| Authentication     | JWT, PBKDF2 |
| Styling           | Custom CSS |

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip package manager
- NVIDIA GPU (recommended for training)

### Setup
1. Clone repository:
```bash
git clone https://github.com/ShyamSanjeyS/captcha-recognition.git
cd captcha-recognition
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Add trained model:
- Place `captcha_model.pth` in project root
- Or train a new model using the built-in training interface

4. Launch application:
```bash
streamlit run main.py
```

## 🖥️ Usage

### Login Credentials
| Role    | Username | Password |
|---------|----------|----------|
| Admin   | admin    | admin123 |
| Demo    | (none)   | (none)   |

### Key Workflows

1. **Single Prediction**
   - Upload CAPTCHA image (.png/.jpg)
   - View prediction with confidence scores
   - Submit corrections if needed

2. **Batch Processing**
   - Upload multiple images
   - View results in sortable table
   - Export to CSV

3. **Admin Panel**
   - Upload training data
   - Monitor system metrics
   - View activity logs
   - Manage user accounts

4. **Model Training**
   - Configure training parameters
   - Monitor training progress
   - Save model checkpoints

## 📊 Sample Output

**Batch Prediction Results:**

| Filename      | Prediction | Avg Confidence | Processing Time | Difficulty |
|---------------|------------|----------------|-----------------|------------|
| captcha1.png  | 3ab7x      | 92%            | 0.23s           | Medium     |
| captcha2.png  | n9fk2      | 88%            | 0.21s           | Easy       |

**Character Confidence Visualization:**
```
Character 1: 3 [██████████ 98%]
Character 2: a [█████████ 92%]
Character 3: b [███████████ 95%]
```

## 🗃️ Database Schema
![Schema](schema.png)


## 📜 License

MIT License - See [LICENSE](LICENSE) for details.

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📧 Contact

For support or questions: shyamsanjey.s@gmail.com  
GitHub Issues: [https://github.com/ShyamSanjeyS/captcha-recognition/issues](https://github.com/ShyamSanjeyS/captcha-recognition/issues)

---

