# captcha_ocr.py

import os
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# -----------------------------
# CONFIGURATION
# -----------------------------
CAPTCHA_LENGTH = 5  # change based on your data
CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"  # valid characters
CAPTCHA_PATH = r"D:\Placements\projects\capcha\Captcha-Recognition-using-CRNN\captcha_images_v2\captcha_images_v2"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# ENCODING AND DECODING
# -----------------------------

char_to_label = {char: idx for idx, char in enumerate(CHARS)}
label_to_char = {idx: char for char, idx in char_to_label.items()}

def text_to_labels(text):
    return [char_to_label[char] for char in text]

def labels_to_text(labels):
    return ''.join([label_to_char[label] for label in labels])

# -----------------------------
# CUSTOM DATASET
# -----------------------------

class CaptchaDataset(Dataset):
    def __init__(self, image_files, transform=None):
        self.image_files = image_files
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label_str = os.path.basename(img_path).split('.')[0]
        label = text_to_labels(label_str)
        image = Image.open(img_path).convert("L")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label)

# -----------------------------
# SIMPLE CNN MODEL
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
# TRAINING FUNCTION
# -----------------------------

def train_model(model, loader, criterion, optimizer, epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = 0
            for i in range(CAPTCHA_LENGTH):
                loss += criterion(outputs[:, i, :], labels[:, i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")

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
# MAIN FUNCTION
# -----------------------------

def main():
    transform = transforms.Compose([
        transforms.Resize((50, 100)),
        transforms.ToTensor(),
    ])

    # Load image files
    image_files = [os.path.join(CAPTCHA_PATH, f) for f in os.listdir(CAPTCHA_PATH) if f.endswith('.png')]
    train_files, test_files = train_test_split(image_files, test_size=0.1, random_state=42)

    train_dataset = CaptchaDataset(train_files, transform)
    test_dataset = CaptchaDataset(test_files, transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    model = CaptchaModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Train the model
    train_model(model, train_loader, criterion, optimizer, epochs=10)

    # Save the trained model
    torch.save(model.state_dict(), "captcha_model.pth")
    print("Model saved to captcha_model.pth")

    # OPTIONAL: Load the model again (useful for testing only)
    # model.load_state_dict(torch.load("captcha_model.pth", map_location=DEVICE))
    # model.eval()

    # Test on one sample
    sample_image, sample_label = test_dataset[0]
    prediction = predict(model, sample_image)
    print(f"Prediction: {prediction}")
    print(f"Actual: {labels_to_text(sample_label.numpy())}")

    # Show the test image
    plt.imshow(sample_image.squeeze(0), cmap='gray')
    plt.title(f"Predicted: {prediction}")
    plt.show()


if __name__ == "__main__":
    main()
