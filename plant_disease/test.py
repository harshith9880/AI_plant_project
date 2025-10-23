import os
import torch
import numpy as np
from glob import glob
from PIL import Image
from torch.utils.data import random_split, Dataset, DataLoader
from torchvision import transforms as T
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import timm
from torchvision.models import resnet18, ResNet18_Weights

torch.manual_seed(2024)

# ==============================
# Paths
# ==============================
DATA_DIR = r"C:\Users\harsh\Documents\AI_project\plant_data\data"
SAVE_DIR = r"C:\Users\harsh\Documents\AI_project\plant_data\models"
SAVE_PREFIX = "resnet18_v3"

os.makedirs(SAVE_DIR, exist_ok=True)

# ==============================
# Custom Dataset
# ==============================
class CustomDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.samples = []
        self.classes = sorted(os.listdir(root))
        self.class2idx = {c: i for i, c in enumerate(self.classes)}
        self.idx2class = {i: c for c, i in self.class2idx.items()}

        for c in self.classes:
            imgs = glob(os.path.join(root, c, "*.jpg"))
            for img in imgs:
                self.samples.append((img, self.class2idx[c]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

# ==============================
# Transforms
# ==============================
train_tfms = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(10),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225])
])

# ==============================
# Training Function
# ==============================
def train_model(data_dir, save_dir, save_prefix, num_epochs=20, batch_size=16, lr=1e-3):
    dataset = CustomDataset(data_dir, transform=train_tfms)

    # Split train/val
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    # DataLoaders with pinned memory for GPU
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, pin_memory=True)

    # Model
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(dataset.classes))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    for epoch in range(num_epochs):
        model.train()
        total_loss, total_correct = 0, 0

        for xb, yb in tqdm(train_dl, desc=f"Epoch {epoch+1}/{num_epochs} Training"):
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
            total_correct += (preds.argmax(1) == yb).sum().item()

        train_loss = total_loss / len(train_ds)
        train_acc = total_correct / len(train_ds)

        # Validation
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                preds = model(xb)
                val_correct += (preds.argmax(1) == yb).sum().item()
        val_acc = val_correct / len(val_ds)

        print(f"Epoch {epoch+1}/{num_epochs}: "
              f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join(save_dir, f"{save_prefix}_best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"💾 Saved best model to {save_path}")

    return model, dataset.classes, dataset.idx2class

# ==============================
# Run Training
# ==============================
if __name__ == "__main__":
    model, classes, idx2class = train_model(DATA_DIR, SAVE_DIR, SAVE_PREFIX,
                                            num_epochs=20, batch_size=16, lr=1e-3)
