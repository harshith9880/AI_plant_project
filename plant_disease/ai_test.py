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
import cv2
import timm

torch.manual_seed(2024)

# ==============================
# Custom Dataset
# ==============================
class CustomDataset(Dataset):
    def __init__(self, root, class_to_idx, transformations=None):
        self.transformations = transformations
        self.class_to_idx = class_to_idx
        self.im_paths = [im_path for im_path in sorted(glob(os.path.join(root, "*", "*")))]

    def __len__(self):
        return len(self.im_paths)

    def __getitem__(self, idx):
        im_path = self.im_paths[idx]
        label_name = os.path.basename(os.path.dirname(im_path))
        label = self.class_to_idx[label_name]
        im = Image.open(im_path).convert("RGB")
        if self.transformations:
            im = self.transformations(im)
        return im, label

# ==============================
# Utilities
# ==============================
def tensor_2_im(im_tensor):
    """Convert tensor image to numpy for plotting"""
    im = im_tensor.clone().detach().cpu()
    im = im.permute(1, 2, 0).numpy()
    if im.shape[2] == 1:  # grayscale
        im = im[:, :, 0]
    return (im - im.min()) / (im.max() - im.min())

# ==============================
# Data Setup
# ==============================
root = r"C:\Users\harsh\Downloads\plant_data\data"
save_dir = r"C:\Users\harsh\Downloads\plant_data\models"
save_prefix = "rexnet_plant"
os.makedirs(save_dir, exist_ok=True)

# Strong Data Augmentation with GaussianBlur before ToTensor
transform = T.Compose([
    T.RandomResizedCrop(224, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(40),
    T.ColorJitter(brightness=0.6, contrast=0.6, saturation=0.6, hue=0.05),
    T.RandomGrayscale(p=0.2),
    T.GaussianBlur(kernel_size=3),  # Applies on PIL image - supported
    T.ToTensor(),                   # Convert to tensor after all PIL transforms
    T.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3)),
])

classes = {cls_name: idx for idx, cls_name in enumerate(sorted(os.listdir(root)))}
dataset = CustomDataset(root, class_to_idx=classes, transformations=transform)

# Validation split 60/20/20
num_total = len(dataset)
train_size = int(0.6 * num_total)
val_size = int(0.2 * num_total)
test_size = num_total - train_size - val_size
train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])

train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=32, shuffle=False)
ts_dl = DataLoader(test_ds, batch_size=32, shuffle=False)

# ==============================
# Model Setup
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

m = timm.create_model(
    "rexnet_100",
    pretrained=True,
    num_classes=len(classes),
    drop_rate=0.5,
    drop_path_rate=0.3
)
m.to(device)

# Freeze all but classifier initially
for param in m.parameters():
    param.requires_grad = False
for param in m.get_classifier().parameters():
    param.requires_grad = True

# ==============================
# Training Setup
# ==============================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(m.get_classifier().parameters(), lr=5e-5, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)

best_val_loss = float("inf")
patience = 4
trigger_times = 0
num_epochs = 30

for epoch in range(num_epochs):
    m.train()
    running_loss = 0.0
    for ims, labels in tqdm(train_dl, desc=f"Epoch {epoch+1}/{num_epochs}"):
        ims = ims.to(device)
        labels = torch.tensor(labels).to(device)
        optimizer.zero_grad()
        outputs = m(ims)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    m.eval()
    val_loss = 0.0
    with torch.no_grad():
        for ims, labels in val_dl:
            ims = ims.to(device)
            labels = torch.tensor(labels).to(device)
            outputs = m(ims)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

    avg_train_loss = running_loss / len(train_dl)
    avg_val_loss = val_loss / len(val_dl)
    print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    scheduler.step(avg_val_loss)

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(m.state_dict(), os.path.join(save_dir, f"{save_prefix}_best_model.pth"))
        trigger_times = 0
        print("✅ Model saved!")
    else:
        trigger_times += 1
        if trigger_times >= patience:
            print("⏹️ Early stopping triggered")
            break

    if epoch == 7:
        for param in m.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(m.parameters(), lr=1e-5, weight_decay=1e-3)
        print("🔓 All layers unfrozen for fine-tuning.")

# ==============================
# Inference with Grad-CAM
# ==============================
def inference(model, device, test_dl, num_ims, row, cls_names, final_conv, fc_params):
    model.eval()
    fig, axs = plt.subplots(row, num_ims // row, figsize=(20, 10))
    axs = axs.flatten()
    features_blobs = []

    def hook_feature(module, input, output):
        features_blobs.append(output.cpu().data.numpy())

    handle = final_conv.register_forward_hook(hook_feature)
    weight_softmax = fc_params[0].detach().cpu().numpy()

    def returnCAM(feature_conv, weight_softmax, class_idx):
        bz, nc, h, w = feature_conv.shape
        cam = weight_softmax[class_idx].dot(feature_conv.reshape((nc, h * w)))
        cam = cam.reshape(h, w)
        cam = cam - np.min(cam)
        cam_img = cam / np.max(cam)
        return [cam_img]

    im_count = 0
    with torch.no_grad():
        for ims, labels in test_dl:
            ims = ims.to(device)
            outputs = model(ims)
            _, preds = torch.max(outputs, 1)
            for j in range(min(len(ims), num_ims - im_count)):
                im = tensor_2_im(ims[j])
                ax = axs[im_count]
                ax.imshow(im)
                CAMs = returnCAM(features_blobs[-1], weight_softmax, preds[j].item())
                heatmap = cv2.resize(CAMs[0], (224, 224))
                ax.imshow(heatmap, alpha=0.4, cmap='jet')
                ax.set_title(f"Pred: {cls_names[preds[j].item()]}")
                ax.axis("off")
                im_count += 1
                if im_count >= num_ims:
                    break
            if im_count >= num_ims:
                break
    plt.tight_layout()
    plt.show()
    handle.remove()

# ==============================
# Load Best Model & Run Inference
# ==============================
m.load_state_dict(torch.load(os.path.join(save_dir, f"{save_prefix}_best_model.pth"), map_location=device))
m.eval()

final_conv = m.features
fc_params = list(m.get_classifier().parameters())

inference(
    model=m.to(device),
    device=device,
    test_dl=ts_dl,
    num_ims=20,
    row=4,
    cls_names=list(classes.keys()),
    final_conv=final_conv,
    fc_params=fc_params
)
