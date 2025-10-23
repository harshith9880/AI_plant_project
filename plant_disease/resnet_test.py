import os
import torch
import torch.nn as nn
from torchvision import transforms as T
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image

# ==============================
# Paths
# ==============================
MODEL_PATH = r"C:\Users\harsh\Documents\AI_project\plant_data\models\resnet18_v2_best_model.pth"
IMG_PATH = r"C:\Users\harsh\Documents\AI_project\plant_data\test_images\cassava_diseased_1.jpeg"
DATA_DIR = r"C:\Users\harsh\Documents\AI_project\plant_data\data"# needed to get class names

# ==============================
# Image Transform (same as training)
# ==============================
test_tfms = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225])
])

# ==============================
# Load Classes from Training Folder
# ==============================
classes = sorted(os.listdir(DATA_DIR))
idx2class = {i: c for i, c in enumerate(classes)}

# ==============================
# Load Model
# ==============================
device = "cuda" if torch.cuda.is_available() else "cpu"

model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# ==============================
# Predict Function
# ==============================
def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    tensor = test_tfms(img).unsqueeze(0).to(device)  # add batch dimension
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        pred_class = idx2class[pred_idx]
        confidence = probs[0][pred_idx].item()
    return pred_class, confidence

# ==============================
# Run Test
# ==============================
if __name__ == "__main__":
    pred_class, confidence = predict_image(IMG_PATH)
    print(f"✅ Predicted Class: {pred_class} (Confidence: {confidence:.4f})")
