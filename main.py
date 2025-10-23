# simple_emotion_cnn.py
"""
Minimal beginner-friendly CNN (from scratch) using PyTorch + torchvision + OpenCV.
Directory layout expected: ./data/<class_name>/*.jpg
This script REQUIRES a CUDA-capable PyTorch build. It will exit if CUDA is unavailable.
"""
import os
import time
from pathlib import Path

import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from PIL import Image

# ---------------------------
# Config (edit these values)
# ---------------------------
DATA_DIR = "./data"
IMG_SIZE = 64           # small for quick training; increase if you have more compute
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.2
MODEL_PATH = "simple_emotion_cnn.pth"

# ---------------------------
# Device (force CUDA)
# ---------------------------
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. Install CUDA-enabled PyTorch and run on a GPU.")
device = torch.device("cuda")
print(f"[info] using device: {device}")

# ---------------------------
# Simple CNN model (from scratch)
# ---------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # conv blocks
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 64 -> 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 32 -> 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 16 -> 8
        )
        # classifier
        # compute flattened size: 64 channels * (IMG_SIZE // 8)^2
        feat_size = (IMG_SIZE // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * feat_size * feat_size, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ---------------------------
# Data transforms + dataset
# ---------------------------
# Basic augmentations for training and simple normalization.
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

if not os.path.isdir(DATA_DIR):
    raise SystemExit(f"Data directory not found: {DATA_DIR}")

full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transform)
if len(full_dataset) == 0:
    raise SystemExit(f"No images found under {DATA_DIR} (expect data/class_name/*.jpg)")

class_names = full_dataset.classes
num_classes = len(class_names)
print(f"[info] classes: {class_names}  images: {len(full_dataset)}")

# split into train/val
val_count = int(len(full_dataset) * VAL_SPLIT)
train_count = len(full_dataset) - val_count
train_ds, val_ds = random_split(full_dataset, [train_count, val_count])

# fix transforms for val subset (random_split uses same dataset object)
val_ds.dataset.transform = val_transform

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# ---------------------------
# Build model, loss, optimizer
# ---------------------------
model = SimpleCNN(num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ---------------------------
# Training loop (simple, easy to read)
# ---------------------------
def train():
    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        total = 0
        t0 = time.time()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            total += images.size(0)

        train_loss = running_loss / total
        train_acc = running_correct / total

        # validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += images.size(0)

        val_loss = val_loss / val_total if val_total else 0.0
        val_acc = val_correct / val_total if val_total else 0.0

        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{EPOCHS}  train_loss={train_loss:.4f} train_acc={train_acc:.3f}  val_loss={val_loss:.4f} val_acc={val_acc:.3f}  time={elapsed:.1f}s")

        # save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "class_names": class_names,
                "img_size": IMG_SIZE
            }, MODEL_PATH)
            print(f"[info] saved best model (val_acc={best_val_acc:.3f}) to {MODEL_PATH}")

    print(f"[info] training finished. best_val_acc={best_val_acc:.3f}")

# ---------------------------
# Simple webcam inference (GPU inference)
# ---------------------------
def infer_from_webcam(checkpoint_path=MODEL_PATH, cam_index=0):
    if not Path(checkpoint_path).exists():
        raise SystemExit(f"Model checkpoint not found: {checkpoint_path}")

    ck = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ck["model_state"])
    model.to(device)
    model.eval()
    class_names_local = ck.get("class_names", class_names)

    # reuse val_transform but will apply manually on frames
    print("[info] starting webcam. Press 'q' to quit.")
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print("[error] cannot open webcam")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # --------- VERY SIMPLE preprocessing ----------
        # Convert BGR -> RGB -> PIL -> tensor -> gpu
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((IMG_SIZE, IMG_SIZE))
        tensor = transforms.functional.to_tensor(pil)
        tensor = transforms.functional.normalize(tensor, [0.485,0.456,0.406], [0.229,0.224,0.225])
        tensor = tensor.unsqueeze(0).to(device)  # shape [1,3,H,W] on GPU

        with torch.no_grad():
            out = model(tensor)
            probs = torch.nn.functional.softmax(out, dim=1)
            top_prob, top_idx = torch.max(probs, dim=1)
            label = class_names_local[top_idx.item()]
            conf = top_prob.item()

        # overlay label on frame (this uses CPU copy for display)
        cv2.putText(frame, f"{label} {conf:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
        cv2.imshow("Emotion Detector (q to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------------------
# Main execution
# ---------------------------
if __name__ == "__main__":
    # Step 1: Train
    train()

    # Step 2: Run webcam inference (GPU used for model)
    # You can comment out this line if you only want to train.
    infer_from_webcam()
