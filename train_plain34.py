# ============================================================================
# TAHAP 1: TRAINING PLAIN-34 NETWORK (Tanpa Residual Connections)
# Eksperimen untuk membuktikan Degradation Problem pada Deep Network
# ============================================================================

import os
import time
import json
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Import Plain-34 model
from plain34 import create_plain34

# ============================================================================
# KONFIGURASI EKSPERIMEN - SAMA UNTUK KEDUA TAHAP (Plain-34 dan ResNet-34)
# ============================================================================

# Seed untuk reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False  # Untuk reproducibility yang ketat

# Hyperparameters - PENTING: Gunakan yang sama untuk kedua tahap
HYPERPARAMETERS = {
    "batch_size": 32,
    "learning_rate": 0.001,
    "num_epochs": 3,
    "weight_decay": 1e-4,
    "momentum": 0.9,
    "img_size": 224,
    "num_classes": 5,
}

# Dataset configuration
DATA_CONFIG = {
    "data_dir": "./",
    "train_dir": "./train",
    "class_names": ["nasi_goreng", "rendang", "soto_ayam", "bakso", "gado_gado"],
    "validation_split": 0.2,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# ============================================================================
# DATASET CLASS
# ============================================================================


class IndonesianFoodDataset(Dataset):
    def __init__(self, dataframe, root_dir, transform=None, is_train=True):
        self.dataframe = dataframe.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform
        self.is_train = is_train

        # Class to index mapping
        self.class_to_idx = {
            class_name: idx for idx, class_name in enumerate(DATA_CONFIG["class_names"])
        }
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        # Get filename and label
        filename = self.dataframe.iloc[idx]["filename"]

        # Handle different file path scenarios
        if self.is_train:
            img_path = os.path.join(self.root_dir, filename)
        else:
            img_path = os.path.join(self.root_dir, filename)

        # Try different extensions if file not found
        if not os.path.exists(img_path):
            base_name = os.path.splitext(img_path)[0]
            for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
                potential_path = base_name + ext
                if os.path.exists(potential_path):
                    img_path = potential_path
                    break

        # Load and convert image
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image if loading fails
            image = Image.new("RGB", (224, 224), color="black")

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Get label if available
        if "label" in self.dataframe.columns and not pd.isna(
            self.dataframe.iloc[idx]["label"]
        ):
            label = self.dataframe.iloc[idx]["label"]
            label_idx = self.class_to_idx[label]
            return image, label_idx
        else:
            return image, filename


# ============================================================================
# DATA TRANSFORMATIONS - STANDAR UNTUK KEDUA EKSPERIMEN
# ============================================================================

train_transform = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.RandomCrop(
            (HYPERPARAMETERS["img_size"], HYPERPARAMETERS["img_size"])
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

val_transform = transforms.Compose(
    [
        transforms.Resize((HYPERPARAMETERS["img_size"], HYPERPARAMETERS["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# ============================================================================
# DATA LOADING
# ============================================================================


def prepare_data():
    """Prepare train and validation data loaders"""
    print("📁 Preparing dataset...")

    # Load training data
    train_csv_path = os.path.join(DATA_CONFIG["data_dir"], "train.csv")
    if not os.path.exists(train_csv_path):
        raise FileNotFoundError(f"Training CSV not found at {train_csv_path}")

    df = pd.read_csv(train_csv_path)
    print(f"   📊 Loaded {len(df)} training samples")

    # Split into train and validation
    train_df, val_df = train_test_split(
        df,
        test_size=DATA_CONFIG["validation_split"],
        random_state=SEED,
        stratify=df["label"],
    )

    print(f"   🔄 Train samples: {len(train_df)}")
    print(f"   🔄 Validation samples: {len(val_df)}")

    # Create datasets
    train_dataset = IndonesianFoodDataset(
        train_df, DATA_CONFIG["train_dir"], train_transform, is_train=True
    )
    val_dataset = IndonesianFoodDataset(
        val_df, DATA_CONFIG["train_dir"], val_transform, is_train=True
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=HYPERPARAMETERS["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=HYPERPARAMETERS["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
    )

    return train_loader, val_loader


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train model for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device, non_blocking=True), labels.to(
            device, non_blocking=True
        )

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # Progress
        if (batch_idx + 1) % 10 == 0:
            print(
                f"    Batch [{batch_idx + 1}/{len(train_loader)}], Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = 100 * correct / total

    return epoch_loss, epoch_acc


def validate_epoch(model, val_loader, criterion, device):
    """Validate model for one epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(
                device, non_blocking=True
            )

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(val_loader.dataset)
    epoch_acc = 100 * correct / total

    return epoch_loss, epoch_acc


def train_model(model, train_loader, val_loader, num_epochs, model_name):
    """Complete training loop"""
    print(f"🚀 Starting training for {model_name}")
    print("=" * 60)

    # Loss function and optimizer - SAMA UNTUK KEDUA EKSPERIMEN
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=HYPERPARAMETERS["learning_rate"],
        momentum=HYPERPARAMETERS["momentum"],
        weight_decay=HYPERPARAMETERS["weight_decay"],
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

    # Training history
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = 0.0
    best_model_state = None
    start_time = time.time()

    for epoch in range(num_epochs):
        epoch_start = time.time()

        print(f"\\nEpoch [{epoch + 1}/{num_epochs}]")
        print("-" * 30)

        # Training phase
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Validation phase
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)

        # Learning rate step
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # Save history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, f"{model_name.lower()}_best.pth")
            print(f"    ✅ New best model saved! Val Acc: {val_acc:.2f}%")

        epoch_time = time.time() - epoch_start

        # Print epoch results
        print(f"    Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"    Val   Loss: {val_loss:.4f}, Val   Acc: {val_acc:.2f}%")
        print(f"    LR: {current_lr:.6f}, Time: {epoch_time:.1f}s")

    total_time = time.time() - start_time

    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)

    print(f"\\n🎉 Training completed in {total_time/60:.1f} minutes")
    print(f"📈 Best validation accuracy: {best_val_acc:.2f}%")

    return model, history, best_val_acc


# ============================================================================
# VISUALIZATION AND ANALYSIS
# ============================================================================


def plot_training_history(history, model_name, save_path):
    """Plot training history"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Plot 1: Loss curves
    ax1.plot(epochs, history["train_loss"], "b-", label="Training Loss", alpha=0.8)
    ax1.plot(epochs, history["val_loss"], "r-", label="Validation Loss", alpha=0.8)
    ax1.set_title(f"{model_name} - Training and Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Accuracy curves
    ax2.plot(epochs, history["train_acc"], "b-", label="Training Accuracy", alpha=0.8)
    ax2.plot(epochs, history["val_acc"], "r-", label="Validation Accuracy", alpha=0.8)
    ax2.set_title(f"{model_name} - Training and Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Learning rate
    ax3.plot(epochs, history["lr"], "g-", alpha=0.8)
    ax3.set_title(f"{model_name} - Learning Rate Schedule")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Learning Rate")
    ax3.set_yscale("log")
    ax3.grid(True, alpha=0.3)

    # Plot 4: Overfitting analysis
    overfitting_gap = [t - v for t, v in zip(history["train_acc"], history["val_acc"])]
    ax4.plot(epochs, overfitting_gap, "purple", alpha=0.8)
    ax4.axhline(y=0, color="black", linestyle="--", alpha=0.5)
    ax4.set_title(f"{model_name} - Overfitting Gap (Train - Val Accuracy)")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Accuracy Gap (%)")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def save_experiment_results(model_name, history, best_val_acc, hyperparameters):
    """Save experiment results to JSON"""
    results = {
        "model_name": model_name,
        "hyperparameters": hyperparameters,
        "best_validation_accuracy": best_val_acc,
        "final_train_accuracy": history["train_acc"][-1],
        "final_validation_accuracy": history["val_acc"][-1],
        "final_train_loss": history["train_loss"][-1],
        "final_validation_loss": history["val_loss"][-1],
        "total_epochs": len(history["train_loss"]),
        "training_history": history,
    }

    filename = f"{model_name.lower()}_results.json"
    with open(filename, "w") as f:
        json.dump(results, f, indent=2)

    print(f"📁 Results saved to {filename}")
    return filename


# ============================================================================
# MAIN EXECUTION - TAHAP 1: PLAIN-34
# ============================================================================


def main():
    print("🔬 EKSPERIMEN TAHAP 1: TRAINING PLAIN-34 NETWORK")
    print("=" * 60)
    print("📋 Tujuan: Menganalisis performa jaringan dalam tanpa residual connections")
    print("📋 Model: Plain-34 (ResNet-34 architecture tanpa skip connections)")
    print("=" * 60)

    # Print configuration
    print("⚙️ KONFIGURASI EKSPERIMEN:")
    for key, value in HYPERPARAMETERS.items():
        print(f"   {key}: {value}")
    print(f"   device: {device}")
    print(f"   seed: {SEED}")

    # Prepare data
    train_loader, val_loader = prepare_data()

    # Create Plain-34 model
    print("\\n🏗️ Creating Plain-34 model...")
    model = create_plain34(num_classes=HYPERPARAMETERS["num_classes"])
    model = model.to(device)

    # Print model summary
    from torchinfo import summary

    print("\\n📋 Model Architecture Summary:")
    try:
        summary(
            model,
            input_size=(1, 3, HYPERPARAMETERS["img_size"], HYPERPARAMETERS["img_size"]),
        )
    except:
        print("   Summary unavailable, but model created successfully")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\\n📊 Total Parameters: {total_params:,}")

    # Train the model
    model, history, best_val_acc = train_model(
        model, train_loader, val_loader, HYPERPARAMETERS["num_epochs"], "Plain-34"
    )

    # Save results
    print("\\n📊 SAVING RESULTS...")

    # Plot and save training history
    plot_training_history(history, "Plain-34", "plain34_training_history.png")

    # Save experiment results
    save_experiment_results("Plain-34", history, best_val_acc, HYPERPARAMETERS)

    # Save final model
    torch.save(model.state_dict(), "plain34_final.pth")

    # Print final summary
    print("\\n🎯 TAHAP 1 COMPLETED - PLAIN-34 BASELINE RESULTS:")
    print("=" * 50)
    print(f"📈 Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"📈 Final Train Accuracy: {history['train_acc'][-1]:.2f}%")
    print(f"📈 Final Validation Accuracy: {history['val_acc'][-1]:.2f}%")
    print(f"📉 Final Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"📉 Final Validation Loss: {history['val_loss'][-1]:.4f}")

    overfitting_gap = history["train_acc"][-1] - history["val_acc"][-1]
    print(f"⚠️ Overfitting Gap: {overfitting_gap:.2f}%")

    if overfitting_gap > 10:
        print("🚨 CAUTION: Significant overfitting detected!")
    elif overfitting_gap > 5:
        print("⚠️ WARNING: Moderate overfitting detected")
    else:
        print("✅ Good generalization (low overfitting)")

    print("\\n📝 Files created:")
    print("   - plain34_best.pth (best model weights)")
    print("   - plain34_final.pth (final model weights)")
    print("   - plain34_results.json (detailed results)")
    print("   - plain34_training_history.png (training plots)")

    print("\\n🎯 NEXT STEP: Run tahap 2 to train ResNet-34 with residual connections")
    print("   and compare the results to analyze the degradation problem!")


if __name__ == "__main__":
    main()
