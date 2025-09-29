# ============================================================================
# TAHAP 2: TRAINING RESNET-34 NETWORK (Dengan Residual Connections)
# Eksperimen untuk membuktikan efektivitas Residual Connections mengatasi Degradation Problem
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

# Import ResNet-34 model
from resnet34 import create_resnet34

# Import training utilities from Plain-34 script to ensure consistency
from train_plain34 import (
    HYPERPARAMETERS,
    DATA_CONFIG,
    device,
    SEED,
    IndonesianFoodDataset,
    train_transform,
    val_transform,
    prepare_data,
    train_epoch,
    validate_epoch,
    plot_training_history,
    save_experiment_results,
)

# ============================================================================
# TRAINING FUNCTION - IDENTICAL TO PLAIN-34 FOR FAIR COMPARISON
# ============================================================================


def train_model(model, train_loader, val_loader, num_epochs, model_name):
    """Complete training loop - IDENTICAL hyperparameters and setup as Plain-34"""
    print(f"🚀 Starting training for {model_name}")
    print("=" * 60)

    # Loss function and optimizer - IDENTICAL TO PLAIN-34 TRAINING
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=HYPERPARAMETERS["learning_rate"],  # Same LR: 0.001
        momentum=HYPERPARAMETERS["momentum"],  # Same momentum: 0.9
        weight_decay=HYPERPARAMETERS["weight_decay"],  # Same weight decay: 1e-4
    )

    # Learning rate scheduler - IDENTICAL TO PLAIN-34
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
# COMPARISON FUNCTIONS
# ============================================================================


def load_plain34_results():
    """Load Plain-34 results for comparison"""
    try:
        with open("plain-34_results.json", "r") as f:
            plain_results = json.load(f)
        return plain_results
    except FileNotFoundError:
        print("⚠️ Plain-34 results not found. Please run Plain-34 training first.")
        return None


def compare_models(resnet_history, resnet_best_acc, plain_results=None):
    """Compare ResNet-34 vs Plain-34 results"""
    print("\\n" + "=" * 80)
    print("🔬 DETAILED COMPARISON: RESNET-34 vs PLAIN-34")
    print("=" * 80)

    # ResNet-34 results
    resnet_final_train_acc = resnet_history["train_acc"][-1]
    resnet_final_val_acc = resnet_history["val_acc"][-1]
    resnet_final_train_loss = resnet_history["train_loss"][-1]
    resnet_final_val_loss = resnet_history["val_loss"][-1]

    print("📊 FINAL RESULTS COMPARISON:")
    print("-" * 50)

    if plain_results:
        plain_best_acc = plain_results["best_validation_accuracy"]
        plain_final_train_acc = plain_results["final_train_accuracy"]
        plain_final_val_acc = plain_results["final_validation_accuracy"]
        plain_final_train_loss = plain_results["final_train_loss"]
        plain_final_val_loss = plain_results["final_validation_loss"]

        print(f"{'Metric':<25} {'Plain-34':<15} {'ResNet-34':<15} {'Improvement':<15}")
        print("-" * 70)
        print(
            f"{'Best Val Accuracy':<25} {plain_best_acc:<15.2f} {resnet_best_acc:<15.2f} {resnet_best_acc - plain_best_acc:<15.2f}"
        )
        print(
            f"{'Final Train Accuracy':<25} {plain_final_train_acc:<15.2f} {resnet_final_train_acc:<15.2f} {resnet_final_train_acc - plain_final_train_acc:<15.2f}"
        )
        print(
            f"{'Final Val Accuracy':<25} {plain_final_val_acc:<15.2f} {resnet_final_val_acc:<15.2f} {resnet_final_val_acc - plain_final_val_acc:<15.2f}"
        )
        print(
            f"{'Final Train Loss':<25} {plain_final_train_loss:<15.4f} {resnet_final_train_loss:<15.4f} {resnet_final_train_loss - plain_final_train_loss:<15.4f}"
        )
        print(
            f"{'Final Val Loss':<25} {plain_final_val_loss:<15.4f} {resnet_final_val_loss:<15.4f} {resnet_final_val_loss - plain_final_val_loss:<15.4f}"
        )

        # Calculate improvements
        acc_improvement = resnet_best_acc - plain_best_acc
        train_acc_improvement = resnet_final_train_acc - plain_final_train_acc
        val_acc_improvement = resnet_final_val_acc - plain_final_val_acc

        print("\\n🎯 ANALYSIS:")
        print("-" * 30)

        if acc_improvement > 0:
            print(
                f"✅ ResNet-34 achieved {acc_improvement:.2f}% better best validation accuracy"
            )
        else:
            print(
                f"❓ ResNet-34 performed {abs(acc_improvement):.2f}% worse in best validation accuracy"
            )

        if val_acc_improvement > 0:
            print(
                f"✅ ResNet-34 achieved {val_acc_improvement:.2f}% better final validation accuracy"
            )
        else:
            print(
                f"❓ ResNet-34 performed {abs(val_acc_improvement):.2f}% worse in final validation accuracy"
            )

        # Overfitting analysis
        plain_overfitting = plain_final_train_acc - plain_final_val_acc
        resnet_overfitting = resnet_final_train_acc - resnet_final_val_acc

        print(f"\\n📈 OVERFITTING ANALYSIS:")
        print(f"   Plain-34 overfitting gap:  {plain_overfitting:.2f}%")
        print(f"   ResNet-34 overfitting gap: {resnet_overfitting:.2f}%")

        if resnet_overfitting < plain_overfitting:
            print(
                f"   ✅ ResNet-34 shows {plain_overfitting - resnet_overfitting:.2f}% less overfitting"
            )
        else:
            print(
                f"   ⚠️ ResNet-34 shows {resnet_overfitting - plain_overfitting:.2f}% more overfitting"
            )

        # Degradation problem analysis
        if acc_improvement > 2:
            print(
                "\\n🎉 CONCLUSION: Residual connections successfully solved degradation problem!"
            )
        elif acc_improvement > 0:
            print("\\n✅ CONCLUSION: Residual connections provided modest improvement")
        else:
            print(
                "\\n❓ CONCLUSION: Residual connections did not improve performance significantly"
            )

    else:
        print("ResNet-34 Results:")
        print(f"   Best Validation Accuracy: {resnet_best_acc:.2f}%")
        print(f"   Final Train Accuracy: {resnet_final_train_acc:.2f}%")
        print(f"   Final Validation Accuracy: {resnet_final_val_acc:.2f}%")
        print("\\n⚠️ Cannot compare with Plain-34 - results not available")


def plot_side_by_side_comparison(resnet_history, plain_results=None):
    """Plot side-by-side comparison of training curves"""
    if not plain_results:
        print("⚠️ Cannot create comparison plots - Plain-34 results not available")
        return

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    epochs_resnet = range(1, len(resnet_history["train_loss"]) + 1)
    epochs_plain = range(1, len(plain_results["training_history"]["train_loss"]) + 1)

    # Plot 1: Training Loss Comparison
    ax1.plot(
        epochs_plain,
        plain_results["training_history"]["train_loss"],
        "b-",
        label="Plain-34 Train Loss",
        alpha=0.7,
        linewidth=2,
    )
    ax1.plot(
        epochs_resnet,
        resnet_history["train_loss"],
        "r-",
        label="ResNet-34 Train Loss",
        alpha=0.7,
        linewidth=2,
    )
    ax1.set_title("Training Loss Comparison", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Validation Loss Comparison
    ax2.plot(
        epochs_plain,
        plain_results["training_history"]["val_loss"],
        "b-",
        label="Plain-34 Val Loss",
        alpha=0.7,
        linewidth=2,
    )
    ax2.plot(
        epochs_resnet,
        resnet_history["val_loss"],
        "r-",
        label="ResNet-34 Val Loss",
        alpha=0.7,
        linewidth=2,
    )
    ax2.set_title("Validation Loss Comparison", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Training Accuracy Comparison
    ax3.plot(
        epochs_plain,
        plain_results["training_history"]["train_acc"],
        "b-",
        label="Plain-34 Train Acc",
        alpha=0.7,
        linewidth=2,
    )
    ax3.plot(
        epochs_resnet,
        resnet_history["train_acc"],
        "r-",
        label="ResNet-34 Train Acc",
        alpha=0.7,
        linewidth=2,
    )
    ax3.set_title("Training Accuracy Comparison", fontsize=14, fontweight="bold")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Accuracy (%)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Validation Accuracy Comparison
    ax4.plot(
        epochs_plain,
        plain_results["training_history"]["val_acc"],
        "b-",
        label="Plain-34 Val Acc",
        alpha=0.7,
        linewidth=2,
    )
    ax4.plot(
        epochs_resnet,
        resnet_history["val_acc"],
        "r-",
        label="ResNet-34 Val Acc",
        alpha=0.7,
        linewidth=2,
    )
    ax4.set_title("Validation Accuracy Comparison", fontsize=14, fontweight="bold")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Accuracy (%)")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("plain34_vs_resnet34_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()


# ============================================================================
# MAIN EXECUTION - TAHAP 2: RESNET-34
# ============================================================================


def main():
    print("🔬 EKSPERIMEN TAHAP 2: TRAINING RESNET-34 NETWORK")
    print("=" * 60)
    print(
        "📋 Tujuan: Menganalisis efektivitas residual connections mengatasi degradation problem"
    )
    print("📋 Model: ResNet-34 (ResNet-34 architecture DENGAN skip connections)")
    print("📋 Perbandingan: Dibandingkan dengan hasil Plain-34 dari Tahap 1")
    print("=" * 60)

    # Print configuration (MUST be identical to Plain-34)
    print("⚙️ KONFIGURASI EKSPERIMEN (IDENTICAL to Plain-34):")
    for key, value in HYPERPARAMETERS.items():
        print(f"   {key}: {value}")
    print(f"   device: {device}")
    print(f"   seed: {SEED}")

    # Prepare data (using SAME split as Plain-34)
    train_loader, val_loader = prepare_data()

    # Create ResNet-34 model
    print("\\n🏗️ Creating ResNet-34 model...")
    model = create_resnet34(num_classes=HYPERPARAMETERS["num_classes"])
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
        model, train_loader, val_loader, HYPERPARAMETERS["num_epochs"], "ResNet-34"
    )

    # Save results
    print("\\n📊 SAVING RESULTS...")

    # Plot and save training history
    plot_training_history(history, "ResNet-34", "resnet34_training_history.png")

    # Save experiment results
    save_experiment_results("ResNet-34", history, best_val_acc, HYPERPARAMETERS)

    # Save final model
    torch.save(model.state_dict(), "resnet34_final.pth")

    # Load Plain-34 results for comparison
    plain_results = load_plain34_results()

    # Compare results
    compare_models(history, best_val_acc, plain_results)

    # Create side-by-side comparison plots
    if plain_results:
        print("\\n📊 Creating comparison plots...")
        plot_side_by_side_comparison(history, plain_results)

    # Print final summary
    print("\\n🎯 TAHAP 2 COMPLETED - RESNET-34 RESULTS:")
    print("=" * 50)
    print(f"📈 Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"📈 Final Train Accuracy: {history['train_acc'][-1]:.2f}%")
    print(f"📈 Final Validation Accuracy: {history['val_acc'][-1]:.2f}%")
    print(f"📉 Final Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"📉 Final Validation Loss: {history['val_loss'][-1]:.4f}")

    overfitting_gap = history["train_acc"][-1] - history["val_acc"][-1]
    print(f"⚠️ Overfitting Gap: {overfitting_gap:.2f}%")

    print("\\n📝 Files created:")
    print("   - resnet34_best.pth (best model weights)")
    print("   - resnet34_final.pth (final model weights)")
    print("   - resnet-34_results.json (detailed results)")
    print("   - resnet34_training_history.png (training plots)")
    if plain_results:
        print("   - plain34_vs_resnet34_comparison.png (side-by-side comparison)")

    # Final analysis and conclusions
    if plain_results:
        plain_best = plain_results["best_validation_accuracy"]
        improvement = best_val_acc - plain_best

        print("\\n🔬 FINAL EXPERIMENTAL CONCLUSIONS:")
        print("=" * 50)

        if improvement > 5:
            print(
                "🎉 STRONG EVIDENCE: Residual connections significantly improve deep network training!"
            )
            print(f"   ResNet-34 outperformed Plain-34 by {improvement:.2f}%")
        elif improvement > 2:
            print(
                "✅ MODERATE EVIDENCE: Residual connections provide meaningful improvements"
            )
            print(f"   ResNet-34 outperformed Plain-34 by {improvement:.2f}%")
        elif improvement > 0:
            print("📈 WEAK EVIDENCE: Residual connections provide slight improvements")
            print(f"   ResNet-34 outperformed Plain-34 by {improvement:.2f}%")
        else:
            print("❓ INCONCLUSIVE: No clear evidence of residual connection benefits")
            print(f"   Performance difference: {improvement:.2f}%")
            print("   This could be due to:")
            print("   - Dataset is not deep enough to show degradation problem")
            print("   - Network depth (34 layers) is not extreme enough")
            print("   - Other factors masking the residual connection benefits")

        print("\\n📚 Research Paper Reference:")
        print("   'Deep Residual Learning for Image Recognition' - He et al. (2016)")
        print(
            "   Original paper demonstrated degradation problem and residual solution"
        )


if __name__ == "__main__":
    main()
