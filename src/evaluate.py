import torch
import torch.nn as nn
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score)
from torchvision import models
import timm
from data_loader import get_dataloaders, CLASSES

# ─────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────
CONFIG = {
    'batch_size' : 64,
    'num_classes': 10,
    'data_dir'   : './data',
    'save_dir'   : './models',
    'result_dir' : './results',
}

# ─────────────────────────────────────────
# Load models
# ─────────────────────────────────────────
def load_resnet18(path, num_classes=10, device='cpu'):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

def load_vit(path, num_classes=10, device='cpu'):
    model = timm.create_model('vit_small_patch16_224',
                              pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

# ─────────────────────────────────────────
# Get predictions on the test set
# ─────────────────────────────────────────
def get_predictions(model, loader, device):
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_preds), np.array(all_labels)

# ─────────────────────────────────────────
# Plot training curve comparison
# ─────────────────────────────────────────
def plot_training_curves(resnet_history, vit_history, save_dir):
    epochs = range(1, len(resnet_history['val_acc']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Validation accuracy comparison
    axes[0].plot(epochs, resnet_history['val_acc'], 'b-o', label='ResNet-18', markersize=3)
    axes[0].plot(epochs, vit_history['val_acc'],    'r-o', label='ViT',       markersize=3)
    axes[0].set_title('Validation Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # Validation loss comparison
    axes[1].plot(epochs, resnet_history['val_loss'], 'b-o', label='ResNet-18', markersize=3)
    axes[1].plot(epochs, vit_history['val_loss'],    'r-o', label='ViT',       markersize=3)
    axes[1].set_title('Validation Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/training_curves.png", dpi=150)
    plt.close()
    print("Training curves saved: training_curves.png")

# ─────────────────────────────────────────
# Plot confusion matrix
# ─────────────────────────────────────────
def plot_confusion_matrix(preds, labels, title, save_path):
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # Normalize

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha='right')
    ax.set_yticklabels(CLASSES)
    ax.set_title(title)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')

    # Display values inside the cells
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f'{cm_norm[i,j]:.2f}',
                    ha='center', va='center',
                    color='white' if cm_norm[i,j] > 0.5 else 'black',
                    fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved: {save_path}")

# ─────────────────────────────────────────
# Plot performance comparison bar chart
# ─────────────────────────────────────────
def plot_comparison_bar(resnet_metrics, vit_metrics, save_dir):
    metrics = ['Accuracy', 'F1 Score']
    resnet_vals = [resnet_metrics['accuracy'], resnet_metrics['f1']]
    vit_vals    = [vit_metrics['accuracy'],    vit_metrics['f1']]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, resnet_vals, width, label='ResNet-18', color='steelblue')
    bars2 = ax.bar(x + width/2, vit_vals,    width, label='ViT',       color='tomato')

    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score')
    ax.set_title('ResNet-18 vs ViT - Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # Display values on top of bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/comparison_bar.png", dpi=150)
    plt.close()
    print("Performance comparison chart saved: comparison_bar.png")

# ─────────────────────────────────────────
# Main process
# ─────────────────────────────────────────
def main():
    os.makedirs(CONFIG['result_dir'], exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # ── Load training history ──
    with open(f"{CONFIG['result_dir']}/resnet_history.json") as f:
        resnet_history = json.load(f)
    with open(f"{CONFIG['result_dir']}/vit_history.json") as f:
        vit_history = json.load(f)

    # ── Load models ──
    print("Loading models...")
    resnet_model = load_resnet18(f"{CONFIG['save_dir']}/resnet18_best.pth",
                                 CONFIG['num_classes'], device)
    vit_model    = load_vit(f"{CONFIG['save_dir']}/vit_best.pth",
                            CONFIG['num_classes'], device)

    # ── Load test sets ──
    print("Loading test sets...")
    _, _, resnet_test = get_dataloaders('resnet', CONFIG['data_dir'], CONFIG['batch_size'])
    _, _, vit_test    = get_dataloaders('vit',    CONFIG['data_dir'], CONFIG['batch_size'])

    # ── Get predictions ──
    print("Evaluating ResNet-18...")
    resnet_preds, resnet_labels = get_predictions(resnet_model, resnet_test, device)
    print("Evaluating ViT...")
    vit_preds, vit_labels = get_predictions(vit_model, vit_test, device)

    # ── Compute metrics ──
    resnet_metrics = {
        'accuracy': accuracy_score(resnet_labels, resnet_preds),
        'f1'      : f1_score(resnet_labels, resnet_preds, average='macro'),
        'params'  : resnet_history['total_params'],
        'train_time': resnet_history['total_train_time'],
    }
    vit_metrics = {
        'accuracy': accuracy_score(vit_labels, vit_preds),
        'f1'      : f1_score(vit_labels, vit_preds, average='macro'),
        'params'  : vit_history['total_params'],
        'train_time': vit_history['total_train_time'],
    }

    # ── Print comparison table ──
    print("\n" + "="*55)
    print(f"{'Metric':<25} {'ResNet-18':>12} {'ViT':>12}")
    print("="*55)
    print(f"{'Test Accuracy':<25} {resnet_metrics['accuracy']:>12.4f} {vit_metrics['accuracy']:>12.4f}")
    print(f"{'Macro F1 Score':<25} {resnet_metrics['f1']:>12.4f} {vit_metrics['f1']:>12.4f}")
    print(f"{'Parameters':<25} {resnet_metrics['params']:>12,} {vit_metrics['params']:>12,}")
    print(f"{'Training Time (s)':<25} {resnet_metrics['train_time']:>12.1f} {vit_metrics['train_time']:>12.1f}")
    print("="*55)

    # ── Save metrics ──
    summary = {'resnet': resnet_metrics, 'vit': vit_metrics}
    with open(f"{CONFIG['result_dir']}/summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    # ── Generate charts ──
    print("\nGenerating charts...")
    plot_training_curves(resnet_history, vit_history, CONFIG['result_dir'])
    plot_confusion_matrix(resnet_preds, resnet_labels, 'ResNet-18 Confusion Matrix',
                          f"{CONFIG['result_dir']}/resnet_confusion.png")
    plot_confusion_matrix(vit_preds, vit_labels, 'ViT Confusion Matrix',
                          f"{CONFIG['result_dir']}/vit_confusion.png")
    plot_comparison_bar(resnet_metrics, vit_metrics, CONFIG['result_dir'])

    # ── Print detailed classification reports ──
    print("\nResNet-18 Classification Report:")
    print(classification_report(resnet_labels, resnet_preds, target_names=CLASSES))
    print("\nViT Classification Report:")
    print(classification_report(vit_labels, vit_preds, target_names=CLASSES))

    print("\nAll results have been saved to the ./results/ folder")

if __name__ == '__main__':
    main()