import torch
import torch.nn as nn
import torch.optim as optim
import timm
import time
import json
import os
import random
import numpy as np
from data_loader import get_dataloaders

# Fix random seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True

# ─────────────────────────────────────────
# Configuration parameters
# ─────────────────────────────────────────
CONFIG = {
    'batch_size'  : 64,
    'epochs'      : 20,
    'lr'          : 1e-4,       # ViT usually uses a smaller learning rate
    'weight_decay': 1e-4,
    'num_classes' : 10,
    'data_dir'    : './data',
    'save_dir'    : './models',
    'result_dir'  : './results',
}

# ─────────────────────────────────────────
# Build ViT model
# ─────────────────────────────────────────
def build_vit(num_classes=10):
    model = timm.create_model(
        'vit_small_patch16_224',  # Small version, GPU-memory friendly
        pretrained=False,         # Do not use pretrained weights, keep fairness with ResNet
        num_classes=num_classes
    )
    return model

# ─────────────────────────────────────────
# Train one epoch
# ─────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total

# ─────────────────────────────────────────
# Evaluate one epoch
# ─────────────────────────────────────────
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += images.size(0)

    return total_loss / total, correct / total

# ─────────────────────────────────────────
# Main training process
# ─────────────────────────────────────────
def main():
    # Create save directories
    os.makedirs(CONFIG['save_dir'],   exist_ok=True)
    os.makedirs(CONFIG['result_dir'], exist_ok=True)

    # Device selection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    train_loader, val_loader, _ = get_dataloaders(
        model_type='vit',
        data_dir=CONFIG['data_dir'],
        batch_size=CONFIG['batch_size']
    )

    # Build model
    model = build_vit(CONFIG['num_classes']).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"ViT parameter count: {total_params:,}")

    # Loss function & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(),
                            lr=CONFIG['lr'],
                            weight_decay=CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'])

    # Record training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss'  : [], 'val_acc'  : [],
        'epoch_time': []
    }

    best_val_acc = 0.0
    total_train_time = 0.0

    print("\nStart training ViT...")
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>10} | {'Val Loss':>10} | {'Val Acc':>10} | {'Time(s)':>8}")
    print("-" * 70)

    for epoch in range(1, CONFIG['epochs'] + 1):
        start = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)

        scheduler.step()
        epoch_time = time.time() - start
        total_train_time += epoch_time

        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'] .append(train_acc)
        history['val_loss']  .append(val_loss)
        history['val_acc']   .append(val_acc)
        history['epoch_time'].append(epoch_time)

        print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>10.4f} | {val_loss:>10.4f} | {val_acc:>10.4f} | {epoch_time:>8.1f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{CONFIG['save_dir']}/vit_best.pth")

    print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.4f}")
    print(f"Total training time: {total_train_time:.1f} seconds")

    # Save training history
    history['total_train_time'] = total_train_time
    history['best_val_acc']     = best_val_acc
    history['total_params']     = total_params

    with open(f"{CONFIG['result_dir']}/vit_history.json", 'w') as f:
        json.dump(history, f, indent=2)

    print(f"Training history saved to {CONFIG['result_dir']}/vit_history.json")

if __name__ == '__main__':
    main()