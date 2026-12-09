import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

# ─────────────────────────────────────────
# CIFAR-10 class names
# ─────────────────────────────────────────
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

# ─────────────────────────────────────────
# Data preprocessing for ResNet (32x32 → 224x224)
# ─────────────────────────────────────────
resnet_transform_train = transforms.Compose([
    transforms.Resize((224, 224)),          # Standard input size for ResNet
    transforms.RandomHorizontalFlip(),      # Data augmentation: random horizontal flip
    transforms.RandomCrop(224, padding=4),  # Data augmentation: random crop
    transforms.ToTensor(),
    transforms.Normalize(                   # Mean and standard deviation of CIFAR-10
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616]
    )
])

resnet_transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616]
    )
])

# ─────────────────────────────────────────
# Data preprocessing for ViT (also 224x224)
# ─────────────────────────────────────────
vit_transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

vit_transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# ─────────────────────────────────────────
# Function for loading datasets
# Parameters:
#   model_type: 'resnet' or 'vit'
#   data_dir:   dataset storage path
#   batch_size: batch size
#   val_ratio:  validation set ratio (default 10%)
# ─────────────────────────────────────────
def get_dataloaders(model_type='resnet', data_dir='./data',
                    batch_size=64, val_ratio=0.1):

    # Select corresponding preprocessing according to model type
    if model_type == 'resnet':
        train_transform = resnet_transform_train
        test_transform  = resnet_transform_test
    elif model_type == 'vit':
        train_transform = vit_transform_train
        test_transform  = vit_transform_test
    else:
        raise ValueError("model_type must be 'resnet' or 'vit'")

    # Download and load CIFAR-10
    full_train = datasets.CIFAR10(root=data_dir, train=True,
                                  download=True, transform=train_transform)
    test_set   = datasets.CIFAR10(root=data_dir, train=False,
                                  download=True, transform=test_transform)

    # Split validation set from training set
    val_size   = int(len(full_train) * val_ratio)  # 5000 images
    train_size = len(full_train) - val_size         # 45000 images
    train_set, val_set = random_split(
        full_train, [train_size, val_size],
        generator=torch.Generator().manual_seed(42) # Fixed random seed for reproducibility
    )

    # Create DataLoader
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)

    print(f"[{model_type.upper()}] Dataset loaded successfully")
    print(f"  Training set: {train_size} images")
    print(f"  Validation set: {val_size} images")
    print(f"  Test set: {len(test_set)} images")

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────
# For testing: run this file directly to check whether it works
# ─────────────────────────────────────────
if __name__ == '__main__':
    train_loader, val_loader, test_loader = get_dataloaders(
        model_type='resnet', data_dir='./data', batch_size=64
    )
    images, labels = next(iter(train_loader))
    print(f"Image shape of one batch: {images.shape}")
    print(f"Label shape of one batch: {labels.shape}")