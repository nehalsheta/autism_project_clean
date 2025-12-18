import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import os
import numpy as np
from PIL import Image

from config import config

class AutismDataset(Dataset):
    """Custom Dataset for Autism classification"""
    def __init__(self, data_dir, transform=None, phase='train', augmentation_strength='strong'):
        self.data_dir = data_dir
        self.phase = phase
        self.augmentation_strength = augmentation_strength
        
        # Get transformations
        if transform is None:
            self.transform = self.get_transforms()
        else:
            self.transform = transform
        
        # Collect image paths and labels
        self.image_paths = []
        self.labels = []
        
        for label_idx, class_name in enumerate(config.CLASSES):
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_dir, img_name)
                        self.image_paths.append(img_path)
                        self.labels.append(label_idx)
        
        print(f"📁 Loaded {len(self.image_paths)} images from {data_dir}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            # Try OpenCV first (faster)
            image = cv2.imread(img_path)
            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                # Fallback to PIL
                image = np.array(Image.open(img_path).convert('RGB'))
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return blank image as fallback
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Apply transformations
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        return {
            'image': image,
            'label': torch.tensor(label, dtype=torch.long),
            'path': img_path
        }
    
    def get_transforms(self):
        """Get augmentation pipeline based on phase and strength"""
        if self.phase == 'train':
            if self.augmentation_strength == 'strong':
                transform = A.Compose([
                    A.Resize(*config.IMAGE_SIZE),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.2),
                    A.Rotate(limit=30, p=0.5),
                    A.OneOf([
                        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3),
                        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20),
                    ], p=0.7),
                    A.CoarseDropout(max_holes=5, max_height=32, max_width=32, p=0.3),
                    A.GaussNoise(var_limit=(10.0, 30.0), p=0.2),
                    A.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    ),
                    ToTensorV2(),
                ])
            else:  # weak augmentation
                transform = A.Compose([
                    A.Resize(*config.IMAGE_SIZE),
                    A.HorizontalFlip(p=0.5),
                    A.Rotate(limit=10, p=0.3),
                    A.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    ),
                    ToTensorV2(),
                ])
        else:  # validation or test
            transform = A.Compose([
                A.Resize(*config.IMAGE_SIZE),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2(),
            ])
        
        return transform

def get_dataloaders(batch_size=None, augmentation_strength='strong'):
    """Create data loaders for all splits"""
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    # Create datasets
    train_dataset = AutismDataset(
        config.TRAIN_DIR,
        phase='train',
        augmentation_strength=augmentation_strength
    )
    
    valid_dataset = AutismDataset(
        config.VALID_DIR,
        phase='valid'
    )
    
    test_dataset = AutismDataset(
        config.TEST_DIR,
        phase='test'
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    print(f"\n✅ DataLoaders created:")
    print(f"   Training: {len(train_dataset)} images")
    print(f"   Validation: {len(valid_dataset)} images")
    print(f"   Test: {len(test_dataset)} images")
    
    return train_loader, valid_loader, test_loader

def visualize_batch(loader, num_images=8, save_path=None):
    """Visualize a batch of images"""
    import matplotlib.pyplot as plt
    
    batch = next(iter(loader))
    images = batch['image'][:num_images]
    labels = batch['label'][:num_images]
    
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    axes = axes.ravel()
    
    for i in range(min(num_images, len(images))):
        # Convert tensor to numpy
        img = images[i].numpy().transpose(1, 2, 0)
        
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        axes[i].imshow(img)
        axes[i].set_title(f"Label: {config.CLASSES[labels[i]]}")
        axes[i].axis('off')
    
    plt.suptitle('Sample Training Images', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Batch visualization saved to {save_path}")
    
    plt.show()