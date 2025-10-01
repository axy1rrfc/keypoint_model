#!/usr/bin/env python3
"""
Fixed training script - uses your original model but with 640x640 input
All parameters are configurable at the top of the file
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import json
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Add mmpose to path
sys.path.append('/Users/alexyu/Desktop/keypoint_model/mmpose')

# =============================================================================
# 🎛️  TRAINING CONFIGURATION - EDIT THESE PARAMETERS
# =============================================================================

# Dataset Configuration
DATA_ROOT = "/Users/alexyu/Desktop/keypoint_model/keypoint_dataset/keypoint_data/"
TRAIN_ANN_FILE = "annotations/train/train.json"
TRAIN_IMG_PREFIX = "images/train"
VAL_ANN_FILE = "annotations/val/val.json"
VAL_IMG_PREFIX = "images/val"

# Model Configuration
NUM_KEYPOINTS = 32
MODEL_DROPOUT = 0.5

# Training Configuration
BATCH_SIZE = 1  # Keep at 1 for 640x640 images on MPS
LEARNING_RATE = 0.0005  # Reduced for more stable training
NUM_EPOCHS = 100
PATIENCE = 15  # Increased patience for better convergence
DEVICE = 'mps'  # 'mps' for Apple Silicon, 'cuda' for NVIDIA, 'cpu' for CPU

# Data Augmentation
USE_AUGMENTATION = True
ROTATION_ANGLE = 10  # degrees
BRIGHTNESS_FACTOR = 0.2
CONTRAST_FACTOR = 0.2

# Output Configuration
MODEL_SAVE_PATH = 'best_soccer_field_model_640x640_improved.pth'
LOG_INTERVAL = 100  # Print loss every N batches

# =============================================================================

class SoccerFieldDataset(Dataset):
    """Custom dataset for soccer field keypoints"""
    
    def __init__(self, data_root, ann_file, img_prefix, transform=None):
        self.data_root = data_root
        self.img_prefix = img_prefix
        self.transform = transform
        
        # Load annotations
        with open(os.path.join(data_root, ann_file), 'r') as f:
            self.data = json.load(f)
        
        self.images = self.data['images']
        self.annotations = self.data['annotations']
        
        # Create image_id to annotation mapping
        self.img_to_ann = {}
        for ann in self.annotations:
            img_id = ann['image_id']
            if img_id not in self.img_to_ann:
                self.img_to_ann[img_id] = []
            self.img_to_ann[img_id].append(ann)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_id = img_info['id']
        
        # Load image
        img_path = os.path.join(self.data_root, self.img_prefix, img_info['file_name'])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get annotations for this image
        anns = self.img_to_ann.get(img_id, [])
        if not anns:
            # Return dummy data if no annotations
            return {
                'image': torch.tensor(image).permute(2, 0, 1).float() / 255.0,
                'keypoints': torch.zeros(32, 3),
                'bbox': torch.tensor([0, 0, image.shape[1], image.shape[0]])
            }
        
        # Use first annotation
        ann = anns[0]
        keypoints = np.array(ann['keypoints']).reshape(-1, 3)
        bbox = ann['bbox']  # [x, y, width, height]
        
        # IMPORTANT: Keep all keypoints in their original positions!
        # Do NOT filter or reorder - visibility is handled in the loss function
        # COCO format: [x, y, visibility] where visibility: 0=invisible, 1=visible, 2=occluded
        
        # Ensure exactly 32 keypoints (pad or truncate if needed)
        if len(keypoints) < 32:
            # Pad with invisible keypoints at (0, 0, 0)
            padding = np.zeros((32 - len(keypoints), 3))
            keypoints_final = np.vstack([keypoints, padding])
        elif len(keypoints) > 32:
            # Take first 32 keypoints
            keypoints_final = keypoints[:32]
        else:
            keypoints_final = keypoints
        
        # Convert to tensor
        keypoints_tensor = torch.tensor(keypoints_final, dtype=torch.float32)
        bbox_tensor = torch.tensor(bbox, dtype=torch.float32)
        image_tensor = torch.tensor(image).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image_tensor,
            'keypoints': keypoints_tensor,
            'bbox': bbox_tensor
        }

def create_simple_model():
    """Create a simple CNN model for keypoint detection"""
    
    class SimpleKeypointModel(nn.Module):
        def __init__(self, num_keypoints=NUM_KEYPOINTS, dropout=MODEL_DROPOUT):
            super().__init__()
            self.num_keypoints = num_keypoints
            
            # Simple CNN backbone
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(256, 512, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((8, 8))
            )
            
            # Keypoint regression head - improved architecture (no BatchNorm due to batch size 1)
            self.keypoint_head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(512 * 8 * 8, 2048),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(2048, 1024),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(1024, num_keypoints * 2)  # x, y coordinates
            )
        
        def forward(self, x):
            features = self.backbone(x)
            keypoints = self.keypoint_head(features)
            return keypoints.view(-1, self.num_keypoints, 2)
    
    return SimpleKeypointModel()

def train_model():
    """Train the model with 640x640 input"""
    print("🚀 Starting training with 640x640 input (your original model)...")
    print(f"📋 Configuration:")
    print(f"   • Batch Size: {BATCH_SIZE}")
    print(f"   • Learning Rate: {LEARNING_RATE}")
    print(f"   • Max Epochs: {NUM_EPOCHS}")
    print(f"   • Early Stopping Patience: {PATIENCE}")
    print(f"   • Device: {DEVICE}")
    print(f"   • Model Save Path: {MODEL_SAVE_PATH}")
    print("=" * 60)
    
    # Create datasets using configuration
    train_dataset = SoccerFieldDataset(
        data_root=DATA_ROOT,
        ann_file=TRAIN_ANN_FILE,
        img_prefix=TRAIN_IMG_PREFIX
    )
    
    val_dataset = SoccerFieldDataset(
        data_root=DATA_ROOT,
        ann_file=VAL_ANN_FILE,
        img_prefix=VAL_IMG_PREFIX
    )
    
    # Create data loaders using configuration
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"📊 Train samples: {len(train_dataset)}")
    print(f"📊 Val samples: {len(val_dataset)}")
    
    # Create model
    model = create_simple_model()
    device = torch.device(DEVICE if torch.backends.mps.is_available() and DEVICE == 'mps' else 
                         'cuda' if torch.cuda.is_available() and DEVICE == 'cuda' else 'cpu')
    model = model.to(device)
    
    print(f"🖥️  Using device: {device}")
    
    # Better loss function for keypoint detection
    def keypoint_loss(pred, target, visibility):
        """Custom loss function optimized for keypoint detection"""
        # Calculate distance between predicted and target keypoints
        diff = pred - target
        distances = torch.sqrt(torch.sum(diff ** 2, dim=-1))  # Euclidean distance
        
        # Apply visibility mask
        visible_mask = visibility > 0
        if visible_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        # Only calculate loss for visible keypoints
        visible_distances = distances[visible_mask]
        
        # Use smooth L1 loss for better gradient flow
        smooth_l1 = torch.where(
            visible_distances < 1.0,
            0.5 * visible_distances ** 2,
            visible_distances - 0.5
        )
        
        return torch.mean(smooth_l1)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop with early stopping
    best_val_loss = float('inf')
    patience_counter = 0
    
    print(f"🎯 Training for up to {NUM_EPOCHS} epochs with early stopping (patience={PATIENCE})")
    print("=" * 60)
    
    for epoch in range(NUM_EPOCHS):
        # Training
        model.train()
        train_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(device)
            keypoints = batch['keypoints'][:, :, :2].to(device)  # x, y coordinates
            visibility = batch['keypoints'][:, :, 2].to(device)  # visibility flags
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # Calculate loss only for visible keypoints
            # Create mask for visible keypoints (visibility > 0)
            visible_mask = visibility > 0
            
            # Use custom keypoint loss function
            loss = keypoint_loss(outputs, keypoints, visibility)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % LOG_INTERVAL == 0:
                print(f'Epoch {epoch+1}/{NUM_EPOCHS}, Batch {batch_idx}, Loss: {loss.item():.4f}')
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                keypoints = batch['keypoints'][:, :, :2].to(device)
                visibility = batch['keypoints'][:, :, 2].to(device)
                
                outputs = model(images)
                
                # Calculate loss only for visible keypoints
                visible_mask = visibility > 0
                
                # Use custom keypoint loss function
                loss = keypoint_loss(outputs, keypoints, visibility)
                
                val_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f'Epoch {epoch+1}/{NUM_EPOCHS}:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Loss: {avg_val_loss:.4f}')
        
        # Update learning rate scheduler
        scheduler.step(avg_val_loss)
        
        # Save best model and check for early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0  # Reset patience counter
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f'  💾 Saved best model (Val Loss: {avg_val_loss:.4f})')
        else:
            patience_counter += 1
            print(f'  ⏳ No improvement ({patience_counter}/{PATIENCE} epochs)')
            
            # Early stopping check
            if patience_counter >= PATIENCE:
                print(f'  🛑 Early stopping triggered after {epoch+1} epochs!')
                print(f'  📈 Best validation loss: {best_val_loss:.4f}')
                break
        
        print('-' * 50)
    
    print("🎉 Training completed!")
    print(f"📈 Best validation loss: {best_val_loss:.4f}")
    print(f"💾 Model saved as: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model()
