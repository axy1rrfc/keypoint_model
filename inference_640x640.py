#!/usr/bin/env python3
"""
Test the new 640x640 model on validation images
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from pathlib import Path

class SimpleKeypointModel(nn.Module):
    """Simple CNN model for keypoint detection - matches training"""
    
    def __init__(self, num_keypoints=32, dropout=0.5):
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
        
        # Keypoint regression head - improved architecture matching training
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

def load_model(model_path, device):
    """Load the trained model"""
    model = SimpleKeypointModel(num_keypoints=32)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def preprocess_image(image_path):
    """Preprocess image for inference - keep 640x640"""
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Ensure image is 640x640 (should already be)
    if image.shape[:2] != (640, 640):
        image = cv2.resize(image, (640, 640))
        print(f"⚠️  Resized image to (640, 640)")
    
    # Normalize to [0, 1]
    image_normalized = image.astype(np.float32) / 255.0
    
    # Convert to tensor and add batch dimension
    image_tensor = torch.tensor(image_normalized).permute(2, 0, 1).unsqueeze(0)
    
    return image_tensor, image

def visualize_keypoints(image, keypoints, save_path=None):
    """Visualize keypoints on image"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    ax.imshow(image)
    
    # Plot keypoints
    ax.scatter(keypoints[:, 0], keypoints[:, 1], c='red', s=50, alpha=0.8)
    
    # Add keypoint numbers
    for i, (x, y) in enumerate(keypoints):
        ax.annotate(str(i), (x, y), xytext=(5, 5), textcoords='offset points',
                   fontsize=8, color='white', weight='bold')
    
    ax.set_title('Soccer Field Keypoints Detection (640x640 - New Model - Val Loss: 1642.76)')
    ax.axis('off')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"💾 Visualization saved to: {save_path}")
    
    plt.show()

def test_model():
    """Test the new model on validation images"""
    print("🧪 Testing new 640x640 model on validation images...")
    
    # Setup
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")
    
    # Load model
    model_path = "best_soccer_field_model_640x640_improved.pth"
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return
    
    print("📥 Loading model...")
    model = load_model(model_path, device)
    
    # Dataset paths
    data_root = "/Users/alexyu/Desktop/keypoint_model/keypoint_dataset/keypoint_data/"
    val_ann_file = os.path.join(data_root, "annotations/val/val.json")
    
    # Load validation annotations
    with open(val_ann_file, 'r') as f:
        val_data = json.load(f)
    
    # Test on first 3 validation images
    sample_images = val_data['images'][:3]
    
    for i, img_info in enumerate(sample_images):
        img_path = os.path.join(data_root, "images/val", img_info['file_name'])
        print(f"\n📸 Testing image {i+1}/3: {img_info['file_name']}")
        
        try:
            # Preprocess image
            image_tensor, image = preprocess_image(img_path)
            image_tensor = image_tensor.to(device)
            
            # Run inference
            with torch.no_grad():
                keypoints = model(image_tensor)
            
            # Get keypoints in 640x640 coordinates
            keypoints_640 = keypoints.squeeze(0).cpu().numpy()  # (32, 2)
            
            # Create output directory
            output_dir = f"inference_results/new_model_1642"
            os.makedirs(output_dir, exist_ok=True)
            
            # Visualize results
            output_path = os.path.join(output_dir, f"result_{i+1}_{Path(img_info['file_name']).stem}.png")
            visualize_keypoints(image, keypoints_640, output_path)
            
            # Save keypoints as JSON
            keypoints_json = {
                "image_path": img_path,
                "keypoints": keypoints_640.tolist(),
                "num_keypoints": len(keypoints_640),
                "image_size": "640x640",
                "model": "best_soccer_field_model_640x640_improved.pth",
                "note": "Improved model with custom keypoint loss function - only visible keypoints included"
            }
            
            json_path = os.path.join(output_dir, f"keypoints_{i+1}_{Path(img_info['file_name']).stem}.json")
            with open(json_path, 'w') as f:
                json.dump(keypoints_json, f, indent=2)
            
            print(f"💾 Keypoints saved to: {json_path}")
            print(f"✅ Found {len(keypoints_640)} keypoints")
            
        except Exception as e:
            print(f"❌ Error processing {img_info['file_name']}: {e}")
    
    print(f"\n🎉 Testing completed!")
    print(f"📁 Results saved in: inference_results/new_model_1642/")

if __name__ == "__main__":
    test_model()
