#!/usr/bin/env python3
"""
Test script to validate the soccer field dataset and configuration
"""

import json
import os
from pathlib import Path

def test_dataset_structure():
    """Test if the dataset structure is correct"""
    print("🔍 Testing dataset structure...")
    
    data_root = "/Users/alexyu/Desktop/keypoint_model/keypoint_dataset/keypoint_data/"
    
    # Check if directories exist
    required_dirs = [
        "annotations/train",
        "annotations/val", 
        "annotations/test",
        "images/train",
        "images/val",
        "images/test"
    ]
    
    for dir_path in required_dirs:
        full_path = os.path.join(data_root, dir_path)
        if os.path.exists(full_path):
            print(f"✅ {dir_path} exists")
        else:
            print(f"❌ {dir_path} missing")
            return False
    
    return True

def test_annotation_files():
    """Test if annotation files are valid JSON and have correct structure"""
    print("\n🔍 Testing annotation files...")
    
    data_root = "/Users/alexyu/Desktop/keypoint_model/keypoint_dataset/keypoint_data/"
    
    annotation_files = [
        "annotations/train/train.json",
        "annotations/val/val.json",
        "annotations/test/test.json"
    ]
    
    for ann_file in annotation_files:
        full_path = os.path.join(data_root, ann_file)
        try:
            with open(full_path, 'r') as f:
                data = json.load(f)
            
            print(f"✅ {ann_file} is valid JSON")
            print(f"   - Images: {len(data.get('images', []))}")
            print(f"   - Annotations: {len(data.get('annotations', []))}")
            print(f"   - Categories: {len(data.get('categories', []))}")
            
            # Check if annotations have keypoints
            if data.get('annotations'):
                sample_ann = data['annotations'][0]
                if 'keypoints' in sample_ann:
                    keypoints = sample_ann['keypoints']
                    num_keypoints = len(keypoints) // 3  # Each keypoint has x, y, visibility
                    print(f"   - Keypoints per annotation: {num_keypoints}")
                else:
                    print(f"   ⚠️  No keypoints found in annotations")
            
        except Exception as e:
            print(f"❌ {ann_file} error: {e}")
            return False
    
    return True

def test_image_files():
    """Test if image files exist"""
    print("\n🔍 Testing image files...")
    
    data_root = "/Users/alexyu/Desktop/keypoint_model/keypoint_dataset/keypoint_data/"
    
    # Check train images
    train_img_dir = os.path.join(data_root, "images/train")
    if os.path.exists(train_img_dir):
        train_images = [f for f in os.listdir(train_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"✅ Train images: {len(train_images)}")
    
    # Check val images
    val_img_dir = os.path.join(data_root, "images/val")
    if os.path.exists(val_img_dir):
        val_images = [f for f in os.listdir(val_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"✅ Val images: {len(val_images)}")
    
    # Check test images
    test_img_dir = os.path.join(data_root, "images/test")
    if os.path.exists(test_img_dir):
        test_images = [f for f in os.listdir(test_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"✅ Test images: {len(test_images)}")
    
    return True

def main():
    """Main test function"""
    print("🚀 Soccer Field Dataset Validation")
    print("=" * 50)
    
    success = True
    
    # Test dataset structure
    if not test_dataset_structure():
        success = False
    
    # Test annotation files
    if not test_annotation_files():
        success = False
    
    # Test image files
    if not test_image_files():
        success = False
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 All tests passed! Dataset is ready for training.")
    else:
        print("❌ Some tests failed. Please check the issues above.")
    
    return success

if __name__ == "__main__":
    main()
