#!/usr/bin/env python3
"""
Evaluate the keypoint detection model performance
"""

import json
import numpy as np
from pathlib import Path

def load_predictions_and_ground_truth():
    """Load predictions and ground truth annotations"""
    
    # Load ground truth
    gt_file = "/Users/alexyu/Desktop/keypoint_model/keypoint_dataset/keypoint_data/annotations/val/val.json"
    with open(gt_file, 'r') as f:
        gt_data = json.load(f)
    
    # Create mapping of image filename to annotation
    gt_map = {}
    for img in gt_data['images']:
        img_filename = img['file_name']
        img_id = img['id']
        
        # Find corresponding annotation
        for ann in gt_data['annotations']:
            if ann['image_id'] == img_id:
                # Parse keypoints: [x1, y1, v1, x2, y2, v2, ...]
                kpts = np.array(ann['keypoints']).reshape(-1, 3)
                gt_map[img_filename] = {
                    'keypoints': kpts[:, :2],  # x, y coordinates
                    'visibility': kpts[:, 2]    # visibility flags
                }
                break
    
    # Load predictions for the 3 test images
    pred_dir = Path("/Users/alexyu/Desktop/keypoint_model/inference_results/new_model_1642")
    
    predictions = {}
    for json_file in pred_dir.glob("keypoints_*.json"):
        with open(json_file, 'r') as f:
            pred_data = json.load(f)
        
        # Extract filename from the image path
        img_path = Path(pred_data['image_path'])
        img_filename = img_path.name
        
        predictions[img_filename] = np.array(pred_data['keypoints'])
    
    return predictions, gt_map

def calculate_metrics(predictions, gt_map):
    """Calculate accuracy metrics"""
    
    print("=" * 80)
    print("🎯 MODEL EVALUATION RESULTS")
    print("=" * 80)
    
    all_errors = []
    all_visible_errors = []
    total_visible_kpts = 0
    correct_at_5px = 0
    correct_at_10px = 0
    correct_at_20px = 0
    correct_at_50px = 0
    
    for img_filename, pred_kpts in predictions.items():
        if img_filename not in gt_map:
            print(f"⚠️  Warning: No ground truth for {img_filename}")
            continue
        
        gt_kpts = gt_map[img_filename]['keypoints']
        visibility = gt_map[img_filename]['visibility']
        
        print(f"\n📸 Image: {img_filename}")
        print(f"   Ground truth keypoints: {len(gt_kpts)}")
        print(f"   Visible keypoints: {np.sum(visibility > 0)}")
        print(f"   Predicted keypoints: {len(pred_kpts)}")
        
        # Calculate errors for each keypoint
        errors = np.sqrt(np.sum((pred_kpts - gt_kpts) ** 2, axis=1))
        
        # Filter for visible keypoints only
        visible_mask = visibility > 0
        visible_errors = errors[visible_mask]
        
        total_visible_kpts += np.sum(visible_mask)
        all_errors.extend(errors)
        all_visible_errors.extend(visible_errors)
        
        # Count accurate predictions at different thresholds
        correct_at_5px += np.sum(visible_errors <= 5)
        correct_at_10px += np.sum(visible_errors <= 10)
        correct_at_20px += np.sum(visible_errors <= 20)
        correct_at_50px += np.sum(visible_errors <= 50)
        
        print(f"   Mean error (all): {np.mean(errors):.2f} pixels")
        print(f"   Mean error (visible only): {np.mean(visible_errors):.2f} pixels")
        print(f"   Median error (visible): {np.median(visible_errors):.2f} pixels")
        print(f"   Max error (visible): {np.max(visible_errors):.2f} pixels")
        print(f"   Min error (visible): {np.min(visible_errors):.2f} pixels")
    
    # Overall statistics
    print("\n" + "=" * 80)
    print("📊 OVERALL STATISTICS")
    print("=" * 80)
    
    all_visible_errors = np.array(all_visible_errors)
    
    print(f"\n✨ Accuracy Metrics:")
    print(f"   Total visible keypoints evaluated: {total_visible_kpts}")
    print(f"   Mean error (visible keypoints): {np.mean(all_visible_errors):.2f} pixels")
    print(f"   Median error (visible keypoints): {np.median(all_visible_errors):.2f} pixels")
    print(f"   Std deviation: {np.std(all_visible_errors):.2f} pixels")
    
    print(f"\n🎯 Success Rates (visible keypoints only):")
    print(f"   Within  5 pixels: {correct_at_5px}/{total_visible_kpts} ({100*correct_at_5px/total_visible_kpts:.1f}%)")
    print(f"   Within 10 pixels: {correct_at_10px}/{total_visible_kpts} ({100*correct_at_10px/total_visible_kpts:.1f}%)")
    print(f"   Within 20 pixels: {correct_at_20px}/{total_visible_kpts} ({100*correct_at_20px/total_visible_kpts:.1f}%)")
    print(f"   Within 50 pixels: {correct_at_50px}/{total_visible_kpts} ({100*correct_at_50px/total_visible_kpts:.1f}%)")
    
    # Assessment
    print(f"\n📋 ASSESSMENT:")
    mean_error = np.mean(all_visible_errors)
    
    if mean_error < 5:
        assessment = "🌟 EXCELLENT - Model is highly accurate!"
        recommendation = "Model is production-ready."
    elif mean_error < 10:
        assessment = "✅ GOOD - Model performs well."
        recommendation = "Model is suitable for most applications."
    elif mean_error < 20:
        assessment = "⚠️  FAIR - Model needs improvement."
        recommendation = "Consider more training epochs, data augmentation, or architecture improvements."
    elif mean_error < 50:
        assessment = "❌ POOR - Model needs significant improvement."
        recommendation = "Consider: more training data, better architecture, or hyperparameter tuning."
    else:
        assessment = "🚫 VERY POOR - Model is not useful."
        recommendation = "Major changes needed: check data quality, model architecture, and training process."
    
    print(f"   {assessment}")
    print(f"   Recommendation: {recommendation}")
    
    # Validation loss context
    print(f"\n📉 Training Context:")
    print(f"   Validation loss: 1642.76")
    print(f"   Note: This loss value represents the custom keypoint loss (smooth L1) during training.")
    print(f"   The actual mean pixel error is: {mean_error:.2f} pixels")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    predictions, gt_map = load_predictions_and_ground_truth()
    calculate_metrics(predictions, gt_map)

