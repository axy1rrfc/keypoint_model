# Soccer Field Keypoint Detection (640x640)

This project trains a regression-based keypoint detector to localize 32 soccer-field landmarks on 640x640 images using PyTorch. It includes visibility-aware training (ignores invisible/out-of-frame keypoints), a custom keypoint loss optimized for pixel accuracy, learning-rate scheduling, and early stopping.

Quick clone instructions

git clone --recurse-submodules https://github.com/axy1rrfc/keypoint_model.git
cd keypoint_model
git lfs install
git lfs pull

## Setup

1. Create and activate a Conda environment

```bash
conda create -n mmpose python=3.10 -y
conda activate mmpose
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Verify dataset layout (COCO format)

```
keypoint_dataset/keypoint_data/
├── annotations/
│   ├── train/train.json
│   └── val/val.json
└── images/
    ├── train/
    └── val/
```

Images are expected to be 640x640. If not, the inference script scales predictions back to the original resolution before overlay.

## Train

Edit the configuration at the top of `train_640x640.py` if needed:
- DATA_ROOT, TRAIN_ANN_FILE, VAL_ANN_FILE, TRAIN_IMG_PREFIX, VAL_IMG_PREFIX
- NUM_KEYPOINTS, MODEL_DROPOUT
- BATCH_SIZE (keep 1 on Apple Silicon MPS), LEARNING_RATE, NUM_EPOCHS, PATIENCE
- MODEL_SAVE_PATH (default: `best_soccer_field_model_640x640_improved.pth`)

Run training:

```bash
cd /Users/alexyu/Desktop/keypoint_model
conda activate mmpose
python train_640x640.py
```

Training features:
- Visibility-aware loss (only visible keypoints contribute)
- Custom keypoint loss (Smooth L1 over Euclidean distances)
- ReduceLROnPlateau scheduler
- Early stopping with patience

The best checkpoint will be saved to `MODEL_SAVE_PATH`.

## Inference / Test

Run:

```bash
cd /Users/alexyu/Desktop/keypoint_model
conda activate mmpose
python inference_640x640.py
```

- Loads the best model
- Evaluates a few validation images
- Saves visualizations and JSON keypoints to `inference_results/new_model_1642/`

Notes:
- If input images are not 640x640, predictions are scaled back to the original resolution for correct overlays.

## Troubleshooting

- MPS memory errors: keep `BATCH_SIZE=1`, `num_workers=0`.
- BatchNorm errors with batch size 1: BatchNorm is removed from the head.
- Keypoints at top-left: those are invisible keypoints (v=0). The loss ignores them; visualizations may show them near (0,0) as placeholders.

## Files
- `train_640x640.py` — training script with configuration parameters at the top
- `inference_640x640.py` — inference and visualization script
- `test_dataset.py` — dataset validator (optional)
