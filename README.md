# Pothole Detection using YOLOv8

A computer vision project for detecting potholes and drains using YOLOv8 object detection model, optimized for Apple Silicon MacBooks.

## Overview

This project implements a YOLOv8-based object detection system to identify:
- **Potholes** (Class 0)
- **Drains** (Class 1)

The model is specifically optimized for training on Apple Silicon MacBooks using Metal Performance Shaders (MPS) for GPU acceleration.

## Features

- ✅ YOLOv8 training optimized for Apple Silicon
- ✅ MPS (Metal Performance Shaders) GPU acceleration
- ✅ Automated dataset splitting
- ✅ Model evaluation and metrics
- ✅ Inference pipeline for new images
- ✅ Docker support for reproducible environments
- ✅ GitHub Actions for automated validation

## Project Structure

```
Pothole-Detection-YOLO/
├── README.md
├── requirements.txt
├── data.yaml
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── src/
│   ├── __init__.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── predict.py
│   ├── split_dataset.py
│   └── utils/
│       ├── __init__.py
│       ├── data_utils.py
│       └── visualization.py
├── data/
│   ├── raw/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── models/
│   ├── weights/
│   └── configs/
├── results/
│   ├── plots/
│   └── metrics/
├── notebooks/
│   └── analysis.ipynb
└── .github/
    └── workflows/
        └── model-validation.yml
```

## Installation

### Prerequisites

- macOS with Apple Silicon (M1/M2/M3)
- Python 3.8-3.11
- Git

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/AltusRossouw/Pothole-Detection-YOLO.git
cd Pothole-Detection-YOLO
```

2. **Create virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Verify MPS availability:**
```python
import torch
print(f"MPS available: {torch.backends.mps.is_available()}")
print(f"MPS built: {torch.backends.mps.is_built()}")
```

## Dataset Preparation

1. **Organize your dataset:**
   - Place raw images in `data/raw/images/`
   - Place YOLO format labels in `data/raw/labels/`

2. **Split dataset:**
```bash
python src/split_dataset.py --input data/raw --output data --train-ratio 0.7 --val-ratio 0.2
```

## Training

### Basic Training

```bash
python src/train_model.py --data data.yaml --epochs 100 --batch-size 16
```

### Advanced Training Options

```bash
python src/train_model.py \
    --data data.yaml \
    --epochs 200 \
    --batch-size 32 \
    --img-size 640 \
    --model yolov8n.pt \
    --device mps \
    --save-period 10
```

## Evaluation

```bash
python src/evaluate_model.py --model models/weights/best.pt --data data.yaml
```

## Inference

### Single Image
```bash
python src/predict.py --model models/weights/best.pt --source path/to/image.jpg
```

### Batch Inference
```bash
python src/predict.py --model models/weights/best.pt --source data/test/images/
```

## Docker Usage

### Build and Run
```bash
docker-compose up --build
```

### Training in Container
```bash
docker run -v $(pwd):/workspace pothole-detection python src/train_model.py
```

## Performance Tips for Apple Silicon

1. **Optimize batch size:** Start with 16-32, adjust based on memory
2. **Use MPS device:** Automatically detected in training scripts
3. **Monitor memory usage:** Use Activity Monitor during training
4. **Image size:** 640x640 is optimal for most cases

## Model Configuration

The project uses YOLOv8 with the following class configuration:

```yaml
# Class definitions
0: pothole
1: drain
```

## Results and Metrics

Training results are saved in `results/`:
- Training/validation curves
- Confusion matrix
- Precision/Recall curves
- Model weights

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

MIT License - see LICENSE file for details.

## Troubleshooting

### Common Issues

**MPS not available:**
```bash
# Check macOS version (requires 12.3+)
sw_vers
# Update PyTorch if needed
pip install --upgrade torch torchvision
```

**Memory issues:**
- Reduce batch size
- Use smaller model (yolov8n instead of yolov8m)
- Reduce image size

**Training stops unexpectedly:**
- Check available disk space
- Monitor system temperature
- Reduce training intensity

## Contact

For questions or issues, please create a GitHub issue or contact the maintainer.