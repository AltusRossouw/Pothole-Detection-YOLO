#!/usr/bin/env python3
"""
Training script for YOLOv8 pothole detection model optimized for Apple Silicon.
"""

import argparse
import os
import torch
import yaml
from pathlib import Path
from ultralytics import YOLO
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def check_mps_availability():
    """Check if MPS (Metal Performance Shaders) is available."""
    if torch.backends.mps.is_available():
        logger.info("✅ MPS is available - using Apple Silicon GPU acceleration")
        return True
    else:
        logger.warning("⚠️ MPS not available - falling back to CPU")
        return False


def setup_directories():
    """Create necessary directories for training."""
    dirs = ['models/weights', 'results/plots', 'results/metrics', 'logs']
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    logger.info("📁 Directories set up successfully")


def load_config(config_path):
    """Load dataset configuration."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"✅ Loaded config from {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"❌ Config file not found: {config_path}")
        raise
    except yaml.YAMLError as e:
        logger.error(f"❌ Error parsing config file: {e}")
        raise


def train_model(args):
    """Main training function."""
    logger.info("🚀 Starting YOLOv8 training for pothole detection")
    
    # Check MPS availability
    mps_available = check_mps_availability()
    
    # Set device
    if args.device == 'auto':
        device = 'mps' if mps_available else 'cpu'
    else:
        device = args.device
    
    logger.info(f"🖥️ Using device: {device}")
    
    # Setup directories
    setup_directories()
    
    # Load dataset config
    config = load_config(args.data)
    logger.info(f"📊 Training on {config['nc']} classes: {config['names']}")
    
    # Initialize model
    model = YOLO(args.model)
    logger.info(f"🤖 Loaded model: {args.model}")
    
    # Training parameters
    train_params = {
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch_size,
        'imgsz': args.img_size,
        'device': device,
        'save_period': args.save_period,
        'patience': args.patience,
        'save': True,
        'verbose': True,
        'plots': True,
        'val': True,
        'cache': args.cache,
        'workers': args.workers,
        'project': 'results',
        'name': f'train_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        'exist_ok': True,
    }
    
    # Add optimizer settings for Apple Silicon
    if device == 'mps':
        train_params.update({
            'optimizer': 'AdamW',  # Works well with MPS
            'lr0': 0.001,  # Conservative learning rate for MPS
            'momentum': 0.9,
            'weight_decay': 0.0005,
        })
    
    logger.info("📋 Training parameters:")
    for key, value in train_params.items():
        logger.info(f"  {key}: {value}")
    
    try:
        # Start training
        logger.info("🏃‍♂️ Starting training...")
        results = model.train(**train_params)
        
        # Save final model
        model_save_path = f"models/weights/best_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
        model.save(model_save_path)
        logger.info(f"💾 Model saved to: {model_save_path}")
        
        # Print results summary
        logger.info("🎉 Training completed successfully!")
        logger.info(f"📈 Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
        logger.info(f"📈 Best mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
        
        return results
        
    except Exception as e:
        logger.error(f"❌ Training failed: {str(e)}")
        raise


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description='Train YOLOv8 for pothole detection')
    
    # Required arguments
    parser.add_argument('--data', type=str, default='data.yaml',
                      help='Path to dataset YAML file')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                      help='Model to train (yolov8n.pt, yolov8s.pt, yolov8m.pt)')
    parser.add_argument('--epochs', type=int, default=100,
                      help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                      help='Batch size for training')
    parser.add_argument('--img-size', type=int, default=640,
                      help='Image size for training')
    
    # Device arguments
    parser.add_argument('--device', type=str, default='auto',
                      choices=['auto', 'cpu', 'mps', '0'],
                      help='Device to use for training')
    
    # Training arguments
    parser.add_argument('--save-period', type=int, default=10,
                      help='Save checkpoint every N epochs')
    parser.add_argument('--patience', type=int, default=50,
                      help='Early stopping patience')
    parser.add_argument('--cache', action='store_true',
                      help='Cache images for faster training')
    parser.add_argument('--workers', type=int, default=8,
                      help='Number of data loading workers')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not os.path.exists(args.data):
        logger.error(f"❌ Data file not found: {args.data}")
        return
    
    # Start training
    try:
        results = train_model(args)
        logger.info("✅ Training pipeline completed successfully!")
    except KeyboardInterrupt:
        logger.info("⏹️ Training interrupted by user")
    except Exception as e:
        logger.error(f"❌ Training failed: {str(e)}")


if __name__ == '__main__':
    main()