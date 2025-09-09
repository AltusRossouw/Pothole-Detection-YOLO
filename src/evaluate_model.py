#!/usr/bin/env python3
"""
Model evaluation script for pothole detection YOLO model.
"""

import argparse
import torch
from ultralytics import YOLO
from pathlib import Path
import logging
import json
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_model(model_path, data_path, device='auto'):
    """
    Evaluate trained YOLO model.
    
    Args:
        model_path: Path to trained model weights
        data_path: Path to dataset YAML file
        device: Device to use for evaluation
    """
    logger.info(f"🔍 Starting model evaluation")
    logger.info(f"Model: {model_path}")
    logger.info(f"Data: {data_path}")
    
    # Check device availability
    if device == 'auto':
        if torch.backends.mps.is_available():
            device = 'mps'
            logger.info("✅ Using MPS for evaluation")
        else:
            device = 'cpu'
            logger.info("⚠️ MPS not available, using CPU")
    
    # Load model
    try:
        model = YOLO(model_path)
        logger.info("✅ Model loaded successfully")
    except Exception as e:
        logger.error(f"❌ Failed to load model: {str(e)}")
        raise
    
    # Run validation
    logger.info("🏃‍♂️ Running evaluation...")
    results = model.val(
        data=data_path,
        device=device,
        save_json=True,
        save_hybrid=True,
        conf=0.001,
        iou=0.6,
        plots=True,
        verbose=True
    )
    
    # Extract metrics
    metrics = {
        'timestamp': datetime.now().isoformat(),
        'model_path': str(model_path),
        'data_path': str(data_path),
        'device': device,
        'metrics': {
            'mAP50': float(results.box.map50),
            'mAP50-95': float(results.box.map),
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
            'fitness': float(results.fitness),
        }
    }
    
    # Per-class metrics
    if hasattr(results.box, 'maps'):
        metrics['per_class_ap'] = {}
        class_names = ['pothole', 'drain']
        for i, ap in enumerate(results.box.maps):
            if i < len(class_names):
                metrics['per_class_ap'][class_names[i]] = float(ap)
    
    # Save metrics
    results_dir = Path('results/metrics')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_file = results_dir / f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info("📊 Evaluation Results:")
    logger.info(f"  mAP50: {metrics['metrics']['mAP50']:.4f}")
    logger.info(f"  mAP50-95: {metrics['metrics']['mAP50-95']:.4f}")
    logger.info(f"  Precision: {metrics['metrics']['precision']:.4f}")
    logger.info(f"  Recall: {metrics['metrics']['recall']:.4f}")
    logger.info(f"  Fitness: {metrics['metrics']['fitness']:.4f}")
    
    if 'per_class_ap' in metrics:
        logger.info("  Per-class AP:")
        for class_name, ap in metrics['per_class_ap'].items():
            logger.info(f"    {class_name}: {ap:.4f}")
    
    logger.info(f"💾 Detailed metrics saved to: {metrics_file}")
    
    return results, metrics


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description='Evaluate YOLO pothole detection model')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model weights')
    parser.add_argument('--data', type=str, default='data.yaml',
                       help='Path to dataset YAML file')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'mps', '0'],
                       help='Device to use for evaluation')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not Path(args.model).exists():
        logger.error(f"❌ Model file not found: {args.model}")
        return
    
    if not Path(args.data).exists():
        logger.error(f"❌ Data file not found: {args.data}")
        return
    
    try:
        results, metrics = evaluate_model(
            model_path=args.model,
            data_path=args.data,
            device=args.device
        )
        logger.info("✅ Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Evaluation failed: {str(e)}")


if __name__ == '__main__':
    main()