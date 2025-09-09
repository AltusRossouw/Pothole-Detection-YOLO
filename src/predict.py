#!/usr/bin/env python3
"""
Inference script for pothole detection using trained YOLO model.
"""

import argparse
import torch
from ultralytics import YOLO
from pathlib import Path
import cv2
import logging
from datetime import datetime
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_inference(model_path, source, device='auto', conf=0.5, save_results=True):
    """
    Run inference on images or video using trained YOLO model.
    
    Args:
        model_path: Path to trained model weights
        source: Path to image, directory, or video
        device: Device to use for inference
        conf: Confidence threshold
        save_results: Whether to save annotated results
    """
    logger.info(f"🔮 Starting inference")
    logger.info(f"Model: {model_path}")
    logger.info(f"Source: {source}")
    logger.info(f"Confidence threshold: {conf}")
    
    # Check device availability
    if device == 'auto':
        if torch.backends.mps.is_available():
            device = 'mps'
            logger.info("✅ Using MPS for inference")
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
    
    # Setup output directory
    output_dir = Path('results') / 'predictions' / datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run inference
    logger.info("🏃‍♂️ Running inference...")
    results = model(
        source=source,
        device=device,
        conf=conf,
        save=save_results,
        save_txt=True,
        save_conf=True,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True
    )
    
    # Process and summarize results
    detection_summary = {
        'timestamp': datetime.now().isoformat(),
        'model_path': str(model_path),
        'source': str(source),
        'confidence_threshold': conf,
        'device': device,
        'detections': []
    }
    
    class_names = {0: 'pothole', 1: 'drain'}
    total_detections = 0
    class_counts = {'pothole': 0, 'drain': 0}
    
    for i, result in enumerate(results):
        image_detections = {
            'image': str(result.path) if hasattr(result, 'path') else f'image_{i}',
            'objects': []
        }
        
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = class_names.get(class_id, f'class_{class_id}')
                confidence = float(box.conf[0])
                
                # Bounding box coordinates (xyxy format)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                detection = {
                    'class': class_name,
                    'confidence': confidence,
                    'bbox': {
                        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                        'center_x': (x1 + x2) / 2,
                        'center_y': (y1 + y2) / 2,
                        'width': x2 - x1,
                        'height': y2 - y1
                    }
                }
                
                image_detections['objects'].append(detection)
                class_counts[class_name] += 1
                total_detections += 1
        
        detection_summary['detections'].append(image_detections)
    
    # Add summary statistics
    detection_summary['summary'] = {
        'total_images': len(results),
        'total_detections': total_detections,
        'class_counts': class_counts,
        'average_detections_per_image': total_detections / len(results) if results else 0
    }
    
    # Save summary
    summary_file = output_dir / 'detection_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(detection_summary, f, indent=2)
    
    # Log results
    logger.info("📊 Inference Results:")
    logger.info(f"  Total images processed: {len(results)}")
    logger.info(f"  Total detections: {total_detections}")
    logger.info(f"  Potholes detected: {class_counts['pothole']}")
    logger.info(f"  Drains detected: {class_counts['drain']}")
    logger.info(f"  Average detections per image: {total_detections / len(results) if results else 0:.2f}")
    
    if save_results:
        logger.info(f"💾 Results saved to: {output_dir}")
        logger.info(f"📄 Summary saved to: {summary_file}")
    
    return results, detection_summary


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description='Run inference with YOLO pothole detection model')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model weights')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to image, directory of images, or video file')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'mps', '0'],
                       help='Device to use for inference')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold (default: 0.5)')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save annotated results')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not Path(args.model).exists():
        logger.error(f"❌ Model file not found: {args.model}")
        return
    
    source_path = Path(args.source)
    if not source_path.exists():
        logger.error(f"❌ Source not found: {args.source}")
        return
    
    # Validate confidence threshold
    if not 0.0 <= args.conf <= 1.0:
        logger.error(f"❌ Confidence threshold must be between 0.0 and 1.0, got: {args.conf}")
        return
    
    try:
        results, summary = run_inference(
            model_path=args.model,
            source=args.source,
            device=args.device,
            conf=args.conf,
            save_results=not args.no_save
        )
        logger.info("✅ Inference completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Inference failed: {str(e)}")


if __name__ == '__main__':
    main()