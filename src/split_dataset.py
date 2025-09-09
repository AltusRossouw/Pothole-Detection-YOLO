#!/usr/bin/env python3
"""
Dataset splitting utility for pothole detection project.
Splits dataset into train/validation/test sets while maintaining class distribution.
"""

import argparse
import os
import shutil
import random
from pathlib import Path
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_class_distribution(labels_dir):
    """Analyze class distribution in the dataset."""
    class_counts = defaultdict(int)
    total_objects = 0
    
    for label_file in Path(labels_dir).glob('*.txt'):
        with open(label_file, 'r') as f:
            for line in f:
                if line.strip():
                    class_id = int(line.split()[0])
                    class_counts[class_id] += 1
                    total_objects += 1
    
    return class_counts, total_objects


def split_dataset(input_dir, output_dir, train_ratio=0.7, val_ratio=0.2, seed=42):
    """
    Split dataset into train/validation/test sets.
    
    Args:
        input_dir: Directory containing images/ and labels/ folders
        output_dir: Output directory for split datasets
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    images_dir = input_path / 'images'
    labels_dir = input_path / 'labels'
    
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError("Input directory must contain 'images' and 'labels' folders")
    
    # Get all image files
    image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png')) + list(images_dir.glob('*.jpeg'))
    
    if not image_files:
        raise ValueError("No image files found in the input directory")
    
    logger.info(f"Found {len(image_files)} images")
    
    # Analyze class distribution
    class_counts, total_objects = get_class_distribution(labels_dir)
    logger.info(f"Dataset statistics:")
    logger.info(f"  Total images: {len(image_files)}")
    logger.info(f"  Total objects: {total_objects}")
    for class_id, count in class_counts.items():
        logger.info(f"  Class {class_id}: {count} objects ({count/total_objects*100:.1f}%)")
    
    # Shuffle and split
    random.shuffle(image_files)
    
    n_train = int(len(image_files) * train_ratio)
    n_val = int(len(image_files) * val_ratio)
    n_test = len(image_files) - n_train - n_val
    
    splits = {
        'train': image_files[:n_train],
        'val': image_files[n_train:n_train + n_val],
        'test': image_files[n_train + n_val:]
    }
    
    logger.info(f"Split sizes:")
    logger.info(f"  Train: {len(splits['train'])} images ({len(splits['train'])/len(image_files)*100:.1f}%)")
    logger.info(f"  Val: {len(splits['val'])} images ({len(splits['val'])/len(image_files)*100:.1f}%)")
    logger.info(f"  Test: {len(splits['test'])} images ({len(splits['test'])/len(image_files)*100:.1f}%)")
    
    # Create output directories
    for split in splits.keys():
        (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Copy files
    for split, files in splits.items():
        logger.info(f"Copying {split} files...")
        
        for img_file in files:
            # Copy image
            dst_img = output_path / split / 'images' / img_file.name
            shutil.copy2(img_file, dst_img)
            
            # Copy corresponding label
            label_file = labels_dir / f"{img_file.stem}.txt"
            if label_file.exists():
                dst_label = output_path / split / 'labels' / label_file.name
                shutil.copy2(label_file, dst_label)
            else:
                logger.warning(f"Label file not found for {img_file.name}")
    
    logger.info("✅ Dataset split completed successfully!")
    
    # Verify class distribution in each split
    for split in splits.keys():
        split_labels_dir = output_path / split / 'labels'
        if split_labels_dir.exists():
            split_class_counts, split_total = get_class_distribution(split_labels_dir)
            logger.info(f"{split.capitalize()} set class distribution:")
            for class_id, count in split_class_counts.items():
                logger.info(f"  Class {class_id}: {count} objects ({count/split_total*100:.1f}%)")


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description='Split dataset for YOLO training')
    parser.add_argument('--input', type=str, required=True,
                       help='Input directory containing images/ and labels/')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory for split datasets')
    parser.add_argument('--train-ratio', type=float, default=0.7,
                       help='Proportion for training set (default: 0.7)')
    parser.add_argument('--val-ratio', type=float, default=0.2,
                       help='Proportion for validation set (default: 0.2)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Validate ratios
    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    if test_ratio < 0:
        logger.error("Train ratio + validation ratio cannot exceed 1.0")
        return
    
    logger.info(f"Dataset will be split as:")
    logger.info(f"  Train: {args.train_ratio*100:.1f}%")
    logger.info(f"  Validation: {args.val_ratio*100:.1f}%")
    logger.info(f"  Test: {test_ratio*100:.1f}%")
    
    try:
        split_dataset(
            input_dir=args.input,
            output_dir=args.output,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed
        )
    except Exception as e:
        logger.error(f"Error splitting dataset: {str(e)}")


if __name__ == '__main__':
    main()