"""
Sample Data Generator for Medical Image Classifier

This script creates sample medical images for testing the classification system.
"""

import os
import cv2
import numpy as np
from pathlib import Path


def create_sample_medical_image(width=128, height=128, image_type="normal", seed=None):
    """
    Create a sample medical image for testing.
    
    Args:
        width (int): Image width
        height (int): Image height
        image_type (str): Type of image ("normal" or "abnormal")
        seed (int): Random seed for reproducibility
        
    Returns:
        numpy.ndarray: Generated image
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Create base image
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    if image_type == "normal":
        # Normal image: more uniform, less contrast
        base_intensity = np.random.randint(100, 180)
        noise = np.random.normal(0, 20, (height, width, 3))
        image = np.clip(base_intensity + noise, 0, 255).astype(np.uint8)
        
        # Add some anatomical-like structures
        center_x, center_y = width // 2, height // 2
        
        # Simulate bone structure (brighter)
        cv2.ellipse(image, (center_x, center_y), (width//4, height//6), 0, 0, 360, (200, 200, 200), -1)
        
        # Add some texture
        for _ in range(5):
            x = np.random.randint(0, width)
            y = np.random.randint(0, height)
            cv2.circle(image, (x, y), np.random.randint(2, 8), (180, 180, 180), -1)
    
    else:  # abnormal
        # Abnormal image: more variation, higher contrast
        base_intensity = np.random.randint(50, 200)
        noise = np.random.normal(0, 40, (height, width, 3))
        image = np.clip(base_intensity + noise, 0, 255).astype(np.uint8)
        
        # Add abnormal structures
        center_x, center_y = width // 2, height // 2
        
        # Simulate bone structure with abnormalities
        cv2.ellipse(image, (center_x, center_y), (width//4, height//6), 0, 0, 360, (220, 220, 220), -1)
        
        # Add abnormal spots/lesions
        for _ in range(8):
            x = np.random.randint(0, width)
            y = np.random.randint(0, height)
            radius = np.random.randint(3, 12)
            intensity = np.random.randint(50, 150)
            cv2.circle(image, (x, y), radius, (intensity, intensity, intensity), -1)
        
        # Add some irregular patterns
        for _ in range(3):
            pts = np.array([[np.random.randint(0, width), np.random.randint(0, height)] 
                           for _ in range(4)], np.int32)
            intensity = np.random.randint(100, 180)
            cv2.fillPoly(image, [pts], (intensity, intensity, intensity))
    
    return image


def create_sample_dataset(dataset_path="dataset", num_samples_per_class=50):
    """
    Create a complete sample dataset.
    
    Args:
        dataset_path (str): Path to dataset directory
        num_samples_per_class (int): Number of samples per class per split
    """
    print("Creating sample medical image dataset...")
    
    # Create directory structure
    directories = [
        os.path.join(dataset_path, "train", "Normal"),
        os.path.join(dataset_path, "train", "Abnormal"),
        os.path.join(dataset_path, "test", "Normal"),
        os.path.join(dataset_path, "test", "Abnormal")
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")
    
    # Generate images
    splits = ["train", "test"]
    classes = ["Normal", "Abnormal"]
    
    total_images = 0
    
    for split in splits:
        for class_name in classes:
            print(f"\nGenerating {num_samples_per_class} {class_name} images for {split} set...")
            
            for i in range(num_samples_per_class):
                # Create image
                image_type = "normal" if class_name == "Normal" else "abnormal"
                seed = hash(f"{split}_{class_name}_{i}") % 2**32  # Deterministic seed
                image = create_sample_medical_image(
                    width=128, 
                    height=128, 
                    image_type=image_type,
                    seed=seed
                )
                
                # Save image
                filename = f"{class_name.lower()}_{i:03d}.png"
                filepath = os.path.join(dataset_path, split, class_name, filename)
                cv2.imwrite(filepath, image)
                total_images += 1
                
                if (i + 1) % 10 == 0:
                    print(f"  Generated {i + 1}/{num_samples_per_class} images")
    
    print(f"\n✅ Sample dataset created successfully!")
    print(f"📊 Total images generated: {total_images}")
    print(f"📁 Dataset structure:")
    print(f"   - Train Normal: {num_samples_per_class} images")
    print(f"   - Train Abnormal: {num_samples_per_class} images")
    print(f"   - Test Normal: {num_samples_per_class} images")
    print(f"   - Test Abnormal: {num_samples_per_class} images")
    print(f"\n🚀 You can now run: python src/train.py")


def create_demo_images(output_dir="demo_images", num_images=10):
    """
    Create demo images for showcasing the system.
    
    Args:
        output_dir (str): Output directory for demo images
        num_images (int): Number of demo images to create
    """
    print(f"Creating {num_images} demo images...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    for i in range(num_images):
        # Create both normal and abnormal versions
        for image_type, class_name in [("normal", "Normal"), ("abnormal", "Abnormal")]:
            image = create_sample_medical_image(
                width=256, 
                height=256, 
                image_type=image_type,
                seed=i
            )
            
            filename = f"demo_{class_name.lower()}_{i:02d}.png"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, image)
    
    print(f"✅ Demo images created in {output_dir}/")


def main():
    """
    Main function to create sample data.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Create sample medical image dataset')
    parser.add_argument('--dataset-path', default='dataset', 
                       help='Path to dataset directory (default: dataset)')
    parser.add_argument('--samples-per-class', type=int, default=50,
                       help='Number of samples per class per split (default: 50)')
    parser.add_argument('--demo-images', action='store_true',
                       help='Create demo images for showcasing')
    parser.add_argument('--demo-dir', default='demo_images',
                       help='Directory for demo images (default: demo_images)')
    
    args = parser.parse_args()
    
    # Create sample dataset
    create_sample_dataset(args.dataset_path, args.samples_per_class)
    
    # Create demo images if requested
    if args.demo_images:
        create_demo_images(args.demo_dir)
    
    print("\n🎉 Sample data generation complete!")
    print("\nNext steps:")
    print("1. Review the generated images in the dataset directory")
    print("2. Run training: python src/train.py")
    print("3. Test predictions: python src/predict.py --image path/to/image.png")
    print("4. Start web app: python app.py")


if __name__ == "__main__":
    main()


