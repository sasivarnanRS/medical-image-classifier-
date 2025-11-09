"""
Medical Image Preprocessing Module

This module handles loading, preprocessing, and preparing medical images
for training and validation in the CNN model.
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt


class MedicalImagePreprocessor:
    """
    A class to handle medical image preprocessing operations.
    """
    
    def __init__(self, image_size=(128, 128)):
        """
        Initialize the preprocessor with target image size.
        
        Args:
            image_size (tuple): Target size for resizing images (width, height)
        """
        self.image_size = image_size
        self.label_encoder = LabelEncoder()
        
    def load_images_from_folder(self, folder_path, label):
        """
        Load images from a specific folder and assign labels.
        
        Args:
            folder_path (str): Path to the folder containing images
            label (str): Label for the images in this folder
            
        Returns:
            tuple: (images, labels) as numpy arrays
        """
        images = []
        labels = []
        
        # Supported image formats
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
        
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_path} does not exist!")
            return np.array([]), np.array([])
            
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(supported_formats):
                img_path = os.path.join(folder_path, filename)
                try:
                    # Read image using OpenCV
                    img = cv2.imread(img_path)
                    if img is not None:
                        # Convert BGR to RGB (OpenCV reads in BGR format)
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        images.append(img)
                        labels.append(label)
                    else:
                        print(f"Warning: Could not read image {img_path}")
                except Exception as e:
                    print(f"Error reading image {img_path}: {e}")
                    
        return np.array(images), np.array(labels)
    
    def preprocess_image(self, image):
        """
        Preprocess a single image: resize and normalize.
        
        Args:
            image (numpy.ndarray): Input image
            
        Returns:
            numpy.ndarray: Preprocessed image
        """
        # Resize image to target size
        resized = cv2.resize(image, self.image_size)
        
        # Normalize pixel values to [0, 1]
        normalized = resized.astype(np.float32) / 255.0
        
        return normalized
    
    def preprocess_images(self, images):
        """
        Preprocess a batch of images.
        
        Args:
            images (numpy.ndarray): Array of images
            
        Returns:
            numpy.ndarray: Array of preprocessed images
        """
        preprocessed = []
        for img in images:
            preprocessed.append(self.preprocess_image(img))
        return np.array(preprocessed)
    
    def load_dataset(self, dataset_path):
        """
        Load the complete dataset from the dataset folder structure.
        
        Args:
            dataset_path (str): Path to the dataset folder
            
        Returns:
            tuple: (X_train, X_val, y_train, y_val) - training and validation data
        """
        print("Loading dataset...")
        
        # Define paths
        train_normal_path = os.path.join(dataset_path, 'train', 'Normal')
        train_abnormal_path = os.path.join(dataset_path, 'train', 'Abnormal')
        test_normal_path = os.path.join(dataset_path, 'test', 'Normal')
        test_abnormal_path = os.path.join(dataset_path, 'test', 'Abnormal')
        
        # Load training images
        print("Loading training images...")
        train_normal_imgs, train_normal_labels = self.load_images_from_folder(train_normal_path, 'Normal')
        train_abnormal_imgs, train_abnormal_labels = self.load_images_from_folder(train_abnormal_path, 'Abnormal')
        
        # Load test images
        print("Loading test images...")
        test_normal_imgs, test_normal_labels = self.load_images_from_folder(test_normal_path, 'Normal')
        test_abnormal_imgs, test_abnormal_labels = self.load_images_from_folder(test_abnormal_path, 'Abnormal')
        
        # Combine all images and labels
        all_images = []
        all_labels = []
        
        if len(train_normal_imgs) > 0:
            all_images.extend(train_normal_imgs)
            all_labels.extend(train_normal_labels)
            
        if len(train_abnormal_imgs) > 0:
            all_images.extend(train_abnormal_imgs)
            all_labels.extend(train_abnormal_labels)
            
        if len(test_normal_imgs) > 0:
            all_images.extend(test_normal_imgs)
            all_labels.extend(test_normal_labels)
            
        if len(test_abnormal_imgs) > 0:
            all_images.extend(test_abnormal_imgs)
            all_labels.extend(test_abnormal_labels)
        
        if len(all_images) == 0:
            raise ValueError("No images found in the dataset! Please check your dataset structure.")
        
        # Convert to numpy arrays
        all_images = np.array(all_images)
        all_labels = np.array(all_labels)
        
        print(f"Total images loaded: {len(all_images)}")
        print(f"Normal images: {np.sum(all_labels == 'Normal')}")
        print(f"Abnormal images: {np.sum(all_labels == 'Abnormal')}")
        
        # Preprocess images
        print("Preprocessing images...")
        all_images = self.preprocess_images(all_images)
        
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(all_labels)
        
        # Split into train and validation sets (80-20 split)
        X_train, X_val, y_train, y_val = train_test_split(
            all_images, encoded_labels, 
            test_size=0.2, 
            random_state=42, 
            stratify=encoded_labels
        )
        
        print(f"Training set: {X_train.shape[0]} images")
        print(f"Validation set: {X_val.shape[0]} images")
        
        return X_train, X_val, y_train, y_val
    
    def get_class_names(self):
        """
        Get the class names from the label encoder.
        
        Returns:
            list: List of class names
        """
        return self.label_encoder.classes_.tolist()
    
    def visualize_samples(self, images, labels, class_names, num_samples=8):
        """
        Visualize sample images from the dataset.
        
        Args:
            images (numpy.ndarray): Array of images
            labels (numpy.ndarray): Array of labels
            class_names (list): List of class names
            num_samples (int): Number of samples to display
        """
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        
        for i in range(min(num_samples, len(images))):
            axes[i].imshow(images[i])
            axes[i].set_title(f'Class: {class_names[labels[i]]}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()


def create_sample_dataset(dataset_path, num_samples_per_class=10):
    """
    Create sample images for testing purposes.
    
    Args:
        dataset_path (str): Path to the dataset folder
        num_samples_per_class (int): Number of sample images to create per class
    """
    import numpy as np
    
    print("Creating sample dataset for testing...")
    
    # Create sample images (random noise for demonstration)
    for split in ['train', 'test']:
        for class_name in ['Normal', 'Abnormal']:
            folder_path = os.path.join(dataset_path, split, class_name)
            os.makedirs(folder_path, exist_ok=True)
            
            for i in range(num_samples_per_class):
                # Create a random image
                if class_name == 'Normal':
                    # Normal images: more uniform, less contrast
                    img = np.random.randint(100, 200, (128, 128, 3), dtype=np.uint8)
                else:
                    # Abnormal images: more variation, higher contrast
                    img = np.random.randint(50, 255, (128, 128, 3), dtype=np.uint8)
                
                # Save image
                img_path = os.path.join(folder_path, f'{class_name.lower()}_{i:03d}.png')
                cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    print(f"Sample dataset created with {num_samples_per_class} images per class per split.")


if __name__ == "__main__":
    # Example usage
    dataset_path = "../dataset"
    
    # Create sample dataset if it doesn't exist
    if not os.path.exists(os.path.join(dataset_path, "train", "Normal")):
        create_sample_dataset(dataset_path)
    
    # Initialize preprocessor
    preprocessor = MedicalImagePreprocessor()
    
    # Load dataset
    X_train, X_val, y_train, y_val = preprocessor.load_dataset(dataset_path)
    
    # Get class names
    class_names = preprocessor.get_class_names()
    print(f"Class names: {class_names}")
    
    # Visualize samples
    preprocessor.visualize_samples(X_train, y_train, class_names)


