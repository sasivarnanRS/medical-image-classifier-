"""
Medical Image Classification Prediction Script

This script loads a trained model and makes predictions on new medical images.
"""

import os
import sys
import cv2
import numpy as np
import argparse
from pathlib import Path

# Add the src directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import TensorFlow
try:
    import tensorflow as tf
except ImportError:
    print("Error: TensorFlow not installed. Please install it using:")
    print("pip install tensorflow")
    sys.exit(1)

from preprocess import MedicalImagePreprocessor
from model import MedicalImageCNN


class MedicalImagePredictor:
    """
    A class for making predictions on medical images using a trained CNN model.
    """
    
    def __init__(self, model_path, class_names=None):
        """
        Initialize the predictor with a trained model.
        
        Args:
            model_path (str): Path to the trained model file
            class_names (list): List of class names (optional)
        """
        self.model_path = model_path
        self.class_names = class_names or ['Normal', 'Abnormal']
        self.model = None
        self.preprocessor = MedicalImagePreprocessor()
        
        # Load the model
        self.load_model()
    
    def load_model(self):
        """
        Load the trained model.
        """
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        print(f"Loading model from {self.model_path}...")
        self.model = tf.keras.models.load_model(self.model_path)
        print("Model loaded successfully!")
    
    def preprocess_image(self, image_path):
        """
        Preprocess a single image for prediction.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Preprocessed image
        """
        # Read image using OpenCV
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess using the preprocessor
        preprocessed = self.preprocessor.preprocess_image(image)
        
        return preprocessed
    
    def predict_image(self, image_path):
        """
        Predict the class of a single image.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            tuple: (predicted_class, confidence, class_name)
        """
        # Preprocess the image
        preprocessed_image = self.preprocess_image(image_path)
        
        # Add batch dimension
        image_batch = np.expand_dims(preprocessed_image, axis=0)
        
        # Make prediction
        predictions = self.model.predict(image_batch, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        class_name = self.class_names[predicted_class]
        
        return predicted_class, confidence, class_name
    
    def predict_batch(self, image_paths):
        """
        Predict classes for multiple images.
        
        Args:
            image_paths (list): List of image file paths
            
        Returns:
            list: List of tuples (image_path, predicted_class, confidence, class_name)
        """
        results = []
        
        for image_path in image_paths:
            try:
                predicted_class, confidence, class_name = self.predict_image(image_path)
                results.append((image_path, predicted_class, confidence, class_name))
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append((image_path, None, 0.0, "Error"))
        
        return results
    
    def predict_folder(self, folder_path):
        """
        Predict classes for all images in a folder.
        
        Args:
            folder_path (str): Path to the folder containing images
            
        Returns:
            list: List of prediction results
        """
        # Supported image formats
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
        
        # Find all image files
        image_paths = []
        for file in os.listdir(folder_path):
            if file.lower().endswith(supported_formats):
                image_paths.append(os.path.join(folder_path, file))
        
        if not image_paths:
            print(f"No image files found in {folder_path}")
            return []
        
        print(f"Found {len(image_paths)} images in {folder_path}")
        return self.predict_batch(image_paths)
    
    def display_prediction(self, image_path, predicted_class, confidence, class_name):
        """
        Display prediction result with image.
        
        Args:
            image_path (str): Path to the image
            predicted_class (int): Predicted class index
            confidence (float): Prediction confidence
            class_name (str): Predicted class name
        """
        # Read and display the image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create a simple text display
        print(f"\nImage: {os.path.basename(image_path)}")
        print(f"Prediction: {class_name}")
        print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
        print("-" * 50)
    
    def save_predictions(self, results, output_file):
        """
        Save prediction results to a file.
        
        Args:
            results (list): List of prediction results
            output_file (str): Path to output file
        """
        with open(output_file, 'w') as f:
            f.write("Image Path,Predicted Class,Confidence,Class Name\n")
            for image_path, predicted_class, confidence, class_name in results:
                f.write(f"{image_path},{predicted_class},{confidence:.4f},{class_name}\n")
        
        print(f"Predictions saved to {output_file}")


def main():
    """
    Main prediction function with command line interface.
    """
    parser = argparse.ArgumentParser(description='Medical Image Classification Prediction')
    parser.add_argument('--model', type=str, default='../best_model.h5',
                       help='Path to the trained model file')
    parser.add_argument('--image', type=str, help='Path to a single image file')
    parser.add_argument('--folder', type=str, help='Path to a folder containing images')
    parser.add_argument('--output', type=str, help='Path to save prediction results')
    parser.add_argument('--class-names', nargs='+', default=['Normal', 'Abnormal'],
                       help='Class names for the model')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Please train a model first using train.py")
        return
    
    # Initialize predictor
    try:
        predictor = MedicalImagePredictor(args.model, args.class_names)
    except Exception as e:
        print(f"Error initializing predictor: {e}")
        return
    
    # Make predictions
    if args.image:
        # Single image prediction
        if not os.path.exists(args.image):
            print(f"Error: Image file not found: {args.image}")
            return
        
        print(f"Predicting image: {args.image}")
        try:
            predicted_class, confidence, class_name = predictor.predict_image(args.image)
            predictor.display_prediction(args.image, predicted_class, confidence, class_name)
        except Exception as e:
            print(f"Error predicting image: {e}")
    
    elif args.folder:
        # Folder prediction
        if not os.path.exists(args.folder):
            print(f"Error: Folder not found: {args.folder}")
            return
        
        print(f"Predicting images in folder: {args.folder}")
        results = predictor.predict_folder(args.folder)
        
        if results:
            print(f"\nPrediction Results:")
            print("=" * 60)
            for image_path, predicted_class, confidence, class_name in results:
                if predicted_class is not None:
                    print(f"{os.path.basename(image_path):<30} | {class_name:<10} | {confidence:.4f}")
                else:
                    print(f"{os.path.basename(image_path):<30} | Error")
            
            # Save results if output file specified
            if args.output:
                predictor.save_predictions(results, args.output)
    
    else:
        # Interactive mode
        print("Medical Image Classification - Interactive Mode")
        print("=" * 50)
        
        while True:
            image_path = input("\nEnter image path (or 'quit' to exit): ").strip()
            
            if image_path.lower() in ['quit', 'exit', 'q']:
                break
            
            if not os.path.exists(image_path):
                print(f"Error: File not found: {image_path}")
                continue
            
            try:
                predicted_class, confidence, class_name = predictor.predict_image(image_path)
                predictor.display_prediction(image_path, predicted_class, confidence, class_name)
            except Exception as e:
                print(f"Error predicting image: {e}")


def predict_single_image(model_path, image_path, class_names=None):
    """
    Convenience function for single image prediction.
    
    Args:
        model_path (str): Path to the trained model
        image_path (str): Path to the image
        class_names (list): List of class names
        
    Returns:
        tuple: (predicted_class, confidence, class_name)
    """
    predictor = MedicalImagePredictor(model_path, class_names)
    return predictor.predict_image(image_path)


def predict_multiple_images(model_path, image_paths, class_names=None):
    """
    Convenience function for multiple image prediction.
    
    Args:
        model_path (str): Path to the trained model
        image_paths (list): List of image paths
        class_names (list): List of class names
        
    Returns:
        list: List of prediction results
    """
    predictor = MedicalImagePredictor(model_path, class_names)
    return predictor.predict_batch(image_paths)


if __name__ == "__main__":
    main()


