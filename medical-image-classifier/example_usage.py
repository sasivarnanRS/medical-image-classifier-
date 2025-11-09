"""
Example Usage Script for Medical Image Classifier

This script demonstrates how to use the medical image classification system.
"""

import os
import sys
import numpy as np
import cv2

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def example_1_create_sample_data():
    """Example 1: Create sample dataset."""
    print("Example 1: Creating Sample Dataset")
    print("-" * 40)
    
    from create_sample_data import create_sample_dataset
    
    # Create a small sample dataset
    create_sample_dataset(num_samples_per_class=10)
    print("✅ Sample dataset created with 10 images per class per split")


def example_2_train_model():
    """Example 2: Train the model."""
    print("\nExample 2: Training the Model")
    print("-" * 40)
    
    try:
        from src.train import main as train_main
        print("Starting model training...")
        print("Note: This will take a few minutes...")
        
        # You can also run this directly: python src/train.py
        # train_main()  # Uncomment to actually train
        
        print("✅ Model training completed (simulated)")
        print("In real usage, run: python src/train.py")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")


def example_3_single_prediction():
    """Example 3: Single image prediction."""
    print("\nExample 3: Single Image Prediction")
    print("-" * 40)
    
    try:
        from src.predict import predict_single_image
        
        # Check if model exists
        model_path = "best_model.h5"
        if not os.path.exists(model_path):
            print("❌ Model not found. Please train a model first:")
            print("   python src/train.py")
            return
        
        # Create a test image
        test_image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        cv2.imwrite("test_image.png", test_image)
        
        # Make prediction
        predicted_class, confidence, class_name = predict_single_image(
            model_path, "test_image.png"
        )
        
        print(f"✅ Prediction: {class_name} (confidence: {confidence:.4f})")
        
        # Clean up
        os.remove("test_image.png")
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")


def example_4_batch_prediction():
    """Example 4: Batch prediction."""
    print("\nExample 4: Batch Prediction")
    print("-" * 40)
    
    try:
        from src.predict import predict_multiple_images
        
        # Check if model exists
        model_path = "best_model.h5"
        if not os.path.exists(model_path):
            print("❌ Model not found. Please train a model first:")
            print("   python src/train.py")
            return
        
        # Create test images
        test_images = []
        for i in range(3):
            img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
            filename = f"test_image_{i}.png"
            cv2.imwrite(filename, img)
            test_images.append(filename)
        
        # Make predictions
        results = predict_multiple_images(model_path, test_images)
        
        print("✅ Batch predictions:")
        for image_path, predicted_class, confidence, class_name in results:
            print(f"   {os.path.basename(image_path)}: {class_name} ({confidence:.4f})")
        
        # Clean up
        for img_path in test_images:
            os.remove(img_path)
        
    except Exception as e:
        print(f"❌ Batch prediction failed: {e}")


def example_5_web_app():
    """Example 5: Web application."""
    print("\nExample 5: Web Application")
    print("-" * 40)
    
    print("To start the web application:")
    print("1. Run: python app.py")
    print("2. Open browser: http://localhost:5000")
    print("3. Upload an image to classify")
    print("4. View results in the web interface")
    print("✅ Web app ready to use")


def example_6_custom_model():
    """Example 6: Custom model training."""
    print("\nExample 6: Custom Model Training")
    print("-" * 40)
    
    try:
        from src.model import MedicalImageCNN
        
        # Create custom model
        cnn = MedicalImageCNN()
        model = cnn.build_advanced_model()
        
        print("✅ Custom advanced model created")
        print("Model architecture:")
        print(cnn.get_model_summary())
        
    except Exception as e:
        print(f"❌ Custom model creation failed: {e}")


def example_7_data_preprocessing():
    """Example 7: Data preprocessing."""
    print("\nExample 7: Data Preprocessing")
    print("-" * 40)
    
    try:
        from src.preprocess import MedicalImagePreprocessor
        
        # Initialize preprocessor
        preprocessor = MedicalImagePreprocessor()
        
        # Create sample image
        sample_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Preprocess image
        processed = preprocessor.preprocess_image(sample_image)
        
        print(f"✅ Image preprocessed:")
        print(f"   Original shape: {sample_image.shape}")
        print(f"   Processed shape: {processed.shape}")
        print(f"   Data type: {processed.dtype}")
        print(f"   Value range: [{processed.min():.3f}, {processed.max():.3f}]")
        
    except Exception as e:
        print(f"❌ Data preprocessing failed: {e}")


def main():
    """Run all examples."""
    print("🏥 Medical Image Classifier - Usage Examples")
    print("=" * 50)
    
    examples = [
        example_1_create_sample_data,
        example_2_train_model,
        example_3_single_prediction,
        example_4_batch_prediction,
        example_5_web_app,
        example_6_custom_model,
        example_7_data_preprocessing
    ]
    
    for example_func in examples:
        try:
            example_func()
        except Exception as e:
            print(f"❌ Example failed: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 All examples completed!")
    print("\nFor more detailed usage, see:")
    print("- README.md for complete documentation")
    print("- src/train.py for training examples")
    print("- src/predict.py for prediction examples")
    print("- app.py for web application")


if __name__ == "__main__":
    main()


