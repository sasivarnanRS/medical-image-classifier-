"""
System Test Script for Medical Image Classifier

This script tests the complete system to ensure everything works correctly.
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def test_imports():
    """Test if all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import tensorflow as tf
        print("✅ TensorFlow imported successfully")
    except ImportError as e:
        print(f"❌ TensorFlow import failed: {e}")
        return False
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        from src.preprocess import MedicalImagePreprocessor
        print("✅ Preprocessing module imported successfully")
    except ImportError as e:
        print(f"❌ Preprocessing module import failed: {e}")
        return False
    
    try:
        from src.model import MedicalImageCNN
        print("✅ Model module imported successfully")
    except ImportError as e:
        print(f"❌ Model module import failed: {e}")
        return False
    
    return True


def test_directory_structure():
    """Test if the directory structure is correct."""
    print("\nTesting directory structure...")
    
    required_dirs = [
        "dataset/train/Normal",
        "dataset/train/Abnormal", 
        "dataset/test/Normal",
        "dataset/test/Abnormal",
        "src"
    ]
    
    all_exist = True
    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"✅ {directory} exists")
        else:
            print(f"❌ {directory} missing")
            all_exist = False
    
    return all_exist


def test_sample_data_creation():
    """Test sample data creation."""
    print("\nTesting sample data creation...")
    
    try:
        from create_sample_data import create_sample_medical_image
        
        # Test normal image creation
        normal_img = create_sample_medical_image(128, 128, "normal", seed=42)
        if normal_img.shape == (128, 128, 3):
            print("✅ Normal sample image created successfully")
        else:
            print(f"❌ Normal sample image has wrong shape: {normal_img.shape}")
            return False
        
        # Test abnormal image creation
        abnormal_img = create_sample_medical_image(128, 128, "abnormal", seed=42)
        if abnormal_img.shape == (128, 128, 3):
            print("✅ Abnormal sample image created successfully")
        else:
            print(f"❌ Abnormal sample image has wrong shape: {abnormal_img.shape}")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Sample data creation failed: {e}")
        return False


def test_preprocessing():
    """Test the preprocessing module."""
    print("\nTesting preprocessing module...")
    
    try:
        from src.preprocess import MedicalImagePreprocessor
        
        # Create a test image
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Initialize preprocessor
        preprocessor = MedicalImagePreprocessor()
        
        # Test image preprocessing
        processed = preprocessor.preprocess_image(test_image)
        
        if processed.shape == (128, 128, 3) and processed.dtype == np.float32:
            print("✅ Image preprocessing works correctly")
        else:
            print(f"❌ Image preprocessing failed. Shape: {processed.shape}, Type: {processed.dtype}")
            return False
        
        # Test batch preprocessing
        test_images = np.random.randint(0, 255, (5, 100, 100, 3), dtype=np.uint8)
        processed_batch = preprocessor.preprocess_images(test_images)
        
        if processed_batch.shape == (5, 128, 128, 3):
            print("✅ Batch preprocessing works correctly")
        else:
            print(f"❌ Batch preprocessing failed. Shape: {processed_batch.shape}")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Preprocessing test failed: {e}")
        return False


def test_model_creation():
    """Test model creation and compilation."""
    print("\nTesting model creation...")
    
    try:
        from src.model import MedicalImageCNN
        
        # Create model
        cnn = MedicalImageCNN()
        model = cnn.build_model()
        
        if model is not None:
            print("✅ Model created successfully")
        else:
            print("❌ Model creation failed")
            return False
        
        # Test model summary
        try:
            summary = cnn.get_model_summary()
            print("✅ Model summary generated successfully")
        except Exception as e:
            print(f"❌ Model summary failed: {e}")
            return False
        
        # Test prediction on dummy data
        dummy_data = np.random.random((1, 128, 128, 3))
        predictions = cnn.predict(dummy_data)
        
        if predictions.shape == (1, 2):
            print("✅ Model prediction works correctly")
        else:
            print(f"❌ Model prediction failed. Shape: {predictions.shape}")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False


def test_prediction_module():
    """Test the prediction module."""
    print("\nTesting prediction module...")
    
    try:
        from src.predict import MedicalImagePredictor
        
        # Create a dummy model file for testing
        from src.model import MedicalImageCNN
        cnn = MedicalImageCNN()
        model = cnn.build_model()
        model.save("test_model.h5")
        
        # Test predictor initialization
        predictor = MedicalImagePredictor("test_model.h5")
        
        if predictor.model is not None:
            print("✅ Predictor initialized successfully")
        else:
            print("❌ Predictor initialization failed")
            return False
        
        # Test single image prediction
        test_image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        cv2.imwrite("test_image.png", test_image)
        
        try:
            predicted_class, confidence, class_name = predictor.predict_image("test_image.png")
            print(f"✅ Single image prediction works: {class_name} (confidence: {confidence:.4f})")
        except Exception as e:
            print(f"❌ Single image prediction failed: {e}")
            return False
        
        # Clean up test files
        os.remove("test_model.h5")
        os.remove("test_image.png")
        
        return True
        
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")
        return False


def test_flask_app():
    """Test Flask app components."""
    print("\nTesting Flask app components...")
    
    try:
        from flask import Flask
        print("✅ Flask imported successfully")
    except ImportError as e:
        print(f"❌ Flask import failed: {e}")
        return False
    
    try:
        # Test if app.py can be imported
        import app
        print("✅ Flask app module imported successfully")
    except Exception as e:
        print(f"❌ Flask app import failed: {e}")
        return False
    
    return True


def run_comprehensive_test():
    """Run all tests."""
    print("🧪 Medical Image Classifier - System Test")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Directory Structure", test_directory_structure),
        ("Sample Data Creation", test_sample_data_creation),
        ("Preprocessing Module", test_preprocessing),
        ("Model Creation", test_model_creation),
        ("Prediction Module", test_prediction_module),
        ("Flask App", test_flask_app)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:<25} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("\nNext steps:")
        print("1. Create sample data: python create_sample_data.py")
        print("2. Train model: python src/train.py")
        print("3. Test prediction: python src/predict.py --image path/to/image.png")
        print("4. Start web app: python app.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total


if __name__ == "__main__":
    success = run_comprehensive_test()
    sys.exit(0 if success else 1)


