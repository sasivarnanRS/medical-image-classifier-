"""
Medical Image Classification Training Script

This script trains a CNN model for medical image classification
and provides comprehensive evaluation and visualization.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

# Add the src directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocess import MedicalImagePreprocessor, create_sample_dataset
from model import MedicalImageCNN, create_mobilenet_model


def plot_training_history(history):
    """
    Plot training and validation accuracy and loss.
    
    Args:
        history: Training history from model.fit()
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    Plot confusion matrix.
    
    Args:
        y_true (numpy.ndarray): True labels
        y_pred (numpy.ndarray): Predicted labels
        class_names (list): List of class names
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()


def evaluate_model(model, X_test, y_test, class_names):
    """
    Evaluate the model and generate comprehensive reports.
    
    Args:
        model: Trained CNN model
        X_test (numpy.ndarray): Test images
        y_test (numpy.ndarray): Test labels
        class_names (list): List of class names
    """
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    
    # Get predictions
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Calculate accuracy
    accuracy = np.mean(y_pred == y_test)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, class_names)
    
    return y_pred, y_pred_proba


def main():
    """
    Main training function.
    """
    print("Medical Image Classification Training")
    print("="*50)
    
    # Configuration
    dataset_path = "../dataset"
    model_save_path = "../best_model.h5"
    epochs = 50
    batch_size = 32
    use_advanced_model = True  # Set to False for basic model
    use_mobilenet = False  # Set to True for transfer learning
    
    # Create sample dataset if it doesn't exist
    if not os.path.exists(os.path.join(dataset_path, "train", "Normal")):
        print("Creating sample dataset...")
        create_sample_dataset(dataset_path, num_samples_per_class=50)
    
    # Initialize preprocessor
    print("\nInitializing preprocessor...")
    preprocessor = MedicalImagePreprocessor()
    
    # Load dataset
    print("\nLoading dataset...")
    X_train, X_val, y_train, y_val = preprocessor.load_dataset(dataset_path)
    
    # Get class names
    class_names = preprocessor.get_class_names()
    print(f"Class names: {class_names}")
    
    # Visualize sample images
    print("\nVisualizing sample images...")
    preprocessor.visualize_samples(X_train, y_train, class_names)
    
    # Initialize model
    print("\nInitializing CNN model...")
    if use_mobilenet:
        print("Using MobileNetV2 for transfer learning...")
        model = create_mobilenet_model()
        cnn = MedicalImageCNN()
        cnn.model = model
    else:
        cnn = MedicalImageCNN()
        if use_advanced_model:
            print("Building advanced CNN model...")
            cnn.build_advanced_model()
        else:
            print("Building basic CNN model...")
            cnn.build_model()
    
    # Print model summary
    print("\nModel Architecture:")
    print(cnn.get_model_summary())
    
    # Train the model
    print(f"\nStarting training for {epochs} epochs...")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    
    history = cnn.train(
        X_train, y_train, X_val, y_val,
        epochs=epochs,
        batch_size=batch_size,
        use_augmentation=True
    )
    
    # Plot training history
    print("\nPlotting training history...")
    plot_training_history(history)
    
    # Evaluate the model
    print("\nEvaluating model...")
    y_pred, y_pred_proba = evaluate_model(cnn.model, X_val, y_val, class_names)
    
    # Save the model
    print(f"\nSaving model to {model_save_path}...")
    cnn.save_model(model_save_path)
    
    # Save training history
    print("\nSaving training history...")
    np.save('../training_history.npy', history.history)
    
    # Print final results
    print("\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"Best validation loss: {min(history.history['val_loss']):.4f}")
    print(f"Model saved to: {model_save_path}")
    print("Training history saved to: training_history.npy")
    print("Confusion matrix saved to: confusion_matrix.png")
    print("Training plots saved to: training_history.png")
    
    # Test single prediction
    print("\nTesting single prediction...")
    test_image = X_val[0]
    predicted_class, confidence = cnn.predict_single(test_image)
    print(f"Test image prediction: {class_names[predicted_class]} (confidence: {confidence:.4f})")


def train_with_custom_data(dataset_path, model_name="custom_model", epochs=30):
    """
    Train model with custom dataset.
    
    Args:
        dataset_path (str): Path to custom dataset
        model_name (str): Name for the saved model
        epochs (int): Number of training epochs
    """
    print(f"Training with custom dataset: {dataset_path}")
    
    # Initialize preprocessor
    preprocessor = MedicalImagePreprocessor()
    
    # Load dataset
    X_train, X_val, y_train, y_val = preprocessor.load_dataset(dataset_path)
    class_names = preprocessor.get_class_names()
    
    # Initialize and build model
    cnn = MedicalImageCNN()
    cnn.build_advanced_model()
    
    # Train model
    history = cnn.train(X_train, y_train, X_val, y_val, epochs=epochs)
    
    # Evaluate model
    evaluate_model(cnn.model, X_val, y_val, class_names)
    
    # Save model
    model_path = f"../{model_name}.h5"
    cnn.save_model(model_path)
    
    return cnn, history


if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Run main training
    main()


