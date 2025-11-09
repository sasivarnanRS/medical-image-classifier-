"""
Medical Image Classification CNN Model

This module defines the Convolutional Neural Network architecture
for classifying medical images as Normal or Abnormal.
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, 
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np


class MedicalImageCNN:
    """
    A CNN model for medical image classification.
    """
    
    def __init__(self, input_shape=(128, 128, 3), num_classes=2):
        """
        Initialize the CNN model.
        
        Args:
            input_shape (tuple): Input image shape (height, width, channels)
            num_classes (int): Number of output classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self):
        """
        Build the CNN model architecture.
        
        Returns:
            tensorflow.keras.Model: Compiled CNN model
        """
        model = Sequential([
            # First Convolutional Block
            Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            # Fourth Convolutional Block
            Conv2D(256, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            # Global Average Pooling instead of Flatten to reduce parameters
            GlobalAveragePooling2D(),
            
            # Dense layers
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile the model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def build_advanced_model(self):
        """
        Build an advanced CNN model with more layers and regularization.
        
        Returns:
            tensorflow.keras.Model: Compiled advanced CNN model
        """
        model = Sequential([
            # First Convolutional Block
            Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            BatchNormalization(),
            Conv2D(32, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Fourth Convolutional Block
            Conv2D(256, (3, 3), activation='relu'),
            BatchNormalization(),
            Conv2D(256, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Global Average Pooling
            GlobalAveragePooling2D(),
            
            # Dense layers
            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile the model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def get_callbacks(self, model_save_path='best_model.h5'):
        """
        Get training callbacks for the model.
        
        Args:
            model_save_path (str): Path to save the best model
            
        Returns:
            list: List of callbacks
        """
        callbacks = [
            # Save the best model
            ModelCheckpoint(
                model_save_path,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            
            # Early stopping to prevent overfitting
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        return callbacks
    
    def get_data_augmentation(self):
        """
        Get data augmentation configuration.
        
        Returns:
            tensorflow.keras.preprocessing.image.ImageDataGenerator: Data generator with augmentation
        """
        return ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
    
    def train(self, X_train, y_train, X_val, y_val, 
              epochs=50, batch_size=32, use_augmentation=True):
        """
        Train the CNN model.
        
        Args:
            X_train (numpy.ndarray): Training images
            y_train (numpy.ndarray): Training labels
            X_val (numpy.ndarray): Validation images
            y_val (numpy.ndarray): Validation labels
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            use_augmentation (bool): Whether to use data augmentation
            
        Returns:
            tensorflow.keras.callbacks.History: Training history
        """
        if self.model is None:
            self.build_model()
        
        # Get callbacks
        callbacks = self.get_callbacks()
        
        # Prepare data
        if use_augmentation:
            # Use data augmentation for training
            train_datagen = self.get_data_augmentation()
            train_generator = train_datagen.flow(X_train, y_train, batch_size=batch_size)
            
            # No augmentation for validation
            val_datagen = ImageDataGenerator()
            val_generator = val_datagen.flow(X_val, y_val, batch_size=batch_size)
            
            # Train with generators
            history = self.model.fit(
                train_generator,
                steps_per_epoch=len(X_train) // batch_size,
                epochs=epochs,
                validation_data=val_generator,
                validation_steps=len(X_val) // batch_size,
                callbacks=callbacks,
                verbose=1
            )
        else:
            # Train without augmentation
            history = self.model.fit(
                X_train, y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=1
            )
        
        return history
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.
        
        Args:
            X_test (numpy.ndarray): Test images
            y_test (numpy.ndarray): Test labels
            
        Returns:
            tuple: (loss, accuracy)
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        return self.model.evaluate(X_test, y_test, verbose=1)
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X (numpy.ndarray): Input images
            
        Returns:
            numpy.ndarray: Prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        return self.model.predict(X)
    
    def predict_single(self, image):
        """
        Predict a single image.
        
        Args:
            image (numpy.ndarray): Single image
            
        Returns:
            tuple: (predicted_class, confidence)
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        # Add batch dimension
        image_batch = np.expand_dims(image, axis=0)
        
        # Make prediction
        predictions = self.model.predict(image_batch)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        return predicted_class, confidence
    
    def save_model(self, filepath):
        """
        Save the trained model.
        
        Args:
            filepath (str): Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a trained model.
        
        Args:
            filepath (str): Path to the saved model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def get_model_summary(self):
        """
        Get model architecture summary.
        
        Returns:
            str: Model summary
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        return self.model.summary()


def create_mobilenet_model(input_shape=(128, 128, 3), num_classes=2):
    """
    Create a MobileNetV2-based model for transfer learning.
    
    Args:
        input_shape (tuple): Input image shape
        num_classes (int): Number of output classes
        
    Returns:
        tensorflow.keras.Model: Compiled MobileNetV2 model
    """
    # Load pre-trained MobileNetV2
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Add custom classification head
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


if __name__ == "__main__":
    # Example usage
    print("Creating CNN model...")
    
    # Initialize model
    cnn = MedicalImageCNN()
    
    # Build model
    model = cnn.build_model()
    
    # Print model summary
    print("\nModel Architecture:")
    print(cnn.get_model_summary())
    
    # Create sample data for testing
    print("\nCreating sample data...")
    X_sample = np.random.random((10, 128, 128, 3))
    y_sample = np.random.randint(0, 2, 10)
    
    # Test prediction
    print("\nTesting prediction...")
    predictions = cnn.predict(X_sample)
    print(f"Predictions shape: {predictions.shape}")
    print(f"Sample predictions: {predictions[:3]}")


