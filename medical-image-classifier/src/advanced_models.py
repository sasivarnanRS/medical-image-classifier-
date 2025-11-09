"""
Advanced Model Architectures for Medical Image Classification

This module provides advanced CNN architectures including ensemble models,
transfer learning with pre-trained backbones, and attention mechanisms.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, applications
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
from typing import List, Dict, Tuple, Optional
import os


class AttentionBlock(layers.Layer):
    """
    Convolutional Block Attention Module (CBAM) implementation.
    """
    
    def __init__(self, channels, reduction=16, **kwargs):
        super(AttentionBlock, self).__init__(**kwargs)
        self.channels = channels
        self.reduction = reduction
        
        # Channel attention
        self.channel_attention = tf.keras.Sequential([
            layers.GlobalAveragePooling2D(),
            layers.Dense(channels // reduction, activation='relu'),
            layers.Dense(channels, activation='sigmoid')
        ])
        
        # Spatial attention
        self.spatial_attention = tf.keras.Sequential([
            layers.Conv2D(1, 7, padding='same', activation='sigmoid')
        ])
    
    def call(self, inputs, training=None):
        # Channel attention
        channel_att = self.channel_attention(inputs)
        channel_att = tf.expand_dims(tf.expand_dims(channel_att, 1), 1)
        x = inputs * channel_att
        
        # Spatial attention
        spatial_att = self.spatial_attention(x)
        x = x * spatial_att
        
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'channels': self.channels,
            'reduction': self.reduction
        })
        return config


class SEBlock(layers.Layer):
    """
    Squeeze-and-Excitation Block implementation.
    """
    
    def __init__(self, channels, reduction=16, **kwargs):
        super(SEBlock, self).__init__(**kwargs)
        self.channels = channels
        self.reduction = reduction
        
        self.squeeze = layers.GlobalAveragePooling2D()
        self.excitation = tf.keras.Sequential([
            layers.Dense(channels // reduction, activation='relu'),
            layers.Dense(channels, activation='sigmoid')
        ])
    
    def call(self, inputs, training=None):
        x = self.squeeze(inputs)
        x = self.excitation(x)
        x = tf.expand_dims(tf.expand_dims(x, 1), 1)
        return inputs * x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'channels': self.channels,
            'reduction': self.reduction
        })
        return config


class AdvancedMedicalCNN:
    """
    Advanced CNN architectures for medical image classification.
    """
    
    def __init__(self, input_shape=(128, 128, 3), num_classes=2):
        """
        Initialize the advanced CNN builder.
        
        Args:
            input_shape: Input image shape
            num_classes: Number of output classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
    
    def create_attention_cnn(self, use_cbam=True, use_se=True) -> Model:
        """
        Create CNN with attention mechanisms.
        
        Args:
            use_cbam: Whether to use CBAM attention
            use_se: Whether to use SE blocks
            
        Returns:
            Keras model with attention mechanisms
        """
        inputs = layers.Input(shape=self.input_shape)
        
        # Initial convolution
        x = layers.Conv2D(32, 3, padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        
        # Block 1
        x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        if use_se:
            x = SEBlock(32)(x)
        if use_cbam:
            x = AttentionBlock(32)(x)
        
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)
        
        # Block 2
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        if use_se:
            x = SEBlock(64)(x)
        if use_cbam:
            x = AttentionBlock(64)(x)
        
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)
        
        # Block 3
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        if use_se:
            x = SEBlock(128)(x)
        if use_cbam:
            x = AttentionBlock(128)(x)
        
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)
        
        # Block 4
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        if use_se:
            x = SEBlock(256)(x)
        if use_cbam:
            x = AttentionBlock(256)(x)
        
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        
        # Dense layers
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs, name='AttentionCNN')
        return model
    
    def create_transfer_learning_model(self, backbone='resnet50', 
                                     freeze_backbone=True, 
                                     custom_top=True) -> Model:
        """
        Create transfer learning model with pre-trained backbone.
        
        Args:
            backbone: Pre-trained model name ('resnet50', 'densenet121', 'efficientnetb0')
            freeze_backbone: Whether to freeze backbone weights
            custom_top: Whether to use custom classification head
            
        Returns:
            Transfer learning model
        """
        # Select backbone
        if backbone == 'resnet50':
            base_model = applications.ResNet50(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
        elif backbone == 'densenet121':
            base_model = applications.DenseNet121(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
        elif backbone == 'efficientnetb0':
            base_model = applications.EfficientNetB0(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
        elif backbone == 'mobilenetv2':
            base_model = applications.MobileNetV2(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Freeze backbone if requested
        if freeze_backbone:
            base_model.trainable = False
        else:
            # Fine-tune last few layers
            for layer in base_model.layers[:-20]:
                layer.trainable = False
        
        inputs = layers.Input(shape=self.input_shape)
        x = base_model(inputs, training=False)
        
        if custom_top:
            # Custom classification head
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dropout(0.5)(x)
            x = layers.Dense(512, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.5)(x)
            x = layers.Dense(256, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.3)(x)
        else:
            # Simple global pooling
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dropout(0.5)(x)
        
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs, name=f'TransferLearning_{backbone}')
        return model
    
    def create_deep_cnn(self, depth=6) -> Model:
        """
        Create deep CNN with configurable depth.
        
        Args:
            depth: Number of convolutional blocks
            
        Returns:
            Deep CNN model
        """
        inputs = layers.Input(shape=self.input_shape)
        x = inputs
        
        # Progressive feature extraction
        filters = [32, 64, 128, 256, 512, 512]
        
        for i in range(depth):
            # Convolutional block
            x = layers.Conv2D(filters[i], 3, padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Conv2D(filters[i], 3, padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x)
            
            # Add SE block every 2 layers
            if i % 2 == 1:
                x = SEBlock(filters[i])(x)
            
            # Pooling and dropout
            if i < depth - 1:  # No pooling after last block
                x = layers.MaxPooling2D(2)(x)
                x = layers.Dropout(0.25)(x)
        
        # Global pooling and dense layers
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(1024, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs, name=f'DeepCNN_depth_{depth}')
        return model


class ModelEnsemble:
    """
    Advanced model ensemble for improved predictions.
    """
    
    def __init__(self, models: List[Model], weights: Optional[List[float]] = None):
        """
        Initialize model ensemble.
        
        Args:
            models: List of trained models
            weights: Weights for each model (None for equal weights)
        """
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.num_models = len(models)
        
        # Validate weights
        if len(self.weights) != self.num_models:
            raise ValueError("Number of weights must match number of models")
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make ensemble prediction.
        
        Args:
            X: Input data
            
        Returns:
            Ensemble predictions
        """
        predictions = []
        
        for model in self.models:
            pred = model.predict(X, verbose=0)
            predictions.append(pred)
        
        # Weighted average
        ensemble_pred = np.average(predictions, axis=0, weights=self.weights)
        
        return ensemble_pred
    
    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with uncertainty estimation.
        
        Args:
            X: Input data
            
        Returns:
            Tuple of (mean_predictions, uncertainty)
        """
        predictions = []
        
        for model in self.models:
            pred = model.predict(X, verbose=0)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # Calculate mean and standard deviation
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        # Calculate uncertainty as coefficient of variation
        uncertainty = std_pred / (mean_pred + 1e-8)
        
        return mean_pred, uncertainty
    
    def predict_with_confidence_intervals(self, X: np.ndarray, 
                                        confidence_level: float = 0.95) -> Dict:
        """
        Predict with confidence intervals.
        
        Args:
            X: Input data
            confidence_level: Confidence level (e.g., 0.95 for 95% CI)
            
        Returns:
            Dictionary with predictions and confidence intervals
        """
        predictions = []
        
        for model in self.models:
            pred = model.predict(X, verbose=0)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # Calculate statistics
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        # Calculate confidence intervals
        alpha = 1 - confidence_level
        z_score = 1.96  # For 95% confidence interval
        
        lower_bound = mean_pred - z_score * std_pred
        upper_bound = mean_pred + z_score * std_pred
        
        return {
            'predictions': mean_pred,
            'std': std_pred,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'confidence_level': confidence_level
        }
    
    def get_model_agreement(self, X: np.ndarray, threshold: float = 0.1) -> np.ndarray:
        """
        Calculate agreement between models.
        
        Args:
            X: Input data
            threshold: Agreement threshold
            
        Returns:
            Agreement scores (0-1, where 1 is perfect agreement)
        """
        predictions = []
        
        for model in self.models:
            pred = model.predict(X, verbose=0)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # Calculate pairwise agreement
        agreement_scores = []
        
        for i in range(len(X)):
            sample_predictions = predictions[:, i, :]
            
            # Calculate pairwise distances
            distances = []
            for j in range(self.num_models):
                for k in range(j + 1, self.num_models):
                    dist = np.linalg.norm(sample_predictions[j] - sample_predictions[k])
                    distances.append(dist)
            
            # Agreement score (lower distance = higher agreement)
            avg_distance = np.mean(distances)
            agreement = np.exp(-avg_distance / threshold)
            agreement_scores.append(agreement)
        
        return np.array(agreement_scores)
    
    def save_ensemble(self, filepath: str):
        """
        Save ensemble to file.
        
        Args:
            filepath: Path to save ensemble
        """
        ensemble_data = {
            'weights': self.weights,
            'num_models': self.num_models
        }
        
        # Save ensemble metadata
        import json
        with open(f"{filepath}_ensemble.json", 'w') as f:
            json.dump(ensemble_data, f)
        
        # Save individual models
        for i, model in enumerate(self.models):
            model.save(f"{filepath}_model_{i}.h5")
    
    @classmethod
    def load_ensemble(cls, filepath: str):
        """
        Load ensemble from file.
        
        Args:
            filepath: Path to ensemble files
            
        Returns:
            Loaded ModelEnsemble instance
        """
        import json
        
        # Load ensemble metadata
        with open(f"{filepath}_ensemble.json", 'r') as f:
            ensemble_data = json.load(f)
        
        # Load individual models
        models = []
        for i in range(ensemble_data['num_models']):
            model = tf.keras.models.load_model(
                f"{filepath}_model_{i}.h5",
                custom_objects={
                    'AttentionBlock': AttentionBlock,
                    'SEBlock': SEBlock
                }
            )
            models.append(model)
        
        return cls(models, ensemble_data['weights'])


class ModelTrainer:
    """
    Advanced model training with multiple architectures.
    """
    
    def __init__(self, input_shape=(128, 128, 3), num_classes=2):
        """
        Initialize model trainer.
        
        Args:
            input_shape: Input image shape
            num_classes: Number of output classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.cnn_builder = AdvancedMedicalCNN(input_shape, num_classes)
    
    def train_ensemble(self, train_data, val_data, 
                      architectures: List[str] = None,
                      epochs: int = 50,
                      batch_size: int = 32,
                      learning_rate: float = 0.001,
                      save_dir: str = 'ensemble_models') -> ModelEnsemble:
        """
        Train ensemble of different architectures.
        
        Args:
            train_data: Training data generator
            val_data: Validation data generator
            architectures: List of architectures to train
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            save_dir: Directory to save models
            
        Returns:
            Trained ModelEnsemble
        """
        if architectures is None:
            architectures = ['attention_cnn', 'resnet50', 'densenet121']
        
        os.makedirs(save_dir, exist_ok=True)
        
        models = []
        weights = []
        
        for arch in architectures:
            print(f"\nTraining {arch}...")
            
            # Create model
            if arch == 'attention_cnn':
                model = self.cnn_builder.create_attention_cnn()
            elif arch in ['resnet50', 'densenet121', 'efficientnetb0', 'mobilenetv2']:
                model = self.cnn_builder.create_transfer_learning_model(arch)
            elif arch == 'deep_cnn':
                model = self.cnn_builder.create_deep_cnn()
            else:
                raise ValueError(f"Unknown architecture: {arch}")
            
            # Compile model
            model.compile(
                optimizer=Adam(learning_rate=learning_rate),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Callbacks
            callbacks = [
                EarlyStopping(patience=10, restore_best_weights=True),
                ReduceLROnPlateau(factor=0.5, patience=5),
                ModelCheckpoint(
                    f"{save_dir}/best_{arch}.h5",
                    save_best_only=True,
                    monitor='val_accuracy'
                )
            ]
            
            # Train model
            history = model.fit(
                train_data,
                validation_data=val_data,
                epochs=epochs,
                callbacks=callbacks,
                verbose=1
            )
            
            # Load best model
            best_model = tf.keras.models.load_model(
                f"{save_dir}/best_{arch}.h5",
                custom_objects={
                    'AttentionBlock': AttentionBlock,
                    'SEBlock': SEBlock
                }
            )
            
            models.append(best_model)
            
            # Calculate weight based on validation accuracy
            val_acc = max(history.history['val_accuracy'])
            weights.append(val_acc)
            
            print(f"{arch} completed. Best validation accuracy: {val_acc:.4f}")
        
        # Normalize weights
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        
        # Create ensemble
        ensemble = ModelEnsemble(models, weights)
        
        # Save ensemble
        ensemble.save(f"{save_dir}/ensemble")
        
        print(f"\nEnsemble training completed!")
        print(f"Model weights: {weights}")
        
        return ensemble
