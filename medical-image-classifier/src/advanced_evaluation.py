"""
Advanced Evaluation Module for Medical Image Classification

This module provides comprehensive evaluation metrics including ROC/AUC curves,
precision-recall curves, and other advanced medical imaging metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_score, recall_score, f1_score, cohen_kappa_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import pandas as pd
import os
from datetime import datetime


class AdvancedEvaluator:
    """
    Advanced evaluation toolkit for medical image classification models.
    """
    
    def __init__(self, model, preprocessor, class_names=['Normal', 'Abnormal']):
        """
        Initialize the advanced evaluator.
        
        Args:
            model: Trained Keras model
            preprocessor: Image preprocessor instance
            class_names: List of class names
        """
        self.model = model
        self.preprocessor = preprocessor
        self.class_names = class_names
        self.results = {}
    
    def evaluate_model(self, test_data, test_labels, save_dir='evaluation_results'):
        """
        Perform comprehensive model evaluation.
        
        Args:
            test_data: Test dataset
            test_labels: Test labels
            save_dir: Directory to save evaluation results
            
        Returns:
            dict: Comprehensive evaluation results
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Get predictions
        predictions = self.model.predict(test_data)
        predicted_classes = np.argmax(predictions, axis=1)
        predicted_probs = predictions[:, 1]  # Probability of abnormal class
        
        # Basic metrics
        accuracy = np.mean(predicted_classes == test_labels)
        precision = precision_score(test_labels, predicted_classes, average='weighted')
        recall = recall_score(test_labels, predicted_classes, average='weighted')
        f1 = f1_score(test_labels, predicted_classes, average='weighted')
        kappa = cohen_kappa_score(test_labels, predicted_classes)
        
        # ROC/AUC metrics
        roc_auc = roc_auc_score(test_labels, predicted_probs)
        avg_precision = average_precision_score(test_labels, predicted_probs)
        
        # Store results
        self.results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'kappa': kappa,
            'roc_auc': roc_auc,
            'average_precision': avg_precision,
            'predictions': predictions,
            'predicted_classes': predicted_classes,
            'predicted_probs': predicted_probs,
            'true_labels': test_labels
        }
        
        # Generate visualizations
        self._plot_roc_curve(test_labels, predicted_probs, save_dir)
        self._plot_precision_recall_curve(test_labels, predicted_probs, save_dir)
        self._plot_confusion_matrix(test_labels, predicted_classes, save_dir)
        self._plot_classification_report(test_labels, predicted_classes, save_dir)
        self._plot_confidence_histogram(predicted_probs, test_labels, save_dir)
        self._create_summary_report(save_dir)
        
        return self.results
    
    def _plot_roc_curve(self, y_true, y_scores, save_dir):
        """Plot ROC curve and calculate AUC."""
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'roc_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        return roc_auc
    
    def _plot_precision_recall_curve(self, y_true, y_scores, save_dir):
        """Plot Precision-Recall curve."""
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        avg_precision = average_precision_score(y_true, y_scores)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR curve (AP = {avg_precision:.3f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'precision_recall_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        return avg_precision
    
    def _plot_confusion_matrix(self, y_true, y_pred, save_dir):
        """Plot confusion matrix with detailed annotations."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        return cm
    
    def _plot_classification_report(self, y_true, y_pred, save_dir):
        """Plot classification report as heatmap."""
        report = classification_report(y_true, y_pred, target_names=self.class_names, output_dict=True)
        
        # Convert to DataFrame for better visualization
        df_report = pd.DataFrame(report).iloc[:-1, :].T
        
        plt.figure(figsize=(10, 6))
        sns.heatmap(df_report, annot=True, fmt='.3f', cmap='YlOrRd')
        plt.title('Classification Report')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'classification_report.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        return report
    
    def _plot_confidence_histogram(self, predicted_probs, true_labels, save_dir):
        """Plot confidence score distributions."""
        normal_probs = predicted_probs[true_labels == 0]
        abnormal_probs = predicted_probs[true_labels == 1]
        
        plt.figure(figsize=(12, 5))
        
        # Histogram of confidence scores
        plt.subplot(1, 2, 1)
        plt.hist(normal_probs, bins=30, alpha=0.7, label='Normal', color='green')
        plt.hist(abnormal_probs, bins=30, alpha=0.7, label='Abnormal', color='red')
        plt.xlabel('Predicted Probability (Abnormal)')
        plt.ylabel('Frequency')
        plt.title('Distribution of Confidence Scores')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Box plot of confidence scores
        plt.subplot(1, 2, 2)
        data_to_plot = [normal_probs, abnormal_probs]
        plt.boxplot(data_to_plot, labels=['Normal', 'Abnormal'])
        plt.ylabel('Predicted Probability (Abnormal)')
        plt.title('Confidence Score Distribution')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'confidence_histogram.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_summary_report(self, save_dir):
        """Create a comprehensive summary report."""
        report_text = f"""
# Medical Image Classification - Evaluation Report
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Model Performance Summary

### Basic Metrics
- **Accuracy**: {self.results['accuracy']:.4f}
- **Precision**: {self.results['precision']:.4f}
- **Recall**: {self.results['recall']:.4f}
- **F1-Score**: {self.results['f1_score']:.4f}
- **Cohen's Kappa**: {self.results['kappa']:.4f}

### Advanced Metrics
- **ROC AUC**: {self.results['roc_auc']:.4f}
- **Average Precision**: {self.results['average_precision']:.4f}

### Interpretation Guidelines
- **ROC AUC > 0.9**: Excellent discrimination
- **ROC AUC 0.8-0.9**: Good discrimination
- **ROC AUC 0.7-0.8**: Fair discrimination
- **ROC AUC < 0.7**: Poor discrimination

### Medical Significance
- **Sensitivity (Recall)**: Ability to correctly identify abnormal cases
- **Specificity**: Ability to correctly identify normal cases
- **Precision**: Proportion of predicted abnormal cases that are actually abnormal

## Files Generated
- roc_curve.png: ROC curve visualization
- precision_recall_curve.png: Precision-recall curve
- confusion_matrix.png: Confusion matrix heatmap
- classification_report.png: Detailed classification metrics
- confidence_histogram.png: Confidence score distributions
- evaluation_summary.txt: This summary report

## Recommendations
1. Review confusion matrix for class-specific performance
2. Analyze confidence distributions for uncertainty assessment
3. Consider threshold adjustment based on clinical requirements
4. Validate results with domain experts
        """
        
        with open(os.path.join(save_dir, 'evaluation_summary.txt'), 'w') as f:
            f.write(report_text)
    
    def cross_validate(self, X, y, cv_folds=5):
        """
        Perform k-fold cross validation.
        
        Args:
            X: Input data
            y: Labels
            cv_folds: Number of cross-validation folds
            
        Returns:
            dict: Cross-validation results
        """
        # This is a simplified cross-validation
        # For full implementation, you'd need to retrain the model for each fold
        
        kfold = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # Note: This is a placeholder - full cross-validation would require
        # retraining the model for each fold, which is computationally expensive
        cv_results = {
            'folds': cv_folds,
            'note': 'Full cross-validation requires model retraining for each fold',
            'recommendation': 'Use train/validation/test split for model evaluation'
        }
        
        return cv_results
    
    def compare_models(self, model_results, save_dir='model_comparison'):
        """
        Compare multiple models.
        
        Args:
            model_results: Dictionary of model results
            save_dir: Directory to save comparison results
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, results in model_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results.get('accuracy', 0),
                'Precision': results.get('precision', 0),
                'Recall': results.get('recall', 0),
                'F1-Score': results.get('f1_score', 0),
                'ROC AUC': results.get('roc_auc', 0)
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # Save comparison table
        df_comparison.to_csv(os.path.join(save_dir, 'model_comparison.csv'), index=False)
        
        # Create comparison visualization
        plt.figure(figsize=(12, 8))
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']
        x = np.arange(len(metrics))
        width = 0.8 / len(model_results)
        
        for i, (model_name, _) in enumerate(model_results.items()):
            values = [df_comparison.iloc[i][metric] for metric in metrics]
            plt.bar(x + i * width, values, width, label=model_name)
        
        plt.xlabel('Metrics')
        plt.ylabel('Score')
        plt.title('Model Comparison')
        plt.xticks(x + width * (len(model_results) - 1) / 2, metrics)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        return df_comparison


class ModelEnsemble:
    """
    Model ensemble for improved predictions.
    """
    
    def __init__(self, models, weights=None):
        """
        Initialize ensemble with multiple models.
        
        Args:
            models: List of trained models
            weights: Weights for each model (None for equal weights)
        """
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
    
    def predict(self, X):
        """
        Make ensemble prediction.
        
        Args:
            X: Input data
            
        Returns:
            numpy.ndarray: Ensemble predictions
        """
        predictions = []
        
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Weighted average of predictions
        ensemble_pred = np.average(predictions, axis=0, weights=self.weights)
        
        return ensemble_pred
    
    def predict_with_uncertainty(self, X):
        """
        Predict with uncertainty estimation.
        
        Args:
            X: Input data
            
        Returns:
            tuple: (predictions, uncertainty)
        """
        predictions = []
        
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # Calculate mean and standard deviation
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        return mean_pred, std_pred
