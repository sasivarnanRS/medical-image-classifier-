"""
Database Module for Medical Image Classifier

This module provides database functionality for storing prediction history,
user data, and model results.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import hashlib
import base64


class MedicalImageDB:
    """
    Database manager for medical image classification results.
    """
    
    def __init__(self, db_path: str = 'medical_classifier.db'):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database tables."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT DEFAULT 'user',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP
                )
            ''')
            
            # Predictions table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    filename TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    confidence_percent REAL NOT NULL,
                    image_size TEXT,
                    processing_time REAL,
                    preprocessing_method TEXT DEFAULT 'basic',
                    model_version TEXT DEFAULT '1.0',
                    gradcam_available BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            # Batch predictions table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS batch_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    batch_id TEXT UNIQUE NOT NULL,
                    total_images INTEGER NOT NULL,
                    processed_images INTEGER DEFAULT 0,
                    successful_predictions INTEGER DEFAULT 0,
                    failed_predictions INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'processing',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    completed_at TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            # Model evaluations table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS model_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    dataset_name TEXT,
                    accuracy REAL,
                    precision REAL,
                    recall REAL,
                    f1_score REAL,
                    roc_auc REAL,
                    average_precision REAL,
                    evaluation_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    notes TEXT
                )
            ''')
            
            # System logs table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS system_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL,
                    user_id INTEGER,
                    ip_address TEXT,
                    user_agent TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            conn.commit()
    
    def add_user(self, username: str, email: str, password: str, role: str = 'user') -> int:
        """
        Add a new user to the database.
        
        Args:
            username: Username
            email: Email address
            password: Plain text password
            role: User role ('user', 'admin', 'researcher')
            
        Returns:
            User ID
        """
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO users (username, email, password_hash, role)
                VALUES (?, ?, ?, ?)
            ''', (username, email, password_hash, role))
            
            return cursor.lastrowid
    
    def authenticate_user(self, username: str, password: str) -> Optional[Dict]:
        """
        Authenticate a user.
        
        Args:
            username: Username
            password: Plain text password
            
        Returns:
            User data if authentication successful, None otherwise
        """
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT id, username, email, role, created_at
                FROM users
                WHERE username = ? AND password_hash = ?
            ''', (username, password_hash))
            
            result = cursor.fetchone()
            if result:
                return {
                    'id': result[0],
                    'username': result[1],
                    'email': result[2],
                    'role': result[3],
                    'created_at': result[4]
                }
            return None
    
    def add_prediction(self, user_id: int, filename: str, original_filename: str,
                      predicted_class: str, confidence: float, image_size: Tuple[int, int],
                      processing_time: float, preprocessing_method: str = 'basic',
                      model_version: str = '1.0', gradcam_available: bool = False) -> int:
        """
        Add a prediction result to the database.
        
        Args:
            user_id: User ID
            filename: Processed filename
            original_filename: Original filename
            predicted_class: Predicted class
            confidence: Confidence score
            image_size: Image dimensions
            processing_time: Processing time in seconds
            preprocessing_method: Preprocessing method used
            model_version: Model version used
            gradcam_available: Whether Grad-CAM visualization is available
            
        Returns:
            Prediction ID
        """
        file_hash = hashlib.md5(filename.encode()).hexdigest()
        image_size_str = f"{image_size[0]}x{image_size[1]}"
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO predictions 
                (user_id, filename, original_filename, file_hash, predicted_class, 
                 confidence, confidence_percent, image_size, processing_time,
                 preprocessing_method, model_version, gradcam_available)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (user_id, filename, original_filename, file_hash, predicted_class,
                  confidence, confidence * 100, image_size_str, processing_time,
                  preprocessing_method, model_version, gradcam_available))
            
            return cursor.lastrowid
    
    def get_user_predictions(self, user_id: int, limit: int = 50, offset: int = 0) -> List[Dict]:
        """
        Get prediction history for a user.
        
        Args:
            user_id: User ID
            limit: Maximum number of results
            offset: Offset for pagination
            
        Returns:
            List of prediction records
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT id, filename, original_filename, predicted_class, 
                       confidence, confidence_percent, image_size, processing_time,
                       preprocessing_method, model_version, gradcam_available, created_at
                FROM predictions
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
            ''', (user_id, limit, offset))
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'id': row[0],
                    'filename': row[1],
                    'original_filename': row[2],
                    'predicted_class': row[3],
                    'confidence': row[4],
                    'confidence_percent': row[5],
                    'image_size': row[6],
                    'processing_time': row[7],
                    'preprocessing_method': row[8],
                    'model_version': row[9],
                    'gradcam_available': bool(row[10]),
                    'created_at': row[11]
                })
            
            return results
    
    def create_batch_prediction(self, user_id: int, batch_id: str, total_images: int) -> int:
        """
        Create a new batch prediction record.
        
        Args:
            user_id: User ID
            batch_id: Unique batch identifier
            total_images: Total number of images in batch
            
        Returns:
            Batch prediction ID
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO batch_predictions (user_id, batch_id, total_images)
                VALUES (?, ?, ?)
            ''', (user_id, batch_id, total_images))
            
            return cursor.lastrowid
    
    def update_batch_prediction(self, batch_id: str, processed_images: int = None,
                              successful_predictions: int = None,
                              failed_predictions: int = None,
                              status: str = None) -> bool:
        """
        Update batch prediction progress.
        
        Args:
            batch_id: Batch identifier
            processed_images: Number of processed images
            successful_predictions: Number of successful predictions
            failed_predictions: Number of failed predictions
            status: Current status
            
        Returns:
            True if update successful
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            update_fields = []
            params = []
            
            if processed_images is not None:
                update_fields.append('processed_images = ?')
                params.append(processed_images)
            
            if successful_predictions is not None:
                update_fields.append('successful_predictions = ?')
                params.append(successful_predictions)
            
            if failed_predictions is not None:
                update_fields.append('failed_predictions = ?')
                params.append(failed_predictions)
            
            if status is not None:
                update_fields.append('status = ?')
                params.append(status)
                
                if status == 'completed':
                    update_fields.append('completed_at = ?')
                    params.append(datetime.now().isoformat())
            
            if update_fields:
                params.append(batch_id)
                cursor.execute(f'''
                    UPDATE batch_predictions 
                    SET {', '.join(update_fields)}
                    WHERE batch_id = ?
                ''', params)
                
                return cursor.rowcount > 0
            
            return False
    
    def get_batch_prediction(self, batch_id: str) -> Optional[Dict]:
        """
        Get batch prediction details.
        
        Args:
            batch_id: Batch identifier
            
        Returns:
            Batch prediction data
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT id, user_id, batch_id, total_images, processed_images,
                       successful_predictions, failed_predictions, status,
                       created_at, completed_at
                FROM batch_predictions
                WHERE batch_id = ?
            ''', (batch_id,))
            
            result = cursor.fetchone()
            if result:
                return {
                    'id': result[0],
                    'user_id': result[1],
                    'batch_id': result[2],
                    'total_images': result[3],
                    'processed_images': result[4],
                    'successful_predictions': result[5],
                    'failed_predictions': result[6],
                    'status': result[7],
                    'created_at': result[8],
                    'completed_at': result[9]
                }
            return None
    
    def add_model_evaluation(self, model_version: str, dataset_name: str,
                           accuracy: float, precision: float, recall: float,
                           f1_score: float, roc_auc: float, average_precision: float,
                           notes: str = None) -> int:
        """
        Add model evaluation results.
        
        Args:
            model_version: Model version
            dataset_name: Dataset name
            accuracy: Accuracy score
            precision: Precision score
            recall: Recall score
            f1_score: F1 score
            roc_auc: ROC AUC score
            average_precision: Average precision score
            notes: Additional notes
            
        Returns:
            Evaluation ID
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO model_evaluations 
                (model_version, dataset_name, accuracy, precision, recall, 
                 f1_score, roc_auc, average_precision, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (model_version, dataset_name, accuracy, precision, recall,
                  f1_score, roc_auc, average_precision, notes))
            
            return cursor.lastrowid
    
    def get_model_evaluations(self, model_version: str = None) -> List[Dict]:
        """
        Get model evaluation history.
        
        Args:
            model_version: Filter by model version (optional)
            
        Returns:
            List of evaluation records
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            if model_version:
                cursor.execute('''
                    SELECT id, model_version, dataset_name, accuracy, precision, 
                           recall, f1_score, roc_auc, average_precision, 
                           evaluation_date, notes
                    FROM model_evaluations
                    WHERE model_version = ?
                    ORDER BY evaluation_date DESC
                ''', (model_version,))
            else:
                cursor.execute('''
                    SELECT id, model_version, dataset_name, accuracy, precision, 
                           recall, f1_score, roc_auc, average_precision, 
                           evaluation_date, notes
                    FROM model_evaluations
                    ORDER BY evaluation_date DESC
                ''')
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'id': row[0],
                    'model_version': row[1],
                    'dataset_name': row[2],
                    'accuracy': row[3],
                    'precision': row[4],
                    'recall': row[5],
                    'f1_score': row[6],
                    'roc_auc': row[7],
                    'average_precision': row[8],
                    'evaluation_date': row[9],
                    'notes': row[10]
                })
            
            return results
    
    def log_system_event(self, level: str, message: str, user_id: int = None,
                        ip_address: str = None, user_agent: str = None) -> int:
        """
        Log a system event.
        
        Args:
            level: Log level (INFO, WARNING, ERROR, DEBUG)
            message: Log message
            user_id: User ID (optional)
            ip_address: IP address (optional)
            user_agent: User agent string (optional)
            
        Returns:
            Log entry ID
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO system_logs (level, message, user_id, ip_address, user_agent)
                VALUES (?, ?, ?, ?, ?)
            ''', (level, message, user_id, ip_address, user_agent))
            
            return cursor.lastrowid
    
    def get_system_logs(self, level: str = None, limit: int = 100) -> List[Dict]:
        """
        Get system logs.
        
        Args:
            level: Filter by log level (optional)
            limit: Maximum number of logs
            
        Returns:
            List of log entries
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            if level:
                cursor.execute('''
                    SELECT id, level, message, user_id, ip_address, user_agent, created_at
                    FROM system_logs
                    WHERE level = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                ''', (level, limit))
            else:
                cursor.execute('''
                    SELECT id, level, message, user_id, ip_address, user_agent, created_at
                    FROM system_logs
                    ORDER BY created_at DESC
                    LIMIT ?
                ''', (limit,))
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'id': row[0],
                    'level': row[1],
                    'message': row[2],
                    'user_id': row[3],
                    'ip_address': row[4],
                    'user_agent': row[5],
                    'created_at': row[6]
                })
            
            return results
    
    def get_statistics(self) -> Dict:
        """
        Get system statistics.
        
        Returns:
            Dictionary of system statistics
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            stats = {}
            
            # Total users
            cursor.execute('SELECT COUNT(*) FROM users')
            stats['total_users'] = cursor.fetchone()[0]
            
            # Total predictions
            cursor.execute('SELECT COUNT(*) FROM predictions')
            stats['total_predictions'] = cursor.fetchone()[0]
            
            # Predictions by class
            cursor.execute('''
                SELECT predicted_class, COUNT(*) 
                FROM predictions 
                GROUP BY predicted_class
            ''')
            stats['predictions_by_class'] = dict(cursor.fetchall())
            
            # Average confidence
            cursor.execute('SELECT AVG(confidence) FROM predictions')
            result = cursor.fetchone()[0]
            stats['average_confidence'] = result if result else 0
            
            # Recent predictions (last 24 hours)
            cursor.execute('''
                SELECT COUNT(*) FROM predictions 
                WHERE created_at > datetime('now', '-1 day')
            ''')
            stats['recent_predictions'] = cursor.fetchone()[0]
            
            # Model evaluations
            cursor.execute('SELECT COUNT(*) FROM model_evaluations')
            stats['total_evaluations'] = cursor.fetchone()[0]
            
            return stats
    
    def cleanup_old_data(self, days: int = 30) -> int:
        """
        Clean up old prediction data.
        
        Args:
            days: Number of days to keep data
            
        Returns:
            Number of records deleted
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Delete old predictions
            cursor.execute('''
                DELETE FROM predictions 
                WHERE created_at < datetime('now', '-{} days')
            '''.format(days))
            
            deleted_predictions = cursor.rowcount
            
            # Delete old system logs
            cursor.execute('''
                DELETE FROM system_logs 
                WHERE created_at < datetime('now', '-{} days')
            '''.format(days))
            
            deleted_logs = cursor.rowcount
            
            conn.commit()
            
            return deleted_predictions + deleted_logs
