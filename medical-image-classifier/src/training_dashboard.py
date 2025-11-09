"""
Training Dashboard for Medical Image Classification

This module provides a real-time training dashboard with live monitoring,
visualization, and interactive controls for model training.
"""

import os
import json
import time
import threading
from datetime import datetime
from typing import Dict, List, Optional, Callable
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import tensorflow as tf
from tensorflow.keras.callbacks import Callback
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc


class TrainingMonitor(Callback):
    """
    Real-time training monitor callback.
    """
    
    def __init__(self, dashboard=None, update_interval=1):
        """
        Initialize training monitor.
        
        Args:
            dashboard: Dashboard instance for updates
            update_interval: Update interval in seconds
        """
        super().__init__()
        self.dashboard = dashboard
        self.update_interval = update_interval
        self.start_time = None
        self.epoch_times = []
        self.loss_history = []
        self.accuracy_history = []
        self.val_loss_history = []
        self.val_accuracy_history = []
        self.learning_rates = []
        
    def on_train_begin(self, logs=None):
        """Called at the beginning of training."""
        self.start_time = time.time()
        if self.dashboard:
            self.dashboard.update_status("Training started")
    
    def on_epoch_begin(self, epoch, logs=None):
        """Called at the beginning of each epoch."""
        self.epoch_start_time = time.time()
    
    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        epoch_time = time.time() - self.epoch_start_time
        self.epoch_times.append(epoch_time)
        
        # Store metrics
        if 'loss' in logs:
            self.loss_history.append(logs['loss'])
        if 'accuracy' in logs:
            self.accuracy_history.append(logs['accuracy'])
        if 'val_loss' in logs:
            self.val_loss_history.append(logs['val_loss'])
        if 'val_accuracy' in logs:
            self.val_accuracy_history.append(logs['val_accuracy'])
        
        # Update dashboard
        if self.dashboard:
            self.dashboard.update_epoch_data(epoch, logs)
    
    def on_train_end(self, logs=None):
        """Called at the end of training."""
        total_time = time.time() - self.start_time
        if self.dashboard:
            self.dashboard.update_status(f"Training completed in {total_time:.2f} seconds")


class TrainingDashboard:
    """
    Real-time training dashboard with live monitoring.
    """
    
    def __init__(self, title="Medical Image Classification Training"):
        """
        Initialize the training dashboard.
        
        Args:
            title: Dashboard title
        """
        self.title = title
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry("1200x800")
        
        # Training data
        self.training_data = {
            'epochs': [],
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'learning_rate': []
        }
        
        # Setup dashboard
        self.setup_ui()
        self.setup_plots()
        
        # Animation
        self.ani = None
        self.is_training = False
    
    def setup_ui(self):
        """Setup the user interface."""
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Training Controls", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Training parameters
        ttk.Label(control_frame, text="Epochs:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.epochs_var = tk.StringVar(value="50")
        epochs_entry = ttk.Entry(control_frame, textvariable=self.epochs_var, width=10)
        epochs_entry.grid(row=0, column=1, padx=(0, 20))
        
        ttk.Label(control_frame, text="Batch Size:").grid(row=0, column=2, sticky=tk.W, padx=(0, 5))
        self.batch_size_var = tk.StringVar(value="32")
        batch_size_entry = ttk.Entry(control_frame, textvariable=self.batch_size_var, width=10)
        batch_size_entry.grid(row=0, column=3, padx=(0, 20))
        
        ttk.Label(control_frame, text="Learning Rate:").grid(row=0, column=4, sticky=tk.W, padx=(0, 5))
        self.lr_var = tk.StringVar(value="0.001")
        lr_entry = ttk.Entry(control_frame, textvariable=self.lr_var, width=10)
        lr_entry.grid(row=0, column=5, padx=(0, 20))
        
        # Buttons
        self.start_button = ttk.Button(control_frame, text="Start Training", command=self.start_training)
        self.start_button.grid(row=0, column=6, padx=(0, 10))
        
        self.stop_button = ttk.Button(control_frame, text="Stop Training", command=self.stop_training, state=tk.DISABLED)
        self.stop_button.grid(row=0, column=7, padx=(0, 10))
        
        self.save_button = ttk.Button(control_frame, text="Save Model", command=self.save_model)
        self.save_button.grid(row=0, column=8)
        
        # Status frame
        status_frame = ttk.LabelFrame(main_frame, text="Training Status", padding=10)
        status_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.status_label = ttk.Label(status_frame, text="Ready to start training")
        self.status_label.pack(anchor=tk.W)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(status_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=(5, 0))
        
        # Metrics frame
        metrics_frame = ttk.LabelFrame(main_frame, text="Current Metrics", padding=10)
        metrics_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Create metrics labels
        metrics_grid = ttk.Frame(metrics_frame)
        metrics_grid.pack(fill=tk.X)
        
        self.metrics_labels = {}
        metrics = ['Loss', 'Accuracy', 'Val Loss', 'Val Accuracy', 'Learning Rate']
        
        for i, metric in enumerate(metrics):
            ttk.Label(metrics_grid, text=f"{metric}:").grid(row=0, column=i*2, sticky=tk.W, padx=(0, 5))
            self.metrics_labels[metric.lower().replace(' ', '_')] = ttk.Label(metrics_grid, text="N/A")
            self.metrics_labels[metric.lower().replace(' ', '_')].grid(row=0, column=i*2+1, sticky=tk.W, padx=(0, 20))
    
    def setup_plots(self):
        """Setup the plotting area."""
        # Create notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        # Loss/Accuracy tab
        loss_frame = ttk.Frame(notebook)
        notebook.add(loss_frame, text="Loss & Accuracy")
        
        self.loss_fig, (self.loss_ax, self.acc_ax) = plt.subplots(2, 1, figsize=(10, 6))
        self.loss_canvas = FigureCanvasTkAgg(self.loss_fig, loss_frame)
        self.loss_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Learning rate tab
        lr_frame = ttk.Frame(notebook)
        notebook.add(lr_frame, text="Learning Rate")
        
        self.lr_fig, self.lr_ax = plt.subplots(figsize=(10, 4))
        self.lr_canvas = FigureCanvasTkAgg(self.lr_fig, lr_frame)
        self.lr_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Confusion matrix tab
        cm_frame = ttk.Frame(notebook)
        notebook.add(cm_frame, text="Confusion Matrix")
        
        self.cm_fig, self.cm_ax = plt.subplots(figsize=(8, 6))
        self.cm_canvas = FigureCanvasTkAgg(self.cm_fig, cm_frame)
        self.cm_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initialize plots
        self.initialize_plots()
    
    def initialize_plots(self):
        """Initialize plot configurations."""
        # Loss plot
        self.loss_ax.set_title('Training and Validation Loss')
        self.loss_ax.set_xlabel('Epoch')
        self.loss_ax.set_ylabel('Loss')
        self.loss_ax.grid(True, alpha=0.3)
        
        # Accuracy plot
        self.acc_ax.set_title('Training and Validation Accuracy')
        self.acc_ax.set_xlabel('Epoch')
        self.acc_ax.set_ylabel('Accuracy')
        self.acc_ax.grid(True, alpha=0.3)
        
        # Learning rate plot
        self.lr_ax.set_title('Learning Rate Schedule')
        self.lr_ax.set_xlabel('Epoch')
        self.lr_ax.set_ylabel('Learning Rate')
        self.lr_ax.grid(True, alpha=0.3)
        
        # Confusion matrix
        self.cm_ax.set_title('Confusion Matrix')
        self.cm_ax.set_xlabel('Predicted')
        self.cm_ax.set_ylabel('Actual')
        
        plt.tight_layout()
    
    def start_training(self):
        """Start training process."""
        if self.is_training:
            return
        
        self.is_training = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        
        # Reset data
        self.training_data = {
            'epochs': [],
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'learning_rate': []
        }
        
        # Start training in separate thread
        training_thread = threading.Thread(target=self.run_training)
        training_thread.daemon = True
        training_thread.start()
        
        # Start animation
        self.start_animation()
    
    def run_training(self):
        """Run the actual training process."""
        try:
            # This would be replaced with actual training code
            epochs = int(self.epochs_var.get())
            batch_size = int(self.batch_size_var.get())
            learning_rate = float(self.lr_var.get())
            
            # Simulate training (replace with actual model training)
            for epoch in range(epochs):
                if not self.is_training:
                    break
                
                # Simulate metrics
                loss = 1.0 - (epoch / epochs) * 0.8 + np.random.normal(0, 0.05)
                accuracy = (epoch / epochs) * 0.9 + np.random.normal(0, 0.02)
                val_loss = loss + np.random.normal(0, 0.1)
                val_accuracy = accuracy - np.random.normal(0, 0.05)
                
                # Update data
                self.training_data['epochs'].append(epoch + 1)
                self.training_data['loss'].append(max(0, loss))
                self.training_data['accuracy'].append(min(1, max(0, accuracy)))
                self.training_data['val_loss'].append(max(0, val_loss))
                self.training_data['val_accuracy'].append(min(1, max(0, val_accuracy)))
                self.training_data['learning_rate'].append(learning_rate * (0.9 ** (epoch // 10)))
                
                # Update progress
                progress = ((epoch + 1) / epochs) * 100
                self.progress_var.set(progress)
                
                time.sleep(0.5)  # Simulate training time
            
            self.update_status("Training completed successfully")
            
        except Exception as e:
            self.update_status(f"Training failed: {str(e)}")
        finally:
            self.is_training = False
            self.start_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)
    
    def stop_training(self):
        """Stop training process."""
        self.is_training = False
        self.update_status("Training stopped by user")
    
    def start_animation(self):
        """Start the plot animation."""
        if self.ani:
            self.ani.event_source.stop()
        
        self.ani = animation.FuncAnimation(
            self.loss_fig, self.update_plots, interval=1000, blit=False
        )
    
    def update_plots(self, frame):
        """Update all plots with current data."""
        if not self.training_data['epochs']:
            return
        
        epochs = self.training_data['epochs']
        
        # Clear and update loss plot
        self.loss_ax.clear()
        self.loss_ax.plot(epochs, self.training_data['loss'], 'b-', label='Training Loss')
        if self.training_data['val_loss']:
            self.loss_ax.plot(epochs, self.training_data['val_loss'], 'r-', label='Validation Loss')
        self.loss_ax.set_title('Training and Validation Loss')
        self.loss_ax.set_xlabel('Epoch')
        self.loss_ax.set_ylabel('Loss')
        self.loss_ax.legend()
        self.loss_ax.grid(True, alpha=0.3)
        
        # Clear and update accuracy plot
        self.acc_ax.clear()
        self.acc_ax.plot(epochs, self.training_data['accuracy'], 'b-', label='Training Accuracy')
        if self.training_data['val_accuracy']:
            self.acc_ax.plot(epochs, self.training_data['val_accuracy'], 'r-', label='Validation Accuracy')
        self.acc_ax.set_title('Training and Validation Accuracy')
        self.acc_ax.set_xlabel('Epoch')
        self.acc_ax.set_ylabel('Accuracy')
        self.acc_ax.legend()
        self.acc_ax.grid(True, alpha=0.3)
        
        # Clear and update learning rate plot
        self.lr_ax.clear()
        self.lr_ax.plot(epochs, self.training_data['learning_rate'], 'g-', label='Learning Rate')
        self.lr_ax.set_title('Learning Rate Schedule')
        self.lr_ax.set_xlabel('Epoch')
        self.lr_ax.set_ylabel('Learning Rate')
        self.lr_ax.legend()
        self.lr_ax.grid(True, alpha=0.3)
        
        # Update confusion matrix (placeholder)
        self.cm_ax.clear()
        # This would be updated with actual confusion matrix data
        
        plt.tight_layout()
        self.loss_canvas.draw()
        self.lr_canvas.draw()
        self.cm_canvas.draw()
    
    def update_epoch_data(self, epoch, logs):
        """Update data from training callback."""
        self.training_data['epochs'].append(epoch + 1)
        
        if 'loss' in logs:
            self.training_data['loss'].append(logs['loss'])
        if 'accuracy' in logs:
            self.training_data['accuracy'].append(logs['accuracy'])
        if 'val_loss' in logs:
            self.training_data['val_loss'].append(logs['val_loss'])
        if 'val_accuracy' in logs:
            self.training_data['val_accuracy'].append(logs['val_accuracy'])
        if 'lr' in logs:
            self.training_data['learning_rate'].append(logs['lr'])
        
        # Update metrics labels
        self.update_metrics_display(logs)
    
    def update_metrics_display(self, logs):
        """Update the metrics display."""
        for key, label in self.metrics_labels.items():
            if key in logs:
                label.config(text=f"{logs[key]:.4f}")
    
    def update_status(self, message):
        """Update status message."""
        self.status_label.config(text=message)
    
    def save_model(self):
        """Save the trained model."""
        if not self.training_data['epochs']:
            messagebox.showwarning("Warning", "No training data to save")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".h5",
            filetypes=[("H5 files", "*.h5"), ("All files", "*.*")]
        )
        
        if filename:
            # This would save the actual model
            messagebox.showinfo("Success", f"Model saved to {filename}")
    
    def run(self):
        """Run the dashboard."""
        self.root.mainloop()


class WebTrainingDashboard:
    """
    Web-based training dashboard using Dash.
    """
    
    def __init__(self):
        """Initialize the web dashboard."""
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        self.training_data = {
            'epochs': [],
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
        self.setup_layout()
        self.setup_callbacks()
    
    def setup_layout(self):
        """Setup the dashboard layout."""
        self.app.layout = dbc.Container([
            dbc.Row([
                dbc.Col([
                    html.H1("Medical Image Classification Training Dashboard", 
                           className="text-center mb-4"),
                ])
            ]),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Training Controls"),
                        dbc.CardBody([
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Epochs:"),
                                    dbc.Input(id="epochs-input", type="number", value=50)
                                ], width=3),
                                dbc.Col([
                                    dbc.Label("Batch Size:"),
                                    dbc.Input(id="batch-size-input", type="number", value=32)
                                ], width=3),
                                dbc.Col([
                                    dbc.Label("Learning Rate:"),
                                    dbc.Input(id="lr-input", type="number", value=0.001, step=0.0001)
                                ], width=3),
                                dbc.Col([
                                    dbc.Label(""),
                                    dbc.Button("Start Training", id="start-button", color="primary", className="mt-2")
                                ], width=3)
                            ])
                        ])
                    ])
                ])
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Training Progress"),
                        dbc.CardBody([
                            dbc.Progress(id="progress-bar", value=0, className="mb-2"),
                            html.Div(id="status-text", children="Ready to start training")
                        ])
                    ])
                ])
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dcc.Graph(id="loss-accuracy-plot")
                ], width=6),
                dbc.Col([
                    dcc.Graph(id="confusion-matrix-plot")
                ], width=6)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dcc.Graph(id="learning-rate-plot")
                ], width=12)
            ]),
            
            # Auto-refresh interval
            dcc.Interval(
                id='interval-component',
                interval=1000,  # Update every second
                n_intervals=0
            )
        ])
    
    def setup_callbacks(self):
        """Setup dashboard callbacks."""
        
        @self.app.callback(
            [Output('loss-accuracy-plot', 'figure'),
             Output('learning-rate-plot', 'figure'),
             Output('confusion-matrix-plot', 'figure'),
             Output('progress-bar', 'value'),
             Output('status-text', 'children')],
            [Input('interval-component', 'n_intervals'),
             Input('start-button', 'n_clicks')]
        )
        def update_dashboard(n_intervals, start_clicks):
            # Create loss and accuracy plot
            loss_acc_fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Training and Validation Loss', 'Training and Validation Accuracy'),
                vertical_spacing=0.1
            )
            
            if self.training_data['epochs']:
                epochs = self.training_data['epochs']
                
                # Loss plot
                loss_acc_fig.add_trace(
                    go.Scatter(x=epochs, y=self.training_data['loss'], 
                              mode='lines', name='Training Loss', line=dict(color='blue')),
                    row=1, col=1
                )
                
                if self.training_data['val_loss']:
                    loss_acc_fig.add_trace(
                        go.Scatter(x=epochs, y=self.training_data['val_loss'], 
                                  mode='lines', name='Validation Loss', line=dict(color='red')),
                        row=1, col=1
                    )
                
                # Accuracy plot
                loss_acc_fig.add_trace(
                    go.Scatter(x=epochs, y=self.training_data['accuracy'], 
                              mode='lines', name='Training Accuracy', line=dict(color='blue')),
                    row=2, col=1
                )
                
                if self.training_data['val_accuracy']:
                    loss_acc_fig.add_trace(
                        go.Scatter(x=epochs, y=self.training_data['val_accuracy'], 
                                  mode='lines', name='Validation Accuracy', line=dict(color='red')),
                        row=2, col=1
                    )
            
            loss_acc_fig.update_layout(height=600, showlegend=True)
            
            # Learning rate plot
            lr_fig = go.Figure()
            if self.training_data['epochs'] and self.training_data.get('learning_rate'):
                lr_fig.add_trace(go.Scatter(
                    x=self.training_data['epochs'],
                    y=self.training_data['learning_rate'],
                    mode='lines',
                    name='Learning Rate'
                ))
            lr_fig.update_layout(title='Learning Rate Schedule', height=300)
            
            # Confusion matrix plot (placeholder)
            cm_fig = go.Figure()
            cm_fig.add_trace(go.Heatmap(
                z=[[1, 0], [0, 1]],
                x=['Normal', 'Abnormal'],
                y=['Normal', 'Abnormal'],
                colorscale='Blues'
            ))
            cm_fig.update_layout(title='Confusion Matrix', height=300)
            
            # Progress and status
            progress = 0
            status = "Ready to start training"
            
            if self.training_data['epochs']:
                max_epochs = 50  # This would come from training parameters
                current_epoch = len(self.training_data['epochs'])
                progress = (current_epoch / max_epochs) * 100
                status = f"Training epoch {current_epoch}/{max_epochs}"
            
            return loss_acc_fig, lr_fig, cm_fig, progress, status
    
    def run(self, debug=True, port=8050):
        """Run the web dashboard."""
        self.app.run_server(debug=debug, port=port)


# Example usage
if __name__ == "__main__":
    # Tkinter dashboard
    dashboard = TrainingDashboard()
    dashboard.run()
    
    # Or web dashboard
    # web_dashboard = WebTrainingDashboard()
    # web_dashboard.run()
