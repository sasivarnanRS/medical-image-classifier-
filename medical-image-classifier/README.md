# Medical Image Classifier

A complete Python project that uses OpenCV and Convolutional Neural Networks (CNN) to classify medical images (X-rays, MRI, CT scans) into "Normal" or "Abnormal" categories.

## 🏥 Features

- **CNN-based Classification**: Deep learning model for medical image analysis
- **OpenCV Integration**: Advanced image preprocessing and manipulation
- **Web Interface**: Flask-based web application for easy image upload and classification
- **Command Line Tools**: Scripts for training, prediction, and batch processing
- **Data Augmentation**: Built-in image augmentation for improved model performance
- **Comprehensive Evaluation**: Confusion matrix, classification reports, and visualizations
- **Transfer Learning Support**: Optional MobileNetV2 integration

## 📁 Project Structure

```
medical-image-classifier/
├── dataset/
│   ├── train/
│   │   ├── Normal/          # Training images - Normal cases
│   │   └── Abnormal/        # Training images - Abnormal cases
│   └── test/
│       ├── Normal/          # Test images - Normal cases
│       └── Abnormal/        # Test images - Abnormal cases
├── src/
│   ├── preprocess.py        # Image preprocessing and data loading
│   ├── model.py            # CNN model architecture
│   ├── train.py            # Model training script
│   └── predict.py          # Prediction script
├── templates/              # Flask web app templates
├── uploads/                # Temporary upload directory
├── app.py                  # Flask web application
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd medical-image-classifier

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Organize your medical images in the following structure:

```
dataset/
├── train/
│   ├── Normal/          # Place normal medical images here
│   └── Abnormal/        # Place abnormal medical images here
└── test/
    ├── Normal/          # Place normal test images here
    └── Abnormal/        # Place abnormal test images here
```

**Supported image formats**: JPG, JPEG, PNG, BMP, TIFF, TIF

### 3. Train the Model

```bash
# Train with default settings
python src/train.py

# Train with custom parameters
python src/train.py --epochs 100 --batch-size 16
```

### 4. Make Predictions

#### Command Line Interface

```bash
# Predict a single image
python src/predict.py --image path/to/your/image.jpg

# Predict all images in a folder
python src/predict.py --folder path/to/image/folder

# Interactive mode
python src/predict.py
```

#### Web Interface

```bash
# Start the web application
python app.py

# Open your browser and go to: http://localhost:5000
```

## 🧠 Model Architecture

The CNN model includes:

- **Convolutional Layers**: 4 blocks with increasing filters (32, 64, 128, 256)
- **Batch Normalization**: For stable training
- **Max Pooling**: For dimensionality reduction
- **Dropout**: For regularization (0.25-0.5)
- **Global Average Pooling**: Instead of flattening
- **Dense Layers**: 512 → 256 → 2 (output classes)

### Advanced Features

- **Data Augmentation**: Rotation, shifting, flipping, zooming, brightness adjustment
- **Transfer Learning**: Optional MobileNetV2 integration
- **Early Stopping**: Prevents overfitting
- **Learning Rate Reduction**: Adaptive learning rate scheduling
- **Model Checkpointing**: Saves best model during training

## 📊 Training Process

The training script (`src/train.py`) provides:

1. **Data Loading**: Automatic dataset loading and preprocessing
2. **Model Building**: CNN architecture creation
3. **Training**: With callbacks for optimization
4. **Evaluation**: Comprehensive metrics and visualizations
5. **Model Saving**: Best model saved as `best_model.h5`

### Training Outputs

- `best_model.h5`: Trained model file
- `training_history.png`: Training/validation accuracy and loss plots
- `confusion_matrix.png`: Confusion matrix visualization
- `training_history.npy`: Training history data

## 🌐 Web Application

The Flask web app (`app.py`) provides:

- **Drag & Drop Interface**: Easy image upload
- **Real-time Classification**: Instant results
- **Confidence Visualization**: Visual confidence indicators
- **API Endpoint**: `/api/predict` for programmatic access
- **Health Check**: `/health` endpoint for monitoring

### Web App Features

- Responsive Bootstrap UI
- File validation and error handling
- Progress indicators
- Result visualization
- Mobile-friendly design

## 🔧 Configuration

### Model Parameters

```python
# In src/model.py
input_shape = (128, 128, 3)  # Image dimensions
num_classes = 2              # Normal/Abnormal
learning_rate = 0.001        # Adam optimizer learning rate
```

### Training Parameters

```python
# In src/train.py
epochs = 50                  # Number of training epochs
batch_size = 32             # Batch size for training
use_augmentation = True     # Enable data augmentation
```

### Web App Settings

```python
# In app.py
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}
```

## 📈 Performance Evaluation

The system provides comprehensive evaluation metrics:

- **Accuracy**: Overall classification accuracy
- **Confusion Matrix**: Detailed classification breakdown
- **Classification Report**: Precision, recall, F1-score
- **Training History**: Loss and accuracy curves
- **Confidence Scores**: Prediction confidence levels

## 🛠️ Advanced Usage

### Custom Dataset Training

```python
from src.train import train_with_custom_data

# Train with custom dataset
model, history = train_with_custom_data(
    dataset_path="path/to/your/dataset",
    model_name="my_custom_model",
    epochs=100
)
```

### Transfer Learning

```python
from src.model import create_mobilenet_model

# Create MobileNetV2-based model
model = create_mobilenet_model(
    input_shape=(128, 128, 3),
    num_classes=2
)
```

### Batch Prediction

```python
from src.predict import predict_multiple_images

# Predict multiple images
results = predict_multiple_images(
    model_path="best_model.h5",
    image_paths=["img1.jpg", "img2.jpg", "img3.jpg"]
)
```

## 🔍 API Usage

### REST API Endpoint

```bash
# Upload and classify image via API
curl -X POST -F "file=@image.jpg" http://localhost:5000/api/predict
```

### Response Format

```json
{
    "predicted_class": "Normal",
    "confidence": 0.9234,
    "confidence_percent": 92.34,
    "timestamp": "2024-01-15 10:30:45"
}
```

## 🐛 Troubleshooting

### Common Issues

1. **Model Not Found Error**
   ```bash
   # Train a model first
   python src/train.py
   ```

2. **Memory Issues**
   ```python
   # Reduce batch size in train.py
   batch_size = 16  # or smaller
   ```

3. **CUDA/GPU Issues**
   ```bash
   # Install CPU-only TensorFlow
   pip install tensorflow-cpu
   ```

4. **Image Format Issues**
   - Ensure images are in supported formats
   - Check image file integrity
   - Verify file permissions

### Performance Optimization

- **GPU Acceleration**: Install TensorFlow with GPU support
- **Batch Processing**: Use larger batch sizes if memory allows
- **Model Quantization**: Use TensorFlow Model Optimization
- **Image Resizing**: Adjust input image size based on your data

## 📋 Requirements

### System Requirements

- Python 3.8+
- 8GB+ RAM (recommended)
- 2GB+ free disk space
- Web browser (for web interface)

### Python Dependencies

See `requirements.txt` for complete list:

- TensorFlow 2.15+
- OpenCV 4.8+
- NumPy 1.24+
- Pandas 2.0+
- Matplotlib 3.7+
- Scikit-learn 1.3+
- Flask 2.3+

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## ⚠️ Disclaimer

This tool is for educational and research purposes only. It should not be used for actual medical diagnosis without proper validation and regulatory approval. Always consult with qualified medical professionals for medical decisions.

## 📞 Support

For issues and questions:

1. Check the troubleshooting section
2. Review the code documentation
3. Create an issue in the repository
4. Contact the development team

## 🎯 Future Enhancements

- [ ] Multi-class classification support
- [ ] Real-time video classification
- [ ] Model ensemble methods
- [ ] Advanced data augmentation
- [ ] Model interpretability tools
- [ ] Cloud deployment support
- [ ] Mobile app integration
- [ ] Database integration for results storage

---

**Happy Medical Image Classification! 🏥🤖**


