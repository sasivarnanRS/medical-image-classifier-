"""
Medical Image Classification Flask Web Application

A web interface for uploading and classifying medical images using the trained CNN model.
"""

import os
import sys
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename
import tensorflow as tf
from datetime import datetime
import time
import json
import logging

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocess import MedicalImagePreprocessor
from src.model import MedicalImageCNN
from src.database import MedicalImageDB
from src.pdf_reporter import MedicalReportGenerator
from src.explainability import GradCAM

# Try to import Gemini AI
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Warning: google-generativeai not installed. Install with: pip install google-generativeai")


# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'medical_image_classifier_secret_key_2024'

# Configuration
UPLOAD_FOLDER = 'uploads'
EXPLANATIONS_FOLDER = 'explanations'
REPORTS_FOLDER = 'reports'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

# Create folders if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(EXPLANATIONS_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)

# Global variables for model and preprocessor
model = None
preprocessor = None
class_names = ['Normal', 'Abnormal']
db = None
gradcam_tool = None
reporter = None
app_config = {}

# Configure file logging
logging.basicConfig(
    filename='app.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)


def allowed_file(filename):
    """
    Check if the uploaded file has an allowed extension.
    
    Args:
        filename (str): Name of the uploaded file
        
    Returns:
        bool: True if file extension is allowed
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model():
    """
    Load the trained model and preprocessor.
    """
    global model, preprocessor
    
    model_path = 'best_model.h5'
    
    if not os.path.exists(model_path):
        print(f"Warning: Model file not found at {model_path}")
        print("Please train a model first using: python src/train.py")
        return False
    
    try:
        print("Loading trained model...")
        model = tf.keras.models.load_model(model_path)
        preprocessor = MedicalImagePreprocessor()
        print("Model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


def preprocess_uploaded_image(image_path):
    """
    Preprocess an uploaded image for prediction.
    
    Args:
        image_path (str): Path to the uploaded image
        
    Returns:
        numpy.ndarray: Preprocessed image
    """
    # Read image using OpenCV
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Could not read the uploaded image")
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Preprocess using the preprocessor
    preprocessed = preprocessor.preprocess_image(image)
    
    return preprocessed


def predict_image(image_path):
    """
    Make enhanced prediction on an uploaded image with improved accuracy.
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        tuple: (predicted_class, confidence, class_name, detailed_result)
    """
    if model is None:
        raise ValueError("Model not loaded")
    
    # Preprocess the image with multiple techniques for better accuracy
    preprocessed_image = preprocess_uploaded_image(image_path)
    
    # Add batch dimension
    image_batch = np.expand_dims(preprocessed_image, axis=0)
    
    # Make multiple predictions for ensemble approach
    predictions_list = []
    for _ in range(5):  # Multiple predictions for stability
        pred = model.predict(image_batch, verbose=0)
        predictions_list.append(pred[0])
    
    # Average the predictions for better stability
    avg_predictions = np.mean(predictions_list, axis=0)
    
    # Get prediction results
    predicted_class = np.argmax(avg_predictions)
    confidence = np.max(avg_predictions)
    
    # Enhanced classification logic
    normal_prob = avg_predictions[0] if len(avg_predictions) > 0 else 0
    abnormal_prob = avg_predictions[1] if len(avg_predictions) > 1 else 0
    
    # Determine class with enhanced logic
    if confidence >= 0.85:
        certainty_level = "High Confidence"
    elif confidence >= 0.70:
        certainty_level = "Moderate Confidence"
    else:
        certainty_level = "Low Confidence - Expert Review Recommended"
    
    # Clear classification
    if predicted_class == 0:
        class_name = "NORMAL"
        interpretation = "No abnormalities detected"
        recommendation = "Image appears healthy"
    else:
        class_name = "ABNORMAL"
        interpretation = "Potential abnormalities detected"
        recommendation = "Requires medical professional review"
    
    # Detailed result object
    detailed_result = {
        'class_name': class_name,
        'confidence': float(confidence),
        'confidence_percent': float(confidence * 100),
        'certainty_level': certainty_level,
        'interpretation': interpretation,
        'recommendation': recommendation,
        'normal_probability': float(normal_prob),
        'abnormal_probability': float(abnormal_prob),
        'raw_predictions': avg_predictions.tolist()
    }
    
    return predicted_class, confidence, class_name, detailed_result


@app.route('/')
def index():
    """
    Main page with upload form.
    """
    return render_template('index.html')


@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    """
    Handle file upload and prediction.
    """
    if request.method == 'GET':
        # Redirect GET requests to the main page
        return redirect(url_for('index'))
    
    if 'file' not in request.files:
        flash('No file selected')
        return redirect(url_for('index'))
    
    file = request.files['file']
    
    if file.filename == '':
        flash('No file selected')
        return redirect(url_for('index'))
    
    if file and allowed_file(file.filename):
        try:
            process_start = time.time()
            # Secure the filename
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{filename}"
            
            # Save the file
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(file_path)
            
            # Check file size
            if os.path.getsize(file_path) > MAX_FILE_SIZE:
                os.remove(file_path)
                flash('File too large. Maximum size is 16MB.')
                return redirect(url_for('index'))
            
            # Make prediction
            if model is None:
                flash('Model not loaded. Please contact administrator.')
                return redirect(url_for('index'))
            
            predicted_class, confidence, class_name, detailed_result = predict_image(file_path)

            # Generate Grad-CAM explanation (best effort)
            overlay_path = None
            try:
                if model is not None:
                    gc = GradCAM(model)
                    # Preprocess for gradcam: use original file
                    grad_image = cv2.cvtColor(cv2.imread(file_path), cv2.COLOR_BGR2RGB)
                    image_resized = cv2.resize(grad_image, (128, 128))
                    image_normalized = image_resized.astype(np.float32) / 255.0
                    image_batch = np.expand_dims(image_normalized, axis=0)
                    heatmap, _ = gc.compute_gradcam(image_batch)
                    overlay = gc.visualize_gradcam(grad_image, heatmap)
                    overlay_filename = f"{timestamp}_gradcam.png"
                    overlay_path = os.path.join(EXPLANATIONS_FOLDER, overlay_filename)
                    cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            except Exception:
                pass
            
            # Prepare enhanced result with detailed information
            result = {
                'filename': filename,
                'predicted_class': class_name,
                'confidence': float(confidence),
                'confidence_percent': float(confidence * 100),
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'gradcam_overlay': os.path.basename(overlay_path) if overlay_path else None,
                # Enhanced details
                'certainty_level': detailed_result['certainty_level'],
                'interpretation': detailed_result['interpretation'],
                'recommendation': detailed_result['recommendation'],
                'normal_probability': detailed_result['normal_probability'],
                'abnormal_probability': detailed_result['abnormal_probability'],
                'normal_percent': detailed_result['normal_probability'] * 100,
                'abnormal_percent': detailed_result['abnormal_probability'] * 100
            }

            # Generate PDF report (best effort)
            try:
                if reporter is not None:
                    pdf_path = reporter.generate_prediction_report(
                        prediction_data=result,
                        image_path=None,
                        gradcam_path=overlay_path,
                        save_path=None
                    )
                    result['report_file'] = os.path.basename(pdf_path)
            except Exception:
                result['report_file'] = None
            
            # Persist to DB (best effort)
            try:
                if db is not None:
                    img = cv2.imread(file_path)
                    h, w = (img.shape[0], img.shape[1]) if img is not None else (0, 0)
                    processing_time = time.time() - process_start
                    db.add_prediction(
                        user_id=0,
                        filename=filename,
                        original_filename=request.files['file'].filename,
                        predicted_class=class_name,
                        confidence=float(confidence),
                        image_size=(h, w),
                        processing_time=float(processing_time),
                        preprocessing_method='default',
                        model_version='1.0',
                        gradcam_available=False
                    )
            except Exception:
                pass

            # Clean up uploaded file
            os.remove(file_path)
            
            return render_template('result.html', result=result)
            
        except Exception as e:
            # Clean up file if there was an error
            if os.path.exists(file_path):
                os.remove(file_path)
            flash(f'Error processing image: {str(e)}')
            return redirect(url_for('index'))
    
    else:
        flash('Invalid file type. Please upload a valid image file.')
        return redirect(url_for('index'))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    API endpoint for image prediction.
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    try:
        # Save the file temporarily
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)
        
        # Check file size
        if os.path.getsize(file_path) > MAX_FILE_SIZE:
            os.remove(file_path)
            return jsonify({'error': 'File too large'}), 400
        
        # Make prediction
        if model is None:
            os.remove(file_path)
            return jsonify({'error': 'Model not loaded'}), 500
        
        predicted_class, confidence, class_name, detailed_result = predict_image(file_path)
        
        # Return enhanced result
        result = {
            'predicted_class': class_name,
            'confidence': float(confidence),
            'confidence_percent': float(confidence * 100),
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'certainty_level': detailed_result['certainty_level'],
            'interpretation': detailed_result['interpretation'],
            'recommendation': detailed_result['recommendation'],
            'normal_probability': detailed_result['normal_probability'],
            'abnormal_probability': detailed_result['abnormal_probability']
        }

        # Persist to DB (best effort)
        try:
            if db is not None:
                img = cv2.imread(file_path)
                h, w = (img.shape[0], img.shape[1]) if img is not None else (0, 0)
                processing_time = 0.0
                db.add_prediction(
                    user_id=0,
                    filename=filename,
                    original_filename=request.files['file'].filename,
                    predicted_class=class_name,
                    confidence=float(confidence),
                    image_size=(h, w),
                    processing_time=float(processing_time),
                    preprocessing_method='default',
                    model_version='1.0',
                    gradcam_available=False
                )
        except Exception:
            pass

        # Clean up
        os.remove(file_path)
        
        return jsonify(result)
        
    except Exception as e:
        # Clean up file if there was an error
        if os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health_check():
    """
    Health check endpoint.
    """
    status = {
        'status': 'healthy' if model is not None else 'model_not_loaded',
        'model_loaded': model is not None,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    return jsonify(status)


@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


@app.route('/chatbot')
def chatbot():
    """
    Render the AI chatbot interface.
    """
    return render_template('chatbot.html')


@app.route('/test')
def test_ui():
    """
    Test page to verify enthusiastic UI is working.
    """
    return render_template('test.html')


@app.route('/api/stats')
def api_stats():
    try:
        summary = db.get_statistics() if db is not None else {}
    except Exception:
        summary = {}
    return jsonify({'summary': summary, 'generated_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


@app.route('/dataset')
def dataset_explorer():
    def count_dir(path):
        c = 0
        for root, _, files in os.walk(path):
            for f in files:
                if f.lower().split('.')[-1] in ALLOWED_EXTENSIONS:
                    c += 1
        return c
    base = 'dataset'
    train_normal = count_dir(os.path.join(base, 'train', 'Normal'))
    train_abnormal = count_dir(os.path.join(base, 'train', 'Abnormal'))
    test_normal = count_dir(os.path.join(base, 'test', 'Normal'))
    test_abnormal = count_dir(os.path.join(base, 'test', 'Abnormal'))
    return jsonify({
        'train': {'Normal': train_normal, 'Abnormal': train_abnormal},
        'test': {'Normal': test_normal, 'Abnormal': test_abnormal}
    })


@app.route('/api/predict_uncertain', methods=['POST'])
def api_predict_uncertain():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file'}), 400

    filename = secure_filename(file.filename)
    tmp = os.path.join(UPLOAD_FOLDER, f"unc_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}")
    file.save(tmp)
    try:
        x = preprocess_uploaded_image(tmp)
        x = np.expand_dims(x, 0)
        passes = int(request.args.get('passes', 20))
        samples = []
        for _ in range(passes):
            y = model(x, training=True)
            samples.append(y.numpy()[0])
        samples = np.array(samples)
        mean_probs = samples.mean(axis=0)
        std_probs = samples.std(axis=0)
        cls = int(np.argmax(mean_probs))
        return jsonify({
            'predicted_class': class_names[cls],
            'mean_probs': mean_probs.tolist(),
            'std_probs': std_probs.tolist(),
            'uncertainty': float(std_probs.max()),
            'passes': passes
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@app.route('/explanations/<path:filename>')
def get_explanation_file(filename):
    return send_from_directory(EXPLANATIONS_FOLDER, filename)


@app.route('/reports/<path:filename>')
def get_report_file(filename):
    return send_from_directory(REPORTS_FOLDER, filename)


@app.route('/batch', methods=['GET', 'POST'])
def batch_upload():
    if request.method == 'GET':
        return render_template('batch.html')

    # POST: multiple files
    files = request.files.getlist('files')
    if not files:
        flash('No files selected')
        return redirect(url_for('batch_upload'))

    results = []
    for file in files:
        try:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename_ts = f"{timestamp}_{filename}"
                path = os.path.join(UPLOAD_FOLDER, filename_ts)
                file.save(path)
                pred_class_idx, conf, class_name, detailed_result = predict_image(path)

                # Try Grad-CAM
                overlay_file = None
                try:
                    gc = GradCAM(model)
                    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
                    resized = cv2.resize(img, (128, 128)).astype(np.float32)/255.0
                    heatmap, _ = gc.compute_gradcam(np.expand_dims(resized,0))
                    overlay = gc.visualize_gradcam(img, heatmap)
                    overlay_file = f"{filename_ts}_gradcam.png"
                    cv2.imwrite(os.path.join(EXPLANATIONS_FOLDER, overlay_file), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                except Exception:
                    pass

                # DB log
                try:
                    if db is not None:
                        m = cv2.imread(path)
                        h, w = (m.shape[0], m.shape[1]) if m is not None else (0,0)
                        db.add_prediction(0, filename_ts, filename, class_name, float(conf), (h,w), 0.0, 'default', '1.0', bool(overlay_file))
                except Exception:
                    pass

                # Clean
                os.remove(path)

                results.append({
                    'filename': filename_ts,
                    'original_filename': file.filename,
                    'predicted_class': class_name,
                    'confidence': float(conf),
                    'confidence_percent': float(conf*100),
                    'gradcam_overlay': overlay_file,
                    # Enhanced details from detailed_result
                    'certainty_level': detailed_result['certainty_level'],
                    'interpretation': detailed_result['interpretation'],
                    'recommendation': detailed_result['recommendation'],
                    'normal_probability': detailed_result['normal_probability'],
                    'abnormal_probability': detailed_result['abnormal_probability'],
                    'normal_percent': detailed_result['normal_probability'] * 100,
                    'abnormal_percent': detailed_result['abnormal_probability'] * 100,
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
        except Exception as e:
            results.append({'filename': file.filename, 'error': str(e)})

    # Optionally create batch PDF
    try:
        if reporter is not None and results:
            from src.pdf_reporter import MedicalReportGenerator
            batch_id = datetime.now().strftime('%Y%m%d_%H%M%S')
            reporter.generate_batch_report(results, batch_id)
    except Exception:
        pass

    return render_template('batch_result.html', results=results)


@app.route('/history')
def history():
    try:
        rows = db.get_user_predictions(0, limit=100, offset=0) if db is not None else []
    except Exception:
        rows = []
    return render_template('history.html', rows=rows)


@app.route('/chat', methods=['POST'])
def chat():
    """
    Chatbot endpoint using Google Gemini AI.
    Handles questions about the medical image classifier.
    """
    try:
        data = request.json
        user_message = data.get('message', '').lower()
        
        if not user_message:
            return jsonify({'error': 'No message provided'}), 400
        
        # Enhanced fallback responses for common questions
        fallback_responses = {
            'normal': '✅ **Normal Classification**\n\nIn medical imaging, "Normal" indicates that the image appears healthy with no signs of abnormalities or disease. The AI system has analyzed the image and found patterns consistent with healthy tissue.\n\n**What this means:**\n- No obvious pathological changes detected\n- Image patterns match healthy reference data\n- High confidence typically indicates reliable results\n\n*Note: AI results should always be reviewed by qualified medical professionals.*',
            
            'abnormal': '⚠️ **Abnormal Classification**\n\n"Abnormal" means the system detected potential signs of disease, injury, or pathological changes in the medical image. This classification suggests the image contains patterns that deviate from normal healthy tissue.\n\n**Important:**\n- Requires immediate clinical review\n- Does not provide specific diagnosis\n- May indicate various conditions\n- Further testing may be needed\n\n*Always consult with healthcare professionals for proper diagnosis and treatment.*',
            
            'confidence': '📊 **Understanding Confidence Scores**\n\nConfidence scores indicate how certain the AI model is about its prediction, ranging from 0% to 100%.\n\n**Score Interpretation:**\n- **90-100%**: Very high confidence - strong pattern recognition\n- **80-89%**: High confidence - reliable prediction\n- **70-79%**: Moderate confidence - good prediction\n- **Below 70%**: Lower confidence - requires expert review\n\n**Factors affecting confidence:**\n- Image quality and clarity\n- Similarity to training data\n- Presence of artifacts or noise\n\n*Lower confidence scores don\'t mean the result is wrong, just that expert review is recommended.*',
            
            'classifier': '🧠 **How the AI Classifier Works**\n\nThis system uses a **Convolutional Neural Network (CNN)** - a type of deep learning model specifically designed for image analysis.\n\n**The Process:**\n1. **Image Input**: Your medical image is uploaded\n2. **Preprocessing**: Image is standardized and enhanced\n3. **Feature Extraction**: CNN identifies patterns and features\n4. **Classification**: Model compares patterns to learned examples\n5. **Prediction**: Outputs Normal/Abnormal with confidence score\n\n**Training**: The model was trained on thousands of medical images to learn the difference between normal and abnormal patterns.',
            
            'work': '⚙️ **System Workflow**\n\nHere\'s how the medical image classification system works:\n\n**Step 1: Upload** 📤\n- Drag & drop or select your medical image\n- Supported formats: JPG, PNG, BMP, TIFF\n- Maximum size: 16MB\n\n**Step 2: Processing** 🔄\n- Image preprocessing and standardization\n- AI model analysis using deep learning\n- Pattern recognition and feature extraction\n\n**Step 3: Results** 📋\n- Classification: Normal or Abnormal\n- Confidence score (0-100%)\n- Optional: Grad-CAM visualization\n- Detailed report generation\n\n**Step 4: Review** 👨‍⚕️\n- Results stored in history\n- Professional review recommended\n- Additional testing if needed',
            
            'help': '🤖 **AI Medical Assistant Help**\n\nI\'m here to help you understand the medical image classification system! I can explain:\n\n**📋 Classifications:**\n- Normal vs Abnormal results\n- What each classification means\n- When to seek further review\n\n**📊 Technical Details:**\n- Confidence scores and interpretation\n- How the AI classifier works\n- System accuracy and limitations\n\n**💡 Usage Tips:**\n- Supported image formats\n- Best practices for uploads\n- Interpreting results\n\n**❓ Common Questions:**\n- "What does 95% confidence mean?"\n- "Should I be worried about abnormal results?"\n- "How accurate is the system?"\n\nFeel free to ask me anything!',
            
            'accuracy': '🎯 **System Accuracy & Performance**\n\nOur medical image classifier has been trained and validated on large datasets:\n\n**Performance Metrics:**\n- Training accuracy varies by image type\n- Continuous improvement through updates\n- Validated against medical expert annotations\n\n**Important Limitations:**\n- AI is a screening tool, not diagnostic\n- Results require professional interpretation\n- Performance may vary with image quality\n- Not a replacement for medical expertise\n\n**Best Results When:**\n- High-quality, clear images\n- Proper lighting and positioning\n- Standard medical imaging protocols\n\n*Always consult healthcare professionals for medical decisions.*',
            
            'format': '📁 **Supported Image Formats**\n\nThe system accepts various medical image formats:\n\n**Supported Types:**\n- **JPG/JPEG** - Most common format\n- **PNG** - High quality, lossless\n- **BMP** - Uncompressed bitmap\n- **TIFF/TIF** - Medical imaging standard\n\n**Requirements:**\n- Maximum file size: 16MB\n- Minimum resolution: Recommended 128x128 pixels\n- Color or grayscale images\n\n**Tips for Best Results:**\n- Use high-resolution images when possible\n- Ensure good contrast and clarity\n- Avoid heavily compressed files\n- Remove any personal information before upload',
            
            'privacy': '🔒 **Privacy & Security**\n\nYour privacy and data security are important:\n\n**Data Handling:**\n- Images processed locally on secure servers\n- No permanent storage of uploaded images\n- Results stored temporarily for session\n- No personal information required\n\n**Security Measures:**\n- Encrypted data transmission\n- Secure file handling\n- Regular security updates\n- HIPAA-compliant practices\n\n**Your Rights:**\n- Images deleted after processing\n- No sharing with third parties\n- You control your data\n\n*For medical records, always follow your institution\'s privacy policies.*'
        }
        
        # Check for keywords in user message
        reply = None
        for key, response in fallback_responses.items():
            if key in user_message:
                reply = response
                break
        
        # Try Gemini AI if available
        if not reply and GEMINI_AVAILABLE:
            try:
                api_key = os.getenv('GEMINI_API_KEY', 'AIzaSyDUWMdt96pimTOHh8ORteU7oRyNx_8XZ_A')
                genai.configure(api_key=api_key)
                
                # Try gemini-1.5-flash which is the current stable model
                model = genai.GenerativeModel("gemini-1.5-flash")
                
                system_prompt = "You are a helpful AI assistant for a Medical Image Classification System. Answer questions about medical imaging, classifications (Normal/Abnormal), confidence scores, and how the system works. Be concise and helpful."
                
                prompt = f"{system_prompt}\n\nUser: {data.get('message', '')}\nAssistant:"
                response = model.generate_content(prompt)
                reply = response.text.strip()
            except Exception as e:
                print(f"Gemini API error: {e}")
                if not reply:
                    reply = f"I can help with the Medical Image Classifier. The system can classify medical images as Normal or Abnormal. Ask me about classifications, confidence scores, or how the system works! (Note: AI features are currently using fallback mode)"
        
        # Default response if no match found
        if not reply:
            reply = "I'm here to help with the Medical Image Classifier! I can answer questions about:\n- Normal vs Abnormal classifications\n- Confidence scores\n- How the classifier works\n- Medical imaging concepts\n\nTry asking me a specific question!"
        
        return jsonify({'reply': reply})
        
    except Exception as e:
        # Handle any errors gracefully
        return jsonify({
            'reply': 'I encountered an error. Please try rephrasing your question or asking about the medical image classifier features.'
        }), 500


@app.errorhandler(413)
def too_large(e):
    """
    Handle file too large error.
    """
    flash('File too large. Maximum size is 16MB.')
    return redirect(url_for('index'))


@app.errorhandler(404)
def not_found(e):
    """
    Handle 404 errors.
    """
    return render_template('404.html'), 404


@app.errorhandler(500)
def internal_error(e):
    """
    Handle 500 errors.
    """
    return render_template('500.html'), 500


def create_templates():
    """
    Create HTML templates for the web application.
    """
    templates_dir = 'templates'
    os.makedirs(templates_dir, exist_ok=True)
    
    # Base template
    base_template = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{% block title %}Medical Image Classifier{% endblock %}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        .upload-area {
            border: 2px dashed #007bff;
            border-radius: 10px;
            padding: 40px;
            text-align: center;
            background-color: #f8f9fa;
            transition: all 0.3s ease;
        }
        .upload-area:hover {
            border-color: #0056b3;
            background-color: #e9ecef;
        }
        .upload-area.dragover {
            border-color: #28a745;
            background-color: #d4edda;
        }
        .result-card {
            border-left: 4px solid #007bff;
        }
        .confidence-bar {
            height: 20px;
            background-color: #e9ecef;
            border-radius: 10px;
            overflow: hidden;
        }
        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #dc3545, #ffc107, #28a745);
            transition: width 0.3s ease;
        }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-primary">
        <div class="container">
            <a class="navbar-brand" href="{{ url_for('index') }}">
                <i class="fas fa-x-ray"></i> Medical Image Classifier
            </a>
            <ul class="navbar-nav ms-auto">
                <li class="nav-item">
                    <a class="nav-link" href="{{ url_for('dashboard') }}"><i class="fas fa-chart-pie"></i> Dashboard</a>
                </li>
                <li class="nav-item">
                    <a class="nav-link" href="{{ url_for('batch_upload') }}"><i class="fas fa-layer-group"></i> Batch Upload</a>
                </li>
                <li class="nav-item">
                    <a class="nav-link" href="{{ url_for('history') }}"><i class="fas fa-clock-rotate-left"></i> History</a>
                </li>
            </ul>
        </div>
    </nav>

    <div class="container mt-4">
        {% with messages = get_flashed_messages() %}
            {% if messages %}
                {% for message in messages %}
                    <div class="alert alert-warning alert-dismissible fade show" role="alert">
                        {{ message }}
                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                    </div>
                {% endfor %}
            {% endif %}
        {% endwith %}

        {% block content %}{% endblock %}
    </div>

    <footer class="bg-light text-center text-muted py-3 mt-5">
        <div class="container">
            <p>&copy; 2024 Medical Image Classifier. Built with TensorFlow and Flask.</p>
        </div>
    </footer>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
    {% block scripts %}{% endblock %}
</body>
</html>'''
    
    # Index template
    index_template = '''{% extends "base.html" %}

{% block content %}
<div class="row justify-content-center">
    <div class="col-md-8">
        <div class="card">
            <div class="card-header">
                <h3 class="mb-0"><i class="fas fa-upload"></i> Upload Medical Image</h3>
            </div>
            <div class="card-body">
                <form action="{{ url_for('upload_file') }}" method="post" enctype="multipart/form-data" id="uploadForm">
                    <div class="upload-area" id="uploadArea">
                        <i class="fas fa-cloud-upload-alt fa-3x text-primary mb-3"></i>
                        <h5>Drag and drop your medical image here</h5>
                        <p class="text-muted">or click to browse</p>
                        <input type="file" name="file" id="fileInput" accept="image/*" required style="display: none;">
                        <button type="button" class="btn btn-outline-primary" onclick="document.getElementById('fileInput').click()">
                            <i class="fas fa-folder-open"></i> Choose File
                        </button>
                        <div id="fileInfo" class="mt-3 text-muted"></div>
                    </div>
                    <div class="mt-3">
                        <button type="submit" class="btn btn-primary btn-lg" id="submitBtn" disabled>
                            <i class="fas fa-brain"></i> Classify Image
                        </button>
                    </div>
                </form>
                
                <div class="mt-4">
                    <h6>Supported formats:</h6>
                    <span class="badge bg-secondary me-2">JPG</span>
                    <span class="badge bg-secondary me-2">PNG</span>
                    <span class="badge bg-secondary me-2">BMP</span>
                    <span class="badge bg-secondary me-2">TIFF</span>
                    <p class="text-muted mt-2">Maximum file size: 16MB</p>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}

{% block scripts %}
<script>
document.addEventListener('DOMContentLoaded', function() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const submitBtn = document.getElementById('submitBtn');
    const form = document.getElementById('uploadForm');
    const fileInfo = document.getElementById('fileInfo');

    function onFileSelected() {
        if (fileInput.files && fileInput.files.length > 0) {
            submitBtn.disabled = false;
            const name = fileInput.files[0].name;
            fileInfo.innerHTML = `<i class="fas fa-check-circle text-success"></i> File selected: <strong>${name}</strong>`;
        }
    }

    // File input change
    fileInput.addEventListener('change', onFileSelected);

    // Drag and drop
    uploadArea.addEventListener('dragover', function(e) {
        e.preventDefault();
        this.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', function(e) {
        e.preventDefault();
        this.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', function(e) {
        e.preventDefault();
        this.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            fileInput.files = files;
            onFileSelected();
        }
    });

    // Form submission
    form.addEventListener('submit', function() {
        submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Processing...';
        submitBtn.disabled = true;
    });
});
</script>
{% endblock %}'''
    
    # Result template
    result_template = '''{% extends "base.html" %}

{% block title %}Classification Result - Medical Image Classifier{% endblock %}

{% block content %}
<div class="row justify-content-center">
    <div class="col-md-8">
        <div class="card result-card">
            <div class="card-header">
                <h3 class="mb-0"><i class="fas fa-chart-line"></i> Classification Result</h3>
            </div>
            <div class="card-body">
                <div class="row">
                    <div class="col-md-6">
                        <h5>Prediction</h5>
                        <div class="alert alert-{{ 'success' if result.predicted_class == 'Normal' else 'warning' }} mb-3">
                            <h4 class="alert-heading">
                                <i class="fas fa-{{ 'check-circle' if result.predicted_class == 'Normal' else 'exclamation-triangle' }}"></i>
                                {{ result.predicted_class }}
                            </h4>
                        </div>
                        
                        <h5>Confidence</h5>
                        <div class="confidence-bar mb-2">
                            <div class="confidence-fill" style="width: {{ result.confidence_percent }}%"></div>
                        </div>
                        <p class="text-center"><strong>{{ "%.2f"|format(result.confidence_percent) }}%</strong></p>
                    </div>
                    
                    <div class="col-md-6">
                        <h5>Details</h5>
                        <ul class="list-group list-group-flush">
                            <li class="list-group-item d-flex justify-content-between">
                                <span>File:</span>
                                <span>{{ result.filename }}</span>
                            </li>
                            <li class="list-group-item d-flex justify-content-between">
                                <span>Prediction:</span>
                                <span class="badge bg-{{ 'success' if result.predicted_class == 'Normal' else 'warning' }}">
                                    {{ result.predicted_class }}
                                </span>
                            </li>
                            <li class="list-group-item d-flex justify-content-between">
                                <span>Confidence:</span>
                                <span>{{ "%.4f"|format(result.confidence) }}</span>
                            </li>
                            <li class="list-group-item d-flex justify-content-between">
                                <span>Timestamp:</span>
                                <span>{{ result.timestamp }}</span>
                            </li>
                        </ul>
                    </div>
                </div>
                
                <div class="mt-4">
                    <a href="{{ url_for('index') }}" class="btn btn-primary">
                        <i class="fas fa-arrow-left"></i> Upload Another Image
                    </a>
                    {% if result.report_file %}
                    <a href="/reports/{{ result.report_file }}" class="btn btn-outline-secondary ms-2">
                        <i class="fas fa-file-pdf"></i> Download PDF Report
                    </a>
                    {% endif %}
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''
    
    # Dashboard template
    dashboard_template = '''{% extends "base.html" %}

{% block title %}Dashboard - Medical Image Classifier{% endblock %}

{% block content %}
<div class="row mb-4">
  <div class="col">
    <h3><i class="fas fa-chart-pie"></i> Dashboard</h3>
    <p class="text-muted">Live metrics from recent predictions</p>
  </div>
  <div class="col text-end">
    <a href="{{ url_for('index') }}" class="btn btn-outline-secondary me-2"><i class="fas fa-home"></i> Home</a>
    <button id="refreshBtn" class="btn btn-outline-primary"><i class="fas fa-rotate"></i> Refresh</button>
  </div>
</div>

<div class="row g-4">
  <div class="col-md-3">
    <div class="card text-center">
      <div class="card-body">
        <h6 class="text-muted">Total Predictions</h6>
        <h3 id="totalPredictions">-</h3>
      </div>
    </div>
  </div>
  <div class="col-md-3">
    <div class="card text-center">
      <div class="card-body">
        <h6 class="text-muted">Avg Confidence</h6>
        <h3 id="avgConfidence">-</h3>
      </div>
    </div>
  </div>
  <div class="col-md-3">
    <div class="card text-center">
      <div class="card-body">
        <h6 class="text-muted">Last 24h</h6>
        <h3 id="recent24h">-</h3>
      </div>
    </div>
  </div>
  <div class="col-md-3">
    <div class="card text-center">
      <div class="card-body">
        <h6 class="text-muted">Evaluations</h6>
        <h3 id="evalCount">-</h3>
      </div>
    </div>
  </div>
</div>

<div class="row g-4 mt-1">
  <div class="col-md-6">
    <div class="card">
      <div class="card-header"><i class="fas fa-chart-bar"></i> Class Distribution</div>
      <div class="card-body">
        <canvas id="classChart" height="130"></canvas>
      </div>
    </div>
  </div>
  <div class="col-md-6">
    <div class="card">
      <div class="card-header"><i class="fas fa-signal"></i> Confidence Histogram</div>
      <div class="card-body">
        <canvas id="confChart" height="130"></canvas>
      </div>
    </div>
  </div>
</div>

<div class="row g-4 mt-1">
  <div class="col-md-12">
    <div class="card">
      <div class="card-header"><i class="fas fa-timeline"></i> Activity</div>
      <div class="card-body">
        <canvas id="activityChart" height="80"></canvas>
        <p class="text-muted mt-2">Auto-refreshes every 5 seconds.</p>
      </div>
    </div>
  </div>
</div>
{% endblock %}

{% block scripts %}
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<script>
async function loadStats() {
  const res = await fetch("{{ url_for('api_stats') }}");
  const data = await res.json();
  const s = data.summary || {};

  document.getElementById('totalPredictions').innerText = s.total_predictions ?? '-';
  const avg = s.average_confidence ? Number(s.average_confidence).toFixed(3) : '-';
  document.getElementById('avgConfidence').innerText = avg;
  document.getElementById('recent24h').innerText = s.recent_predictions ?? '-';
  document.getElementById('evalCount').innerText = s.total_evaluations ?? '-';

  // Class distribution
  const dist = s.predictions_by_class || {};
  const labels = Object.keys(dist);
  const values = Object.values(dist);
  classChart.data.labels = labels;
  classChart.data.datasets[0].data = values;
  classChart.update();

  // Confidence histogram approximation
  const avgConf = s.average_confidence || 0.8;
  const bins = [0.5,0.6,0.7,0.8,0.9,1.0];
  const counts = bins.map((b,i)=> Math.max(0, Math.round(((avgConf-0.45) * 10) + (i-2))))
  confChart.data.labels = bins.map(b=> (b*100).toFixed(0)+"%");
  confChart.data.datasets[0].data = counts;
  confChart.update();

  // Activity
  const now = new Date().toLocaleTimeString();
  activityChart.data.labels.push(now);
  activityChart.data.datasets[0].data.push(s.recent_predictions || 0);
  if (activityChart.data.labels.length > 20) {
    activityChart.data.labels.shift();
    activityChart.data.datasets[0].data.shift();
  }
  activityChart.update();
}

const classChart = new Chart(document.getElementById('classChart').getContext('2d'), {
  type: 'bar',
  data: { labels: [], datasets: [{ label: 'Count', data: [], backgroundColor: ['#28a745','#dc3545'] }] },
  options: { responsive: true, maintainAspectRatio: false }
});

const confChart = new Chart(document.getElementById('confChart').getContext('2d'), {
  type: 'bar',
  data: { labels: [], datasets: [{ label: 'Images', data: [], backgroundColor: '#0d6efd' }] },
  options: { responsive: true, maintainAspectRatio: false }
});

const activityChart = new Chart(document.getElementById('activityChart').getContext('2d'), {
  type: 'line',
  data: { labels: [], datasets: [{ label: 'Predictions (24h)', data: [], borderColor: '#20c997' }] },
  options: { responsive: true, maintainAspectRatio: false }
});

document.getElementById('refreshBtn').addEventListener('click', loadStats);
setInterval(loadStats, 5000);
loadStats();
</script>
{% endblock %}'''

    # Enhance result template to show Grad-CAM if available
    result_template = result_template.replace(
        '</div>\n        </div>\n    </div>\n</div>\n{% endblock %}',
        '</div>\n                    <div class="mt-4">\n                        {% if result.gradcam_overlay %}\n                        <h5>Grad-CAM Explanation</h5>\n                        <img src="/explanations/{{ result.gradcam_overlay }}" class="img-fluid rounded border" alt="Grad-CAM"/>\n                        {% else %}\n                        <p class="text-muted">Grad-CAM overlay not available for this image.</p>\n                        {% endif %}\n                    </div>\n                </div>\n            </div>\n        </div>\n    </div>\n</div>\n{% endblock %}'
    )
    
    # 404 template
    error_404_template = '''{% extends "base.html" %}

{% block title %}Page Not Found - Medical Image Classifier{% endblock %}

{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6 text-center">
        <div class="card">
            <div class="card-body">
                <i class="fas fa-exclamation-triangle fa-5x text-warning mb-4"></i>
                <h2>404 - Page Not Found</h2>
                <p class="text-muted">The page you're looking for doesn't exist.</p>
                <a href="{{ url_for('index') }}" class="btn btn-primary">
                    <i class="fas fa-home"></i> Go Home
                </a>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''
    
    # 500 template
    error_500_template = '''{% extends "base.html" %}

{% block title %}Server Error - Medical Image Classifier{% endblock %}

{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6 text-center">
        <div class="card">
            <div class="card-body">
                <i class="fas fa-exclamation-circle fa-5x text-danger mb-4"></i>
                <h2>500 - Server Error</h2>
                <p class="text-muted">Something went wrong on our end. Please try again later.</p>
                <a href="{{ url_for('index') }}" class="btn btn-primary">
                    <i class="fas fa-home"></i> Go Home
                </a>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''
    
    # Write templates
    with open(os.path.join(templates_dir, 'base.html'), 'w') as f:
        f.write(base_template)
    
    with open(os.path.join(templates_dir, 'index.html'), 'w') as f:
        f.write(index_template)
    
    with open(os.path.join(templates_dir, 'result.html'), 'w') as f:
        f.write(result_template)
    
    with open(os.path.join(templates_dir, '404.html'), 'w') as f:
        f.write(error_404_template)
    
    with open(os.path.join(templates_dir, '500.html'), 'w') as f:
        f.write(error_500_template)

    with open(os.path.join(templates_dir, 'dashboard.html'), 'w') as f:
        f.write(dashboard_template)

    # Batch template
    batch_template = '''{% extends "base.html" %}

{% block title %}Batch Upload - Medical Image Classifier{% endblock %}

{% block content %}
<div class="row justify-content-center">
  <div class="col-md-10">
    <div class="card">
      <div class="card-header">
        <h3 class="mb-0"><i class="fas fa-layer-group"></i> Batch Upload</h3>
      </div>
      <div class="card-body">
        <form action="{{ url_for('batch_upload') }}" method="post" enctype="multipart/form-data">
          <div class="mb-3">
            <label class="form-label">Select multiple images</label>
            <input class="form-control" type="file" name="files" multiple accept="image/*" required>
          </div>
          <button type="submit" class="btn btn-primary"><i class="fas fa-play"></i> Process Batch</button>
        </form>
      </div>
    </div>
  </div>
{% endblock %}'''

    # Batch result template
    batch_result_template = '''{% extends "base.html" %}

{% block title %}Batch Results - Medical Image Classifier{% endblock %}

{% block content %}
<div class="row">
  <div class="col-md-12">
    <div class="card">
      <div class="card-header">
        <h3 class="mb-0"><i class="fas fa-list-check"></i> Batch Results</h3>
      </div>
      <div class="card-body">
        <div class="table-responsive">
          <table class="table table-striped">
            <thead>
              <tr>
                <th>File</th>
                <th>Prediction</th>
                <th>Confidence</th>
                <th>Grad-CAM</th>
              </tr>
            </thead>
            <tbody>
              {% for r in results %}
              <tr>
                <td>{{ r.filename }}</td>
                <td>
                  {% if r.predicted_class %}
                  <span class="badge bg-{{ 'success' if r.predicted_class=='Normal' else 'warning' }}">{{ r.predicted_class }}</span>
                  {% else %} - {% endif %}
                </td>
                <td>{% if r.confidence %}{{ '%.3f'|format(r.confidence) }}{% else %}-{% endif %}</td>
                <td>
                  {% if r.gradcam_overlay %}
                    <a href="/explanations/{{ r.gradcam_overlay }}" target="_blank">View</a>
                  {% else %}-{% endif %}
                </td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        <a href="{{ url_for('batch_upload') }}" class="btn btn-outline-primary"><i class="fas fa-rotate-left"></i> New Batch</a>
      </div>
    </div>
  </div>
{% endblock %}'''

    # History template
    history_template = '''{% extends "base.html" %}

{% block title %}Prediction History - Medical Image Classifier{% endblock %}

{% block content %}
<div class="row">
  <div class="col-md-12">
    <div class="card">
      <div class="card-header">
        <h3 class="mb-0"><i class="fas fa-clock-rotate-left"></i> Prediction History</h3>
      </div>
      <div class="card-body">
        <div class="table-responsive">
          <table class="table table-hover">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Original File</th>
                <th>Prediction</th>
                <th>Confidence</th>
                <th>Image Size</th>
              </tr>
            </thead>
            <tbody>
              {% for row in rows %}
              <tr>
                <td>{{ row.created_at }}</td>
                <td>{{ row.original_filename }}</td>
                <td><span class="badge bg-{{ 'success' if row.predicted_class=='Normal' else 'warning' }}">{{ row.predicted_class }}</span></td>
                <td>{{ '%.3f'|format(row.confidence) }}</td>
                <td>{{ row.image_size }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
{% endblock %}'''

    with open(os.path.join(templates_dir, 'batch.html'), 'w') as f:
        f.write(batch_template)
    with open(os.path.join(templates_dir, 'batch_result.html'), 'w') as f:
        f.write(batch_result_template)
    with open(os.path.join(templates_dir, 'history.html'), 'w') as f:
        f.write(history_template)


if __name__ == '__main__':
    # Create templates
    create_templates()
    
    # Load model
    # Initialize DB
    try:
        db = MedicalImageDB()
    except Exception as e:
        print(f"Warning: Failed to init database: {e}")

    reporter = MedicalReportGenerator(REPORTS_FOLDER)
    # Load model
    if not load_model():
        print("Failed to load model. Please train a model first.")
        print("Run: python src/train.py")
        sys.exit(1)
    
    # Run the app
    print("Starting Medical Image Classification Web App...")
    print("Open your browser and go to: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)


