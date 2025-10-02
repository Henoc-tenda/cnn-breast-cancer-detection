"""
REAL Breast Cancer Detection System
Only includes what actually works - no placeholders or fake features
"""

import os
import sys
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
import base64
from PIL import Image
import io
import json
import hashlib
import uuid
from datetime import datetime
import logging
from typing import Dict, List, Tuple, Optional
import warnings
from ood_detection import detect_non_histopathology_image

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('real_breast_cancer_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class RealBreastCancerSystem:
    """
    REAL breast cancer detection system - only includes working features
    """
    
    def __init__(self):
        self.models = []
        self.input_shape = (50, 50, 3)  # Your actual trained model input shape
        self.num_classes = 2
        self.class_names = ['Benign', 'Malignant']
        
        # Load your actual trained models
        self.load_real_models()
        
        logger.info("Real breast cancer system initialized")
    
    def load_real_models(self):
        """Load only the models that actually exist and work"""
        logger.info("Loading REAL trained models...")
        
        # Load your actual trained models
        for i in range(1, 6):
            model_path = f'models/cnn_model_fold_{i}.keras'
            if os.path.exists(model_path):
                try:
                    model = tf.keras.models.load_model(model_path)
                    self.models.append(model)
                    logger.info(f"✅ Loaded REAL model {i}")
                except Exception as e:
                    logger.error(f"Failed to load model {i}: {e}")
        
        if len(self.models) == 0:
            raise RuntimeError("No trained models found!")
        
        logger.info(f"✅ Loaded {len(self.models)} REAL trained models")
    
    def preprocess_image(self, image_data: str) -> np.ndarray:
        """Preprocess image for your actual models"""
        try:
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize to your actual model input shape (50x50)
            image = image.resize(self.input_shape[:2])
            
            # Convert to numpy array and normalize
            image_array = np.array(image, dtype=np.float32) / 255.0
            
            # Add batch dimension
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
            
        except Exception as e:
            logger.error(f"Image preprocessing error: {e}")
            raise ValueError(f"Invalid image data: {e}")
    
    def predict(self, image_array: np.ndarray) -> Tuple[np.ndarray, float]:
        """Make prediction using your real ensemble models"""
        if not self.models:
            raise RuntimeError("No models available")
        
        predictions = []
        for model in self.models:
            pred = model.predict(image_array, verbose=0)
            predictions.append(pred)
        
        # Average predictions from all models
        ensemble_pred = np.mean(predictions, axis=0)
        confidence = float(np.max(ensemble_pred))
        
        return ensemble_pred, confidence
    
    def real_predict(self, image_data: str, patient_info: Dict = None) -> Dict:
        """
        Make REAL prediction using your actual trained models with OOD detection
        """
        try:
            # Generate case ID
            case_id = str(uuid.uuid4())
            
            # Preprocess image
            image_array = self.preprocess_image(image_data)
            
            # Convert image array back to RGB for OOD detection (remove batch dimension)
            image_for_ood = (image_array[0] * 255).astype(np.uint8)
            
            # Make prediction using your real models
            predictions, confidence = self.predict(image_array)
            
            # Get predicted class
            predicted_class_idx = int(np.argmax(predictions[0]))
            predicted_class = self.class_names[predicted_class_idx]
            
            # OOD Detection - check if image is suitable for breast cancer classification
            is_non_histopathology, ood_explanation, ood_details = detect_non_histopathology_image(image_for_ood, confidence)
            
            # Get class probabilities
            class_probabilities = {
                'Benign': float(predictions[0][0]),
                'Malignant': float(predictions[0][1])
            }
            
            # Generate image hash for tracking
            image_hash = hashlib.sha256(image_data.encode()).hexdigest()[:16]
            
            # Prepare result with OOD information
            result = {
                'success': True,
                'case_id': case_id,
                'prediction': predicted_class,
                'confidence': confidence,
                'class_probabilities': class_probabilities,
                'model_type': 'santeplus_ensemble',
                'models_used': len(self.models),
                'image_hash': image_hash,
                'timestamp': datetime.now().isoformat(),
                'system_version': '1.0.0-real',
                      'ood_detection': {
                          'is_non_histopathology_image': is_non_histopathology,
                          'explanation': ood_explanation,
                          'histopathology_confidence': ood_details['histopathology_confidence'],
                          'combined_confidence': ood_details['combined_confidence'],
                          'is_suitable_for_analysis': not is_non_histopathology
                      }
            }
            
            # Add warning if image is not suitable
            if is_non_histopathology:
                result['warning'] = ood_explanation
                result['recommendation'] = 'Please upload a properly stained histopathology image for accurate analysis.'
            
            return result
            
        except Exception as e:
            logger.error(f"Real prediction error: {e}")
            return {
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'real_breast_cancer_2024'

# Initialize the REAL system
try:
    real_system = RealBreastCancerSystem()
    logger.info("✅ REAL breast cancer system initialized successfully")
except Exception as e:
    logger.error(f"❌ Failed to initialize real system: {e}")
    real_system = None

@app.route('/')
def index():
    """Serve the real web interface"""
    return render_template('santeplus_index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    REAL prediction endpoint using your actual trained models
    """
    try:
        if real_system is None:
            return jsonify({
                'success': False,
                'error': 'Real system not initialized'
            }), 500
        
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'error': 'No image data provided'
            }), 400
        
        # Extract patient information
        patient_info = data.get('patient_info', {})
        
        # Make real prediction
        result = real_system.real_predict(data['image'], patient_info)
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        logger.error(f"Real API error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about your real models"""
    try:
        if real_system is None:
            return jsonify({
                'success': False,
                'error': 'Real system not initialized'
            }), 500
        
        info = {
            'success': True,
            'model_type': 'santeplus_ensemble',
            'models_loaded': len(real_system.models),
            'input_shape': real_system.input_shape,
            'num_classes': real_system.num_classes,
            'class_names': real_system.class_names,
            'system_version': '1.0.0-real',
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(info), 200
        
    except Exception as e:
        logger.error(f"Model info API error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Real system health check"""
    try:
        if real_system is None:
            return jsonify({
                'status': 'unhealthy',
                'error': 'Real system not initialized'
            }), 500
        
        health_status = {
            'status': 'healthy',
            'system_type': 'SantePLus Breast Cancer Detection System',
            'timestamp': datetime.now().isoformat(),
            'models_loaded': len(real_system.models),
            'model_type': 'santeplus_ensemble',
            'input_shape': real_system.input_shape,
            'tensorflow_version': tf.__version__,
            'python_version': f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            'system_version': '1.0.0-real'
        }
        
        return jsonify(health_status), 200
        
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("=" * 80)
    print("🏥 SantePLus - Breast Cancer Detection System")
    print("=" * 80)
    print("AI-powered analysis for medical professionals")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Models loaded: {len(real_system.models) if real_system else 0}")
    print(f"Input shape: {real_system.input_shape if real_system else 'N/A'}")
    print("🌐 SantePLus endpoints:")
    print("  - GET  /           : SantePLus web interface")
    print("  - POST /api/predict: AI-powered prediction")
    print("  - GET  /api/model-info: Model information")
    print("  - GET  /api/health : System health check")
    print("🚀 Starting SantePLus server on port 8080...")
    print("📱 Open your browser: http://localhost:8080")
    print("⏹️  Press Ctrl+C to stop")
    print("=" * 80)
    
    app.run(host='0.0.0.0', port=8080, debug=False)
